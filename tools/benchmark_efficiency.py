"""
Unified Complexity, Causality, Zero-Fallback & RTF Benchmark for ESEtrain models.

Verifies for each model:
  1. Exact parameter count (Enhancer only; ECAPA runs ONCE at speaker enrollment!).
  2. Accurate MMACs/s on 1.0 s 16 kHz monaural audio (Conv, Linear, GRU, FilterBank).
  3. Strict causality (`past_diff` when perturbing future samples t >= 1.0 s).
  4. Exact zero-fallback equivalence (`forward(x, spk_emb=None)` == `forward(x, spk_emb=zeros)`).
  5. Real-Time Factor (RTF) on single-thread CPU and GPU (if available).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models import build_model
from models.gtcrn_half import LearnableFilterBank

MODEL_SPECS = [
    ("GTCRN_Half (Mono C=16)", "configs/cfg_train_baseline_mono.yaml"),
    ("GTCRN_Half (Mono C=24)", "configs/cfg_train_exp2_mono_c24.yaml"),
    ("GTCRN_Half (Mono C=32 3DP)", "configs/cfg_train_exp3_mono_c32_noiseonly.yaml"),
    ("pGTCRN_Half (Exp #1)", "configs/cfg_train_pgtcrn_b1.yaml"),
    ("pGTCRN_Half_V2 (Exp #2)", "configs/cfg_train_exp2_pgtcrn_v2.yaml"),
    ("pGTCRN_Half_V3 (Exp #3)", "configs/cfg_train_exp3_pgtcrn_v3.yaml"),
]


def count_macs_1s(model: nn.Module, sr: int = 16000) -> dict:
    model = model.eval()
    breakdown = {"conv": 0, "linear": 0, "rnn": 0, "filterbank": 0}
    handles = []

    def conv_hook(m, inp, out):
        b = out.shape[0]
        c_in = m.in_channels // m.groups
        c_out = m.out_channels
        k_ops = 1
        for k in m.kernel_size:
            k_ops *= k
        spatial = 1
        for s in out.shape[2:]:
            spatial *= s
        breakdown["conv"] += int(b * c_out * spatial * c_in * k_ops)

    def conv_t_hook(m, inp, out):
        x = inp[0]
        b = x.shape[0]
        c_in = m.in_channels
        c_out_g = m.out_channels // m.groups
        k_ops = 1
        for k in m.kernel_size:
            k_ops *= k
        spatial = 1
        for s in x.shape[2:]:
            spatial *= s
        breakdown["conv"] += int(b * c_in * spatial * c_out_g * k_ops)

    def linear_hook(m, inp, out):
        x = inp[0]
        n_vecs = x.numel() // x.shape[-1]
        breakdown["linear"] += int(n_vecs * m.in_features * m.out_features)

    def gru_hook(m, inp, out):
        x = inp[0]
        b, t, _ = x.shape if m.batch_first else (x.shape[1], x.shape[0], x.shape[2])
        d = 2 if m.bidirectional else 1
        h = m.hidden_size
        macs = 0
        for layer in range(m.num_layers):
            in_sz = m.input_size if layer == 0 else h * d
            macs += b * t * d * 3 * (in_sz * h + h * h)
        breakdown["rnn"] += int(macs)

    wrapped = []
    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
            handles.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, (nn.ConvTranspose1d, nn.ConvTranspose2d)):
            handles.append(mod.register_forward_hook(conv_t_hook))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, nn.GRU):
            handles.append(mod.register_forward_hook(gru_hook))
        elif isinstance(mod, LearnableFilterBank):
            orig_bm, orig_bs = mod.bm, mod.bs

            def make_bm(fn, ref):
                def _bm(x):
                    out = fn(x)
                    in_f, out_f = ref.forward_fc.in_features, ref.forward_fc.out_features
                    n_vecs = x[..., ref.low_subband :].numel() // in_f
                    breakdown["filterbank"] += int(n_vecs * in_f * out_f)
                    return out

                return _bm

            def make_bs(fn, ref):
                def _bs(x):
                    out = fn(x)
                    in_f, out_f = ref.inverse_fc.in_features, ref.inverse_fc.out_features
                    n_vecs = x[..., ref.low_subband :].numel() // in_f
                    breakdown["filterbank"] += int(n_vecs * in_f * out_f)
                    return out

                return _bs

            mod.bm = make_bm(orig_bm, mod)
            mod.bs = make_bs(orig_bs, mod)
            wrapped.append((mod, orig_bm, orig_bs))

    x = torch.randn(1, sr)
    emb = torch.nn.functional.normalize(torch.randn(1, 192), p=2, dim=-1)
    with torch.no_grad():
        _ = model(x, emb)

    for h in handles:
        h.remove()
    for mod, obm, obs in wrapped:
        mod.bm, mod.bs = obm, obs

    total = sum(breakdown.values())
    return {
        "total_macs": total,
        "mmacs_per_sec": round(total / 1e6, 3),
        "breakdown_mmacs": {k: round(v / 1e6, 4) for k, v in breakdown.items()},
    }


def verify_properties(model: nn.Module, sr: int = 16000) -> dict:
    model = model.eval()
    torch.manual_seed(0)
    a = torch.randn(1, sr)
    b = torch.randn(1, sr)
    c = torch.randn(1, sr)
    emb1 = torch.nn.functional.normalize(torch.randn(1, 192), p=2, dim=-1)
    emb2 = torch.nn.functional.normalize(torch.randn(1, 192), p=2, dim=-1)
    emb0 = torch.zeros(1, 192)

    with torch.no_grad():
        y1 = model(torch.cat([a, b], dim=1), emb1)
        y2 = model(torch.cat([a, c], dim=1), emb1)
        past_diff = float((y1[:, : sr - 512] - y2[:, : sr - 512]).abs().max().item())

        y_none = model(a, None)
        y_zero = model(a, emb0)
        y_e1 = model(a, emb1)
        y_e2 = model(a, emb2)
        zero_vs_none = float((y_none - y_zero).abs().max().item())
        spk_sensitivity = float((y_e1 - y_e2).abs().max().item())

    return {
        "strict_causal": past_diff < 1e-5,
        "past_diff": past_diff,
        "zero_vs_none_diff": zero_vs_none,
        "spk_sensitivity": spk_sensitivity,
    }


def measure_rtf(model: nn.Module, duration_s: float = 3.0, sr: int = 16000, cpu_runs: int = 10, gpu_runs: int = 50):
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    model = model.cpu().eval()
    x = torch.randn(1, int(duration_s * sr))
    emb = torch.nn.functional.normalize(torch.randn(1, 192), p=2, dim=-1)
    with torch.no_grad():
        for _ in range(2):
            _ = model(x, emb)
        ts = []
        for _ in range(cpu_runs):
            t0 = time.perf_counter()
            _ = model(x, emb)
            ts.append(time.perf_counter() - t0)
    torch.set_num_threads(prev_t)
    cpu_rtf = sorted(ts)[len(ts) // 2] / duration_s

    gpu_rtf = None
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        model = model.to(dev)
        xg, eg = x.to(dev), emb.to(dev)
        with torch.no_grad():
            for _ in range(10):
                _ = model(xg, eg)
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(gpu_runs):
                t0 = time.perf_counter()
                _ = model(xg, eg)
                torch.cuda.synchronize(dev)
                ts.append(time.perf_counter() - t0)
        gpu_rtf = sorted(ts)[len(ts) // 2] / duration_s
        model.cpu()
        torch.cuda.empty_cache()

    return {"cpu_rtf_1thread": round(cpu_rtf, 5), "gpu_rtf": round(gpu_rtf, 6) if gpu_rtf is not None else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--cpu_runs", type=int, default=8)
    args = parser.parse_args()

    out = {}
    print(f"{'Model':<26} {'Params':>9} {'MMACs/s':>9} {'Causal':>7} {'Zero=None':>10} {'SpkDiff':>9} {'CPU_RTF':>9} {'GPU_RTF':>9}")
    print("-" * 96)
    for label, cfg_rel in MODEL_SPECS:
        cfg = OmegaConf.load(str(REPO_ROOT / cfg_rel))
        net_cfg = OmegaConf.to_container(cfg.network_config, resolve=True)
        m = build_model(**net_cfg).eval()
        n_params = sum(p.numel() for p in m.parameters())
        macs = count_macs_1s(m)
        props = verify_properties(m)
        rtf = measure_rtf(m, cpu_runs=args.cpu_runs)
        out[label] = {"params": n_params, "macs": macs, "props": props, "rtf": rtf}
        g_str = f"{rtf['gpu_rtf']:.5f}" if rtf["gpu_rtf"] is not None else "N/A"
        print(
            f"{label:<26} {n_params/1e3:>8.2f}K {macs['mmacs_per_sec']:>9.2f} "
            f"{'YES' if props['strict_causal'] else 'NO':>7} {props['zero_vs_none_diff']:>10.2e} "
            f"{props['spk_sensitivity']:>9.2e} {rtf['cpu_rtf_1thread']:>9.5f} {g_str:>9}"
        )

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
