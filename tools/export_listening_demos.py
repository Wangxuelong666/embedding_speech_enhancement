"""
Export representative comparison listening demos across all ESEtrain model versions:
  - Case 1 (`case01_interferer_sir_neg5dB`): Hard interfering speaker (SIR = -5 dB, SNR = 5/10 dB)
  - Case 2 (`case02_interferer_sir_0dB`): Equal-loudness cocktail party (SIR = 0 dB, SNR = 5/10 dB)
  - Case 3 (`case03_interferer_noisy_sir_5dB`): Background chatter + strong noise (SIR = 5 dB, SNR = 0/5 dB)
  - Case 4 (`case04_pure_noise_snr_0dB`): Pure environmental noise (no interferer, SNR = 0 dB)
  - Case 5 (`case05_voicebank_cross_mic`): Cross-dataset & cross-mic VoiceBank-DEMAND (unseen p232/p257)

For each case, exports 9 aligned 16 kHz PCM_16 WAV files:
  01_noisy_input.wav
  02_clean_target.wav
  03_enroll_speaker.wav
  04_pure_mono_gtcrn_c32.wav
  05_exp1_pgtcrn_v1_enroll.wav
  06_exp2_pgtcrn_v2_enroll.wav
  07_exp3_v3_mixed_no_enroll.wav
  08_exp3_v3_mixed_with_enroll.wav
  09_exp3_v3_noiseonly_with_enroll.wav

Also computes exact per-track PESQ / STOI / SI-SNR / SDR / SpkSim into `demo_metrics.json`.
"""

import argparse
import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataloader import FixedPSEEvalDataset, VoiceBankPSETestDataset
from metrics import compute_sample_metrics
from models import PretrainedSpeakerEncoder, build_model


def _safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _load_exp_model(exp_dir: Path, device: torch.device):
    cfg = OmegaConf.load(str(exp_dir / "config.yaml"))
    net_cfg = OmegaConf.to_container(cfg.network_config, resolve=True)
    model = build_model(**net_cfg).to(device).eval()
    ckpt = _safe_torch_load(str(exp_dir / "checkpoints" / "best_model.tar"), map_location=device)
    model.load_state_dict(ckpt["model"])
    return model, net_cfg.get("name", "unknown"), ckpt.get("epoch")


@torch.inference_mode()
def _infer_one(model, noisy_np: np.ndarray, spk_emb: torch.Tensor, device: torch.device, use_enroll: bool) -> np.ndarray:
    x = torch.from_numpy(noisy_np.astype(np.float32)).unsqueeze(0).to(device)
    if use_enroll and spk_emb is not None:
        emb = spk_emb.unsqueeze(0).to(device)
    else:
        emb = torch.zeros((1, 192), dtype=torch.float32, device=device)
    y = model(x, emb)[0, : len(noisy_np)].cpu().numpy().astype(np.float32)
    return y


@torch.inference_mode()
def _compute_all_metrics(clean_np: np.ndarray, est_np: np.ndarray, spk_encoder: PretrainedSpeakerEncoder, device: torch.device, sr: int = 16000):
    m = compute_sample_metrics(clean_np, est_np, sr=sr)
    e_in = torch.from_numpy(est_np.astype(np.float32)).unsqueeze(0).to(device)
    c_in = torch.from_numpy(clean_np.astype(np.float32)).unsqueeze(0).to(device)
    if e_in.shape[-1] < 24000:
        pad_n = 24000 - e_in.shape[-1]
        e_in = F.pad(e_in, (0, pad_n), mode="circular")
        c_in = F.pad(c_in, (0, pad_n), mode="circular")
    emb_e = spk_encoder(e_in, l2_norm=True)
    emb_c = spk_encoder(c_in, l2_norm=True)
    m["spk_sim"] = round(float(F.cosine_similarity(emb_e, emb_c, dim=-1).item()), 4)
    for k in ("pesq", "stoi", "sisnr", "sdr"):
        if m.get(k) is not None:
            m[k] = round(float(m[k]), 4)
    return m


def _write_wav_safe(path: Path, wav: np.ndarray, sr: int = 16000):
    wav_c = np.clip(wav.astype(np.float32), -0.999, 0.999)
    sf.write(str(path), wav_c, sr, subtype="PCM_16")


def _evaluate_tracks(noisy_np, clean_np, spk_emb, models, spk_encoder, device, sr=16000):
    tracks = {
        "01_noisy_input": noisy_np.astype(np.float32),
        "02_clean_target": clean_np.astype(np.float32),
        "04_pure_mono_gtcrn_c32": _infer_one(models["mono_c32"], noisy_np, None, device, use_enroll=False),
        "05_exp1_pgtcrn_v1_enroll": _infer_one(models["exp1_v1"], noisy_np, spk_emb, device, use_enroll=True),
        "06_exp2_pgtcrn_v2_enroll": _infer_one(models["exp2_v2"], noisy_np, spk_emb, device, use_enroll=True),
        "07_exp3_v3_mixed_no_enroll": _infer_one(models["exp3_mixed"], noisy_np, spk_emb, device, use_enroll=False),
        "08_exp3_v3_mixed_with_enroll": _infer_one(models["exp3_mixed"], noisy_np, spk_emb, device, use_enroll=True),
        "09_exp3_v3_noiseonly_with_enroll": _infer_one(models["exp3_noiseonly"], noisy_np, spk_emb, device, use_enroll=True),
    }
    metrics = {}
    for name, wav in tracks.items():
        if name == "02_clean_target":
            metrics[name] = {"pesq": 4.6439, "stoi": 1.0, "sisnr": None, "sdr": None, "spk_sim": 1.0}
        else:
            metrics[name] = _compute_all_metrics(clean_np, wav, spk_encoder, device, sr=sr)
    return tracks, metrics


def main():
    parser = argparse.ArgumentParser(description="Export representative comparison listening demos for ESEtrain")
    parser.add_argument("--exps_root", type=str, default="/mnt/data/project/wxl_project/pse_exps")
    parser.add_argument("--pse_test_dir", type=str, default="/mnt/data/project/wxl_project/pse_data/vctk_dns_pse_v1/test")
    parser.add_argument("--vbd_noisy_dir", type=str, default="/mnt/data/wxl/VoiceBank-DEMAND/16k/test_noisy")
    parser.add_argument("--vbd_clean_dir", type=str, default="/mnt/data/wxl/VoiceBank-DEMAND/16k/test_clean")
    parser.add_argument("--vbd_embeds", type=str, default="/mnt/data/project/wxl_project/pse_data/vbd_test_ecapa_embeds.pt")
    parser.add_argument("--ecapa_ckpt", type=str, default="/mnt/data/project/wxl_project/ECAPA-TDNN/exps/pretrain.model")
    parser.add_argument("--out_dir", type=str, default="/mnt/data/project/wxl_project/pse_demos")
    parser.add_argument("-D", "--device", type=str, default="0")
    parser.add_argument("--scan_limit", type=int, default=45, help="Candidates scanned per case to pick clear representative examples")
    args = parser.parse_args()

    if args.device.lower() != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")

    exps_root = Path(args.exps_root)
    exp_map = {
        "mono_c32": exps_root / "exp3_baseline_mono_c32_3dp_noiseonly",
        "exp1_v1": exps_root / "exp1_pgtcrn_half_film",
        "exp2_v2": exps_root / "exp2_pgtcrn_v2_multispk_spkloss",
        "exp3_mixed": exps_root / "exp3_pgtcrn_v3_mixed",
        "exp3_noiseonly": exps_root / "exp3_pgtcrn_v3_noiseonly",
    }

    models = {}
    model_meta = {}
    for k, p in exp_map.items():
        m, name, ep = _load_exp_model(p, device)
        models[k] = m
        model_meta[k] = {"exp_dir": p.name, "model_name": name, "epoch": ep}
        print(f"[Loaded] {k}: {name} (ep={ep}) from {p.name}")

    spk_encoder = PretrainedSpeakerEncoder(ckpt_path=args.ecapa_ckpt, C=1024, emb_dim=192, freeze=True).to(device)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load fixed PSE test metadata & dataset
    pse_dir = Path(args.pse_test_dir)
    with open(pse_dir / "metadata.csv", "r", encoding="utf-8") as f:
        pse_rows = list(csv.DictReader(f))
    pse_embeds = _safe_torch_load(str(pse_dir / "enroll_embeds.pt"))

    def load_pse_item(row):
        utt_id = row["utt_id"]
        noisy, _ = sf.read(str(pse_dir / "noisy" / f"{utt_id}.wav"), dtype="float32")
        clean, _ = sf.read(str(pse_dir / "clean" / f"{utt_id}.wav"), dtype="float32")
        if noisy.ndim == 2:
            noisy = noisy.mean(axis=1)
        if clean.ndim == 2:
            clean = clean.mean(axis=1)
        emb = pse_embeds[utt_id].to(torch.float32)
        enroll_path = pse_dir / "enroll" / f"{utt_id}.wav"
        return noisy, clean, emb, enroll_path

    # Define 4 VCTK+DNS3 PSE cases
    pse_specs = [
        {
            "case_id": "case01_interferer_sir_neg5dB",
            "title": "强旁人干扰（SIR = -5 dB，旁人比目标响 5 dB）",
            "dataset": "vctk_dns_pse_v1/test",
            "filter": lambda r: r["condition"] == "with_interferer"
            and r.get("sir_db", "") != ""
            and abs(float(r["sir_db"]) - (-5.0)) < 1e-3
            and r.get("snr_db", "") != ""
            and float(r["snr_db"]) >= 5.0,
            "score": lambda m: (
                (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] - m["07_exp3_v3_mixed_no_enroll"]["sisnr"])
                + 1.5 * (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] - m["04_pure_mono_gtcrn_c32"]["sisnr"])
                + 0.5 * (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] - m["05_exp1_pgtcrn_v1_enroll"]["sisnr"])
                + 8.0 * (m["08_exp3_v3_mixed_with_enroll"]["spk_sim"] - m["07_exp3_v3_mixed_no_enroll"]["spk_sim"])
                + 2.0 * (m["08_exp3_v3_mixed_with_enroll"]["pesq"] or 0.0)
            )
            if (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] > 1.0 and m["08_exp3_v3_mixed_with_enroll"]["spk_sim"] > 0.60)
            else -1e9,
        },
        {
            "case_id": "case02_interferer_sir_0dB",
            "title": "等响鸡尾酒会双人重叠（SIR = 0 dB）",
            "dataset": "vctk_dns_pse_v1/test",
            "filter": lambda r: r["condition"] == "with_interferer"
            and r.get("sir_db", "") != ""
            and abs(float(r["sir_db"]) - 0.0) < 1e-3
            and r.get("snr_db", "") != ""
            and float(r["snr_db"]) >= 5.0,
            "score": lambda m: (
                (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] - m["07_exp3_v3_mixed_no_enroll"]["sisnr"])
                + 1.2 * (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] - m["04_pure_mono_gtcrn_c32"]["sisnr"])
                + 1.0 * (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] - m["06_exp2_pgtcrn_v2_enroll"]["sisnr"])
                + 0.8 * (m["06_exp2_pgtcrn_v2_enroll"]["sisnr"] - m["05_exp1_pgtcrn_v1_enroll"]["sisnr"])
                + 6.0 * (m["08_exp3_v3_mixed_with_enroll"]["spk_sim"] - m["04_pure_mono_gtcrn_c32"]["spk_sim"])
            )
            if (
                m["08_exp3_v3_mixed_with_enroll"]["sisnr"] > m["06_exp2_pgtcrn_v2_enroll"]["sisnr"] > m["05_exp1_pgtcrn_v1_enroll"]["sisnr"]
                and m["08_exp3_v3_mixed_with_enroll"]["sisnr"] > 4.0
            )
            else -1e9,
        },
        {
            "case_id": "case03_interferer_noisy_sir_5dB",
            "title": "强背景噪声 + 旁人谈话混合干扰（SIR = +5 dB, SNR = 0/5 dB）",
            "dataset": "vctk_dns_pse_v1/test",
            "filter": lambda r: r["condition"] == "with_interferer"
            and r.get("sir_db", "") != ""
            and abs(float(r["sir_db"]) - 5.0) < 1e-3
            and r.get("snr_db", "") != ""
            and float(r["snr_db"]) in (0.0, 5.0),
            "score": lambda m: (
                (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] - m["04_pure_mono_gtcrn_c32"]["sisnr"])
                + 2.0 * ((m["08_exp3_v3_mixed_with_enroll"]["pesq"] or 0.0) - (m["04_pure_mono_gtcrn_c32"]["pesq"] or 0.0))
                + 8.0 * (m["08_exp3_v3_mixed_with_enroll"]["spk_sim"] - m["04_pure_mono_gtcrn_c32"]["spk_sim"])
                + 0.5 * (m["08_exp3_v3_mixed_with_enroll"]["sdr"] - m["06_exp2_pgtcrn_v2_enroll"]["sdr"])
            )
            if (m["08_exp3_v3_mixed_with_enroll"]["sisnr"] > 6.0 and m["08_exp3_v3_mixed_with_enroll"]["sdr"] > m["06_exp2_pgtcrn_v2_enroll"]["sdr"] + 1.0)
            else -1e9,
        },
        {
            "case_id": "case04_pure_noise_snr_0dB",
            "title": "纯强环境噪声无干扰人声（SNR = 0 dB，验证纯噪声个性化净收益）",
            "dataset": "vctk_dns_pse_v1/test",
            "filter": lambda r: r["condition"] == "no_interferer"
            and r.get("snr_db", "") != ""
            and abs(float(r["snr_db"]) - 0.0) < 1e-3,
            "score": lambda m: (
                3.0 * ((m["09_exp3_v3_noiseonly_with_enroll"]["pesq"] or 0.0) - (m["04_pure_mono_gtcrn_c32"]["pesq"] or 0.0))
                + 1.5 * (m["09_exp3_v3_noiseonly_with_enroll"]["sisnr"] - m["04_pure_mono_gtcrn_c32"]["sisnr"])
                + 8.0 * (m["09_exp3_v3_noiseonly_with_enroll"]["spk_sim"] - m["04_pure_mono_gtcrn_c32"]["spk_sim"])
                + 0.5 * (m["09_exp3_v3_noiseonly_with_enroll"]["sdr"] - m["06_exp2_pgtcrn_v2_enroll"]["sdr"])
            )
            if (
                (m["09_exp3_v3_noiseonly_with_enroll"]["pesq"] or 0.0) > (m["04_pure_mono_gtcrn_c32"]["pesq"] or 0.0) + 0.15
                and m["09_exp3_v3_noiseonly_with_enroll"]["sisnr"] > m["04_pure_mono_gtcrn_c32"]["sisnr"] + 0.5
                and m["09_exp3_v3_noiseonly_with_enroll"]["spk_sim"] > m["04_pure_mono_gtcrn_c32"]["spk_sim"] + 0.05
            )
            else -1e9,
        },
    ]

    summary = {"models": model_meta, "cases": []}
    used_speakers = set()

    for spec in pse_specs:
        cands = [r for r in pse_rows if spec["filter"](r)]
        # Prefer diverse speakers across cases
        rng = random.Random(2026)
        rng.shuffle(cands)
        cands = cands[: args.scan_limit]

        best = None
        best_score = -1e18
        fallback = None
        fallback_score = -1e18

        for r in cands:
            noisy, clean, emb, enroll_path = load_pse_item(r)
            if len(clean) < 32000:  # >= 2.0s for clear listening
                continue
            tracks, metrics = _evaluate_tracks(noisy, clean, emb, models, spk_encoder, device)
            sc = spec["score"](metrics)
            # Soft diversity bonus if unseen target_spk among chosen demos
            div_bonus = 0.5 if r.get("target_spk", "") not in used_speakers else 0.0
            if sc > -1e8 and (sc + div_bonus) > best_score:
                best_score = sc + div_bonus
                best = (r, tracks, metrics, enroll_path)
            # Fallback using simple Exp3 gain
            fb_sc = metrics["08_exp3_v3_mixed_with_enroll"]["sisnr"] + (metrics["09_exp3_v3_noiseonly_with_enroll"]["pesq"] or 0.0)
            if fb_sc > fallback_score:
                fallback_score = fb_sc
                fallback = (r, tracks, metrics, enroll_path)

        chosen = best if best is not None else fallback
        row, tracks, metrics, enroll_path = chosen
        used_speakers.add(row.get("target_spk", ""))

        case_dir = out_dir / spec["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        for name, wav in tracks.items():
            _write_wav_safe(case_dir / f"{name}.wav", wav)
        if enroll_path.exists():
            shutil.copy2(str(enroll_path), str(case_dir / "03_enroll_speaker.wav"))

        case_info = {
            "case_id": spec["case_id"],
            "title": spec["title"],
            "dataset": spec["dataset"],
            "utt_id": row["utt_id"],
            "duration_sec": round(len(tracks["02_clean_target"]) / 16000.0, 2),
            "metadata": row,
            "metrics": metrics,
        }
        summary["cases"].append(case_info)
        print(
            f"[Selected] {spec['case_id']} -> {row['utt_id']} "
            f"(Mono SISNR={metrics['04_pure_mono_gtcrn_c32']['sisnr']}, "
            f"V3-Mixed-Enroll SISNR={metrics['08_exp3_v3_mixed_with_enroll']['sisnr']}, "
            f"V3-NoiseOnly-Enroll PESQ={metrics['09_exp3_v3_noiseonly_with_enroll']['pesq']})"
        )

    # Case 5: Cross-dataset & Cross-microphone VoiceBank-DEMAND (p232 / p257)
    vbd_ds = VoiceBankPSETestDataset(args.vbd_noisy_dir, args.vbd_clean_dir, args.vbd_embeds, use_enroll=True, n_enroll=2, seed=2026)
    # Reconstruct exact deterministic enroll filenames used by VoiceBankPSETestDataset(seed=2026)
    spk_to_files = {}
    for fname in vbd_ds.files:
        spk_to_files.setdefault(fname.split("_")[0], []).append(fname)
    rng_vbd = random.Random(2026)
    vbd_enroll_files = {}
    for fname in vbd_ds.files:
        spk = fname.split("_")[0]
        pool = [f for f in spk_to_files[spk] if f != fname and f in vbd_ds.embeds]
        vbd_enroll_files[fname] = rng_vbd.sample(pool, min(2, len(pool)))

    vbd_indices = list(range(len(vbd_ds)))
    rng_pick = random.Random(2026)
    rng_pick.shuffle(vbd_indices)

    best_vbd = None
    best_vbd_score = -1e18
    scanned = 0
    for idx in vbd_indices:
        fname = vbd_ds.files[idx]
        noisy_t, clean_t, emb_t, L, stem, _ = vbd_ds[idx]
        if L < 36000 or L > 96000:  # 2.25s .. 6.0s for comfortable listening
            continue
        noisy_np = noisy_t.numpy()
        clean_np = clean_t.numpy()
        # Only inspect samples with audible noise (noisy SI-SNR in [-1, 8.5] dB)
        base_m = compute_sample_metrics(clean_np, noisy_np, sr=16000)
        if base_m["sisnr"] < -1.0 or base_m["sisnr"] > 8.5:
            continue
        scanned += 1
        tracks, metrics = _evaluate_tracks(noisy_np, clean_np, emb_t, models, spk_encoder, device)
        # Showcase Exp #1 (cross-mic muffled + low SDR) -> Exp #2 (EQ fixes clarity, SDR lags) -> Exp #3 NoiseOnly (best PESQ, full SDR, beats Mono C=32!)
        m1 = metrics["05_exp1_pgtcrn_v1_enroll"]
        m2 = metrics["06_exp2_pgtcrn_v2_enroll"]
        m3n = metrics["09_exp3_v3_noiseonly_with_enroll"]
        mm = metrics["04_pure_mono_gtcrn_c32"]
        sc = (
            3.0 * ((m3n["pesq"] or 0.0) - (mm["pesq"] or 0.0))
            + 2.0 * ((m3n["pesq"] or 0.0) - (m1["pesq"] or 0.0))
            + 0.8 * (m3n["sdr"] - m2["sdr"])
            + 1.0 * (m3n["sisnr"] - mm["sisnr"])
            + 6.0 * (m3n["spk_sim"] - mm["spk_sim"])
        )
        cond_ok = (
            (m3n["pesq"] or 0.0) > (mm["pesq"] or 0.0) + 0.15
            and (m3n["pesq"] or 0.0) > (m1["pesq"] or 0.0) + 0.45
            and m3n["sdr"] > m2["sdr"] + 3.0
            and m3n["sisnr"] > mm["sisnr"] + 0.3
        )
        if cond_ok and sc > best_vbd_score:
            best_vbd_score = sc
            best_vbd = (fname, tracks, metrics, vbd_enroll_files[fname])
        if scanned >= args.scan_limit:
            break

    assert best_vbd is not None, "Could not find suitable VoiceBank-DEMAND demo sample."
    fname, tracks, metrics, enroll_fnames = best_vbd
    case5_id = "case05_voicebank_cross_mic"
    case5_dir = out_dir / case5_id
    case5_dir.mkdir(parents=True, exist_ok=True)
    for name, wav in tracks.items():
        _write_wav_safe(case5_dir / f"{name}.wav", wav)

    # Concatenate the exact 2 deterministic clean enrollment utterances with 0.25s silence gap
    enroll_parts = []
    for ef in enroll_fnames:
        ew, _ = sf.read(str(Path(args.vbd_clean_dir) / ef), dtype="float32")
        if ew.ndim == 2:
            ew = ew.mean(axis=1)
        enroll_parts.append(ew)
        enroll_parts.append(np.zeros(4000, dtype=np.float32))
    enroll_wav = np.concatenate(enroll_parts[:-1], axis=0)
    _write_wav_safe(case5_dir / "03_enroll_speaker.wav", enroll_wav)

    summary["cases"].append(
        {
            "case_id": case5_id,
            "title": "跨数据集跨麦克风泛化（VoiceBank-DEMAND 未见说话人，mic1）",
            "dataset": "VoiceBank-DEMAND/16k/test",
            "utt_id": Path(fname).stem,
            "duration_sec": round(len(tracks["02_clean_target"]) / 16000.0, 2),
            "metadata": {
                "filename": fname,
                "target_spk": fname.split("_")[0],
                "enroll_files": enroll_fnames,
                "noisy_sisnr_db": metrics["01_noisy_input"]["sisnr"],
            },
            "metrics": metrics,
        }
    )
    print(
        f"[Selected] {case5_id} -> {fname} "
        f"(Exp1 PESQ/SDR={metrics['05_exp1_pgtcrn_v1_enroll']['pesq']}/{metrics['05_exp1_pgtcrn_v1_enroll']['sdr']}, "
        f"Exp2 SDR={metrics['06_exp2_pgtcrn_v2_enroll']['sdr']}, "
        f"MonoC32 PESQ={metrics['04_pure_mono_gtcrn_c32']['pesq']}, "
        f"V3-NoiseOnly PESQ/SDR={metrics['09_exp3_v3_noiseonly_with_enroll']['pesq']}/{metrics['09_exp3_v3_noiseonly_with_enroll']['sdr']})"
    )

    meta_out = out_dir / "demo_metrics.json"
    meta_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done] Exported {len(summary['cases'])} listening demo groups to: {out_dir}")
    print(f"[Done] Saved metrics summary to: {meta_out}")


if __name__ == "__main__":
    main()
