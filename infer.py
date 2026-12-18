"""
Dual-benchmark evaluation & ablation script for ESEtrain:
  1. Fixed VCTK+DNS3 PSE Test Set (2,000 samples: 1,000 `no_interferer` + 1,000 `with_interferer`):
       - Evaluates Noisy baseline, `with_enroll`, and `no_enroll` modes.
       - Reports Overall, `by_condition`, `by_snr_db`, `by_sir_db`, AND ECAPA `spk_sim`.
  2. Standard VoiceBank-DEMAND 16k Test Set (824 samples, unseen speakers `p232`, `p257`):
       - Evaluates Noisy baseline, `with_enroll`, and `no_enroll` modes for direct comparison
         against pure monaural `SEtrain` (`GTCRN_Half`).
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import FixedPSEEvalDataset, VoiceBankPSETestDataset
from metrics import compute_sample_metrics
from models import PretrainedSpeakerEncoder, build_model


def _safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _eval_pair(clean_np, est_np, sr):
    return compute_sample_metrics(clean_np, est_np, sr=sr)


def _aggregate(records):
    if not records:
        return {}
    out = {"count": len(records)}
    for k in ("pesq", "stoi", "sisnr", "sdr", "spk_sim"):
        vals = [r[k] for r in records if r.get(k) is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
    return out


@torch.inference_mode()
def evaluate_dataset(
    model,
    dataset,
    device: torch.device,
    sr: int = 16000,
    n_jobs: int = 8,
    save_dir: Path = None,
    spk_encoder: PretrainedSpeakerEncoder = None,
    eval_noisy: bool = False,
    meta_by_id: dict = None,
    desc: str = "Eval",
):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
    pairs = []
    meta_records = []

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for noisy, clean, spk_emb, real_len, utt_ids, conds in tqdm(loader, ncols=105, desc=desc):
        utt_id = utt_ids[0]
        cond = conds[0]
        L = int(real_len[0].item())

        clean_t = clean[:, :L]
        if eval_noisy:
            est_t = noisy[:, :L]
        else:
            est_t = model(noisy.to(device), spk_emb.to(device))[:, :L].cpu()

        spk_sim = None
        if spk_encoder is not None:
            # Pad short utterances for stable ECAPA stats
            e_in = est_t.to(device)
            c_in = clean_t.to(device)
            if e_in.shape[-1] < 24000:
                pad_n = 24000 - e_in.shape[-1]
                e_in = F.pad(e_in, (0, pad_n), mode="circular")
                c_in = F.pad(c_in, (0, pad_n), mode="circular")
            emb_e = spk_encoder(e_in, l2_norm=True)
            emb_c = spk_encoder(c_in, l2_norm=True)
            spk_sim = float(F.cosine_similarity(emb_e, emb_c, dim=-1).item())

        est_np = est_t[0].numpy().astype(np.float32)
        clean_np = clean_t[0].numpy().astype(np.float32)

        if save_dir is not None and not eval_noisy:
            out_wav = save_dir / f"{utt_id}.wav"
            if not out_wav.exists():
                sf.write(str(out_wav), est_np, sr, subtype="PCM_16")

        pairs.append((clean_np, est_np))
        meta_records.append({"utt_id": utt_id, "condition": cond, "spk_sim": spk_sim})

    metrics_list = Parallel(n_jobs=n_jobs)(delayed(_eval_pair)(c, e, sr) for c, e in pairs)
    full_records = []
    for m, mr in zip(metrics_list, meta_records):
        rec = {**mr, **m}
        if meta_by_id and mr["utt_id"] in meta_by_id:
            rec["snr_db"] = meta_by_id[mr["utt_id"]].get("snr_db", "")
            rec["sir_db"] = meta_by_id[mr["utt_id"]].get("sir_db", "")
        full_records.append(rec)

    res = {"overall": _aggregate(full_records)}

    by_cond = defaultdict(list)
    by_snr = defaultdict(list)
    by_sir = defaultdict(list)
    for r in full_records:
        by_cond[r["condition"]].append(r)
        if r.get("snr_db", "") != "":
            by_snr[str(r["snr_db"])].append(r)
        if r.get("sir_db", "") != "":
            by_sir[str(r["sir_db"])].append(r)

    if len(by_cond) > 1:
        res["by_condition"] = {k: _aggregate(v) for k, v in sorted(by_cond.items())}
    if by_snr:
        res["by_snr_db"] = {k: _aggregate(v) for k, v in sorted(by_snr.items(), key=lambda x: float(x[0]))}
    if by_sir:
        res["by_sir_db"] = {k: _aggregate(v) for k, v in sorted(by_sir.items(), key=lambda x: float(x[0]))}
    return res


def main():
    parser = argparse.ArgumentParser(description="Evaluate ESEtrain model on VCTK+DNS PSE & VoiceBank-DEMAND")
    parser.add_argument("--exp_dir", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default=None, help="Defaults to <exp_dir>/checkpoints/best_model.tar")
    parser.add_argument("--pse_test_dir", type=str, default="/mnt/data/project/wxl_project/pse_data/vctk_dns_pse_v1/test")
    parser.add_argument("--vbd_noisy_dir", type=str, default="/mnt/data/wxl/VoiceBank-DEMAND/16k/test_noisy")
    parser.add_argument("--vbd_clean_dir", type=str, default="/mnt/data/wxl/VoiceBank-DEMAND/16k/test_clean")
    parser.add_argument("--vbd_embeds", type=str, default="/mnt/data/project/wxl_project/pse_data/vbd_test_ecapa_embeds.pt")
    parser.add_argument("--ecapa_ckpt", type=str, default="/mnt/data/project/wxl_project/ECAPA-TDNN/exps/pretrain.model")
    parser.add_argument("-D", "--device", type=str, default="0")
    parser.add_argument("--n_jobs", type=int, default=8)
    parser.add_argument("--save_wavs", action="store_true")
    parser.add_argument("--skip_vbd", action="store_true")
    args = parser.parse_args()

    if args.device.lower() != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")

    exp_dir = Path(args.exp_dir)
    cfg = OmegaConf.load(str(exp_dir / "config.yaml"))
    net_cfg = OmegaConf.to_container(cfg.network_config, resolve=True)
    model_name = net_cfg.get("name", "pGTCRN_Half")
    model = build_model(**net_cfg).to(device).eval()

    ckpt_path = Path(args.ckpt) if args.ckpt else (exp_dir / "checkpoints" / "best_model.tar")
    ck = _safe_torch_load(str(ckpt_path), map_location=device)
    model.load_state_dict(ck["model"])
    print(f"[Infer] Loaded {model_name} from {ckpt_path} (epoch={ck.get('epoch')}, best_score={ck.get('best_score')})")

    spk_encoder = None
    if args.ecapa_ckpt and Path(args.ecapa_ckpt).exists():
        spk_encoder = PretrainedSpeakerEncoder(ckpt_path=args.ecapa_ckpt, C=1024, emb_dim=192, freeze=True).to(device)

    report = {
        "exp_dir": str(exp_dir),
        "model_name": model_name,
        "ckpt_epoch": ck.get("epoch"),
        "params": sum(p.numel() for p in model.parameters()),
    }

    # 1. Fixed VCTK+DNS PSE Test Set
    pse_dir = Path(args.pse_test_dir)
    if pse_dir.exists():
        with open(pse_dir / "metadata.csv", "r", encoding="utf-8") as f:
            meta_by_id = {r["utt_id"]: r for r in csv.DictReader(f)}

        ds_with = FixedPSEEvalDataset(str(pse_dir), use_enroll=True)
        ds_no = FixedPSEEvalDataset(str(pse_dir), use_enroll=False)

        pse_rep = {}
        pse_rep["noisy"] = evaluate_dataset(
            model, ds_with, device, n_jobs=args.n_jobs, spk_encoder=spk_encoder,
            eval_noisy=True, meta_by_id=meta_by_id, desc="PSE Test [Noisy]"
        )
        pse_rep["with_enroll"] = evaluate_dataset(
            model, ds_with, device, n_jobs=args.n_jobs,
            save_dir=(exp_dir / "test_pse_with_enroll") if args.save_wavs else None,
            spk_encoder=spk_encoder, eval_noisy=False, meta_by_id=meta_by_id, desc="PSE Test [With Enroll]"
        )
        if model_name != "GTCRN_Half":
            pse_rep["no_enroll"] = evaluate_dataset(
                model, ds_no, device, n_jobs=args.n_jobs,
                save_dir=(exp_dir / "test_pse_no_enroll") if args.save_wavs else None,
                spk_encoder=spk_encoder, eval_noisy=False, meta_by_id=meta_by_id, desc="PSE Test [No Enroll]"
            )
        report["vctk_dns_pse_test"] = pse_rep

    # 2. Standard VoiceBank-DEMAND 16k Test Set (824 samples, unseen p232 & p257)
    if (not args.skip_vbd) and Path(args.vbd_noisy_dir).exists() and Path(args.vbd_embeds).exists():
        vbd_with = VoiceBankPSETestDataset(args.vbd_noisy_dir, args.vbd_clean_dir, args.vbd_embeds, use_enroll=True)
        vbd_no = VoiceBankPSETestDataset(args.vbd_noisy_dir, args.vbd_clean_dir, args.vbd_embeds, use_enroll=False)
        vbd_rep = {}
        vbd_rep["noisy"] = evaluate_dataset(
            model, vbd_with, device, n_jobs=args.n_jobs, spk_encoder=spk_encoder,
            eval_noisy=True, desc="VBD Test [Noisy]"
        )
        vbd_rep["with_enroll"] = evaluate_dataset(
            model, vbd_with, device, n_jobs=args.n_jobs,
            save_dir=(exp_dir / "test_vbd_with_enroll") if args.save_wavs else None,
            spk_encoder=spk_encoder, eval_noisy=False, desc="VBD Test [With Enroll]"
        )
        if model_name != "GTCRN_Half":
            vbd_rep["no_enroll"] = evaluate_dataset(
                model, vbd_no, device, n_jobs=args.n_jobs,
                spk_encoder=spk_encoder, eval_noisy=False, desc="VBD Test [No Enroll]"
            )
        report["voicebank_demand_test"] = vbd_rep

    out_json = exp_dir / "eval_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ EVALUATION SUMMARY ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved detailed report to: {out_json}")


if __name__ == "__main__":
    main()
