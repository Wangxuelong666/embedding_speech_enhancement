"""
Step 2 of PSE dataset preparation:
  - Uses the frozen VoxCeleb2-pretrained ECAPA-TDNN (`pretrain.model`) to extract
    L2-normalized 192-d speaker embeddings for:
      1. All 16 kHz VCTK utterances -> `<pse_data>/vctk_ecapa_embeds.pt` (~33 MB)
      2. All VoiceBank-DEMAND 16k test_clean utterances -> `<pse_data>/vbd_test_ecapa_embeds.pt`
  - Runs an automatic Speaker Verification audit on the 10 unseen VCTK test speakers
    (same-speaker vs cross-speaker cosine similarity and EER).
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models.ecapa_tdnn import PretrainedSpeakerEncoder


def _extract_dir_embeddings(encoder: PretrainedSpeakerEncoder, file_list, device, min_len=32000):
    """Extracts L2-normalized 192-d embeddings for each (key, abs_path) pair."""
    embeds = {}
    for key, path in tqdm(file_list, ncols=100, desc="ECAPA embed"):
        wav, sr = sf.read(str(path), dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        assert sr == 16000, f"Expected 16 kHz, got {sr} for {path}"
        if len(wav) < min_len:
            wav = np.pad(wav, (0, min_len - len(wav)), mode="wrap")
        wav_t = torch.from_numpy(wav).unsqueeze(0).to(device)
        with torch.no_grad():
            e = encoder(wav_t, l2_norm=True)[0].cpu().to(torch.float32)
        embeds[key] = e
    return embeds


def _audit_speaker_verification(embeds: dict, test_spks, vctk_utts, seed: int = 2026):
    rng = random.Random(seed)
    same_sims = []
    diff_sims = []

    spk_keys = {s: [u["rel_path"] for u in vctk_utts[s] if u["rel_path"] in embeds] for s in test_spks}
    for s in test_spks:
        keys = spk_keys[s]
        for _ in range(200):
            k1, k2 = rng.sample(keys, 2)
            same_sims.append(float(torch.dot(embeds[k1], embeds[k2])))

    for _ in range(2000):
        s1, s2 = rng.sample(test_spks, 2)
        k1 = rng.choice(spk_keys[s1])
        k2 = rng.choice(spk_keys[s2])
        diff_sims.append(float(torch.dot(embeds[k1], embeds[k2])))

    same_arr = np.array(same_sims)
    diff_arr = np.array(diff_sims)

    # Compute Equal Error Rate (EER)
    thresholds = np.linspace(-0.2, 1.0, 1201)
    best_eer = 1.0
    best_thr = 0.0
    for thr in thresholds:
        far = float((diff_arr >= thr).mean())
        frr = float((same_arr < thr).mean())
        if abs(far - frr) < abs(best_eer - 0.5) or (far + frr) / 2.0 < best_eer:
            if abs(far - frr) < 0.02:
                eer = 0.5 * (far + frr)
                if eer < best_eer:
                    best_eer = eer
                    best_thr = float(thr)

    return {
        "n_test_speakers": len(test_spks),
        "same_spk_cos_mean": round(float(same_arr.mean()), 4),
        "same_spk_cos_std": round(float(same_arr.std()), 4),
        "diff_spk_cos_mean": round(float(diff_arr.mean()), 4),
        "diff_spk_cos_std": round(float(diff_arr.std()), 4),
        "eer_percent": round(best_eer * 100.0, 3),
        "eer_threshold": round(best_thr, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Precompute ECAPA-TDNN speaker embeddings")
    parser.add_argument(
        "--manifest",
        type=str,
        default="/mnt/data/project/wxl_project/pse_data/splits_manifest.json",
    )
    parser.add_argument(
        "--ecapa_ckpt",
        type=str,
        default="/mnt/data/project/wxl_project/ECAPA-TDNN/exps/pretrain.model",
    )
    parser.add_argument(
        "--vbd_test_clean",
        type=str,
        default="/mnt/data/wxl/VoiceBank-DEMAND/16k/test_clean",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.manifest).parent
    vctk_16k = Path(manifest["vctk_16k_dir"])

    print(f"Loading pretrained ECAPA-TDNN from {args.ecapa_ckpt} on {device}...")
    encoder = PretrainedSpeakerEncoder(ckpt_path=args.ecapa_ckpt, C=1024, emb_dim=192, freeze=True).to(device)

    # 1. VCTK all utterances
    vctk_out = out_dir / "vctk_ecapa_embeds.pt"
    if vctk_out.exists():
        print(f"Loading existing {vctk_out} (delete to recompute)...")
        vctk_embeds = torch.load(str(vctk_out), map_location="cpu", weights_only=False)
    else:
        file_list = []
        for spk, utts in sorted(manifest["vctk_utterances"].items()):
            for u in utts:
                file_list.append((u["rel_path"], vctk_16k / u["rel_path"]))
        vctk_embeds = _extract_dir_embeddings(encoder, file_list, device)
        tmp = vctk_out.with_suffix(".tmp.pt")
        torch.save(vctk_embeds, str(tmp))
        os.replace(str(tmp), str(vctk_out))
        print(f"Saved {len(vctk_embeds)} VCTK embeddings to {vctk_out}")

    # Run speaker verification audit on unseen VCTK test speakers
    audit = _audit_speaker_verification(vctk_embeds, manifest["speakers"]["test"], manifest["vctk_utterances"])
    audit_path = out_dir / "ecapa_vctk_test_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[ECAPA Audit on 10 unseen VCTK test speakers] {json.dumps(audit)}")

    # 2. VoiceBank-DEMAND test_clean embeddings (for cross-dataset testing)
    vbd_dir = Path(args.vbd_test_clean)
    if vbd_dir.exists():
        vbd_out = out_dir / "vbd_test_ecapa_embeds.pt"
        vbd_files = [(p.name, p) for p in sorted(vbd_dir.glob("*.wav"))]
        vbd_embeds = _extract_dir_embeddings(encoder, vbd_files, device)
        tmp = vbd_out.with_suffix(".tmp.pt")
        torch.save(vbd_embeds, str(tmp))
        os.replace(str(tmp), str(vbd_out))
        print(f"Saved {len(vbd_embeds)} VoiceBank-DEMAND test embeddings to {vbd_out}")


if __name__ == "__main__":
    main()
