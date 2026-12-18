"""
Exp #2 Multi-Speaker Expansion:
Adds ~1,700 additional distinct training speakers from DNS3 `read_speech` (LibriVox,
16 kHz mono WAV, exact `reader_XXXXX` speaker IDs) into the training pool while keeping
Validation and Test speakers/noises 100% IDENTICAL to `vctk_dns_pse_v1` (zero leakage!).

Extracts L2-normalized 192-d ECAPA-TDNN embeddings using batched GPU inference (~1 min on RTX 4090):
  - Caps at `max_utts_per_spk` (default 12) utterances per reader (>= `min_utts_per_spk`, default 5)
  - Reads up to 6.0 s active segment per file for fast, high-SNR speaker embedding extraction
  - Writes `<out_dir>/dns_read_ecapa_embeds.pt` and `<out_dir>/splits_manifest_multispk.json`
"""

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models.ecapa_tdnn import PretrainedSpeakerEncoder


def _read_fixed_clip(path: Path, clip_len: int = 96000, min_len: int = 32000):
    """Reads up to 6.0 s from the middle of a 16 kHz wav file without loading the full 30s file."""
    try:
        info = sf.info(str(path))
        if info.samplerate != 16000 or info.frames < min_len:
            return None, 0
        total = int(info.frames)
        if total >= clip_len:
            start = (total - clip_len) // 2
            wav, _ = sf.read(str(path), dtype="float32", start=start, stop=start + clip_len)
        else:
            wav, _ = sf.read(str(path), dtype="float32")
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            wav = np.pad(wav, (0, clip_len - len(wav)), mode="wrap")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if np.max(np.abs(wav)) < 1e-4:
            return None, 0
        return wav.astype(np.float32), total
    except Exception:
        return None, 0


def main():
    parser = argparse.ArgumentParser(description="Expand training speaker pool with DNS3 read_speech")
    parser.add_argument(
        "--base_manifest",
        type=str,
        default="/mnt/data/project/wxl_project/pse_data/splits_manifest.json",
    )
    parser.add_argument(
        "--dns_read_dir",
        type=str,
        default="/mnt/data/wxl/ICASSP_2021_DNS_Challenge/datasets/clean/read_speech",
    )
    parser.add_argument(
        "--ecapa_ckpt",
        type=str,
        default="/mnt/data/project/wxl_project/ECAPA-TDNN/exps/pretrain.model",
    )
    parser.add_argument("--min_utts_per_spk", type=int, default=5)
    parser.add_argument("--max_utts_per_spk", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.base_manifest).parent
    out_manifest = out_dir / "splits_manifest_multispk.json"
    out_embeds = out_dir / "dns_read_ecapa_embeds.pt"

    base_manifest = json.loads(Path(args.base_manifest).read_text(encoding="utf-8"))
    dns_dir = Path(args.dns_read_dir)
    pat = re.compile(r"reader_(\d+)")

    spk_files = defaultdict(list)
    for p in sorted(dns_dir.glob("*.wav")):
        m = pat.search(p.name)
        if m:
            spk_files[f"dns_r{m.group(1)}"].append(p)

    rng = random.Random(args.seed)
    selected = []  # list of (spk_id, fname, Path)
    for spk, paths in sorted(spk_files.items()):
        if len(paths) < args.min_utts_per_spk:
            continue
        if len(paths) > args.max_utts_per_spk:
            paths = sorted(rng.sample(paths, args.max_utts_per_spk))
        for p in paths:
            selected.append((spk, p.name, p))

    print(
        f"Selected {len(selected)} utterances across {len(set(s for s, _, _ in selected))} DNS3 read_speech speakers "
        f"(min>={args.min_utts_per_spk}, max<={args.max_utts_per_spk}/spk)."
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    encoder = PretrainedSpeakerEncoder(ckpt_path=args.ecapa_ckpt, C=1024, emb_dim=192, freeze=True).to(device)

    dns_embeds = {}
    dns_utterances = defaultdict(list)

    batch_wavs = []
    batch_meta = []

    def _flush():
        if not batch_wavs:
            return
        x = torch.from_numpy(np.stack(batch_wavs, axis=0)).to(device)
        with torch.no_grad():
            embs = encoder(x, l2_norm=True).cpu().to(torch.float32)
        for (spk, fname, frames), e in zip(batch_meta, embs):
            dns_embeds[fname] = e
            dns_utterances[spk].append({"rel_path": fname, "frames": frames})
        batch_wavs.clear()
        batch_meta.clear()

    for spk, fname, path in tqdm(selected, ncols=100, desc="DNS3 ECAPA"):
        wav, frames = _read_fixed_clip(path, clip_len=96000, min_len=32000)
        if wav is None:
            continue
        batch_wavs.append(wav)
        batch_meta.append((spk, fname, frames))
        if len(batch_wavs) >= args.batch_size:
            _flush()
    _flush()

    # Keep only speakers with >= 2 valid utterances (so target & enrollment are always distinct!)
    dns_valid_utts = {s: u for s, u in sorted(dns_utterances.items()) if len(u) >= 2}
    dns_valid_spks = sorted(dns_valid_utts.keys())
    valid_keys = {u["rel_path"] for ulist in dns_valid_utts.values() for u in ulist}
    dns_embeds = {k: v for k, v in dns_embeds.items() if k in valid_keys}

    # Audit cosine separation on 100 random DNS3 speakers
    same_s, diff_s = [], []
    audit_spks = rng.sample(dns_valid_spks, min(100, len(dns_valid_spks)))
    for s in audit_spks:
        keys = [u["rel_path"] for u in dns_valid_utts[s]]
        k1, k2 = rng.sample(keys, 2)
        same_s.append(float(torch.dot(dns_embeds[k1], dns_embeds[k2])))
    for _ in range(500):
        s1, s2 = rng.sample(audit_spks, 2)
        k1 = rng.choice(dns_valid_utts[s1])["rel_path"]
        k2 = rng.choice(dns_valid_utts[s2])["rel_path"]
        diff_s.append(float(torch.dot(dns_embeds[k1], dns_embeds[k2])))
    print(
        f"[DNS3 ECAPA Audit] valid_spks={len(dns_valid_spks)}, valid_utts={len(dns_embeds)} | "
        f"same_cos={np.mean(same_s):.4f}±{np.std(same_s):.4f} vs diff_cos={np.mean(diff_s):.4f}±{np.std(diff_s):.4f}"
    )

    tmp_pt = out_embeds.with_suffix(".tmp.pt")
    torch.save(dns_embeds, str(tmp_pt))
    os.replace(str(tmp_pt), str(out_embeds))

    # Build expanded manifest (preserves VCTK train/val/test & DNS3 noise splits identically!)
    expanded = dict(base_manifest)
    expanded["dns_read_dir"] = str(dns_dir)
    expanded["dns_train_speakers"] = dns_valid_spks
    expanded["dns_utterances"] = dns_valid_utts
    tmp_json = out_manifest.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(expanded, indent=2), encoding="utf-8")
    os.replace(str(tmp_json), str(out_manifest))

    total_train_spks = len(expanded["speakers"]["train"]) + len(dns_valid_spks)
    print(f"Saved {out_embeds} ({out_embeds.stat().st_size/1e6:.1f} MB) and {out_manifest}")
    print(f"Total training speakers: {len(expanded['speakers']['train'])} VCTK + {len(dns_valid_spks)} DNS3 = {total_train_spks}!")


if __name__ == "__main__":
    main()
