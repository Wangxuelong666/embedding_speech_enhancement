"""
Step 3 of PSE dataset preparation:
Synthesizes deterministic, crash-resumable fixed validation & test datasets (`vctk_dns_pse_v1`):
  - `val`  (default 2,000 samples: 1,000 `no_interferer` + 1,000 `with_interferer`)
  - `test` (default 2,000 samples: 1,000 `no_interferer` + 1,000 `with_interferer`)

For every sample:
  - Uses ONLY speakers & DNS3 noises from that split (strict zero leakage).
  - Applies gentle energy-based leading/trailing silence trim so target & interferer
    have genuine speech overlap.
  - Saves `noisy/{id}.wav`, `clean/{id}.wav`, `enroll/{id}.wav` (concatenation of 2 OTHER
    clean utterances of the same target speaker, ~4-6s, strictly disjoint from mixture!).
  - Computes real ECAPA-TDNN embedding from `enroll/{id}.wav` -> `enroll_embeds.pt`.
  - Records full stratified metadata in `metadata.csv`.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models.ecapa_tdnn import PretrainedSpeakerEncoder


def trim_silence(wav: np.ndarray, sr: int = 16000, top_db: float = 35.0, margin_s: float = 0.08) -> np.ndarray:
    """Gentle energy-based leading/trailing silence trim preserving natural onset/offset."""
    if wav.size < int(0.3 * sr):
        return wav
    frame_len = 400
    hop = 160
    n_frames = max(1, (len(wav) - frame_len) // hop + 1)
    rms = np.array(
        [np.sqrt(np.mean(wav[i * hop : i * hop + frame_len] ** 2) + 1e-12) for i in range(n_frames)],
        dtype=np.float32,
    )
    peak = float(np.max(rms))
    if peak < 1e-5:
        return wav
    thresh = peak * (10.0 ** (-top_db / 20.0))
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return wav
    margin = int(margin_s * sr)
    start = max(0, int(active[0]) * hop - margin)
    end = min(len(wav), int(active[-1]) * hop + frame_len + margin)
    return wav[start:end]


def fit_length(wav: np.ndarray, target_len: int, rng: np.random.Generator, loop_if_short: bool = False) -> np.ndarray:
    if len(wav) >= target_len:
        start = int(rng.integers(0, len(wav) - target_len + 1))
        return wav[start : start + target_len].astype(np.float32)
    if loop_if_short and len(wav) > 0:
        reps = int(np.ceil(target_len / len(wav)))
        tiled = np.tile(wav, reps)
        return tiled[:target_len].astype(np.float32)
    # Place at random offset or zero-pad tail
    out = np.zeros(target_len, dtype=np.float32)
    max_off = min(target_len - len(wav), int(0.35 * target_len))
    off = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
    out[off : off + len(wav)] = wav
    return out


def active_power(wav: np.ndarray) -> float:
    """Computes power over active frames (top 30 dB) so SNR/SIR reflects perceived speech level."""
    abs_w = np.abs(wav)
    peak = float(np.max(abs_w)) if abs_w.size > 0 else 0.0
    if peak < 1e-6:
        return 1e-12
    mask = abs_w >= peak * (10.0 ** (-30.0 / 20.0))
    if not np.any(mask):
        return float(np.mean(wav ** 2) + 1e-12)
    return float(np.mean(wav[mask] ** 2) + 1e-12)


def _atomic_write_wav(path: Path, wav: np.ndarray, sr: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), wav.astype(np.float32), sr, subtype="PCM_16")
    os.replace(str(tmp), str(path))


def build_split(
    split_name: str,
    manifest: dict,
    out_root: Path,
    encoder: PretrainedSpeakerEncoder,
    device: torch.device,
    n_no_interf: int = 1000,
    n_with_interf: int = 1000,
    duration_s: float = 3.0,
    enroll_utts_count: int = 2,
    seed: int = 2026,
):
    sr = int(manifest["sr"])
    target_len = int(round(duration_s * sr))
    vctk_dir = Path(manifest["vctk_16k_dir"])
    spks = manifest["speakers"][split_name]
    vctk_utts = manifest["vctk_utterances"]
    noises = manifest["noises"][split_name]

    split_dir = out_root / split_name
    noisy_dir = split_dir / "noisy"
    clean_dir = split_dir / "clean"
    enroll_dir = split_dir / "enroll"
    for d in (noisy_dir, clean_dir, enroll_dir):
        d.mkdir(parents=True, exist_ok=True)

    done_marker = split_dir / f".{split_name}_done"
    meta_path = split_dir / "metadata.csv"
    emb_path = split_dir / "enroll_embeds.pt"
    if done_marker.exists() and meta_path.exists() and emb_path.exists():
        print(f"[{split_name}] Already complete ({done_marker}), skipping.")
        return

    # Stratified SNR/SIR grids for clean test breakdowns
    snr_grid = [-5.0, 0.0, 5.0, 10.0, 15.0]
    sir_grid = [-5.0, 0.0, 5.0, 10.0]

    total = n_no_interf + n_with_interf
    rows = []
    enroll_embeds = {}

    split_seed_offset = 100000 if split_name == "val" else 200000

    for idx in tqdm(range(total), ncols=100, desc=f"Build {split_name}"):
        rng = np.random.default_rng(seed + split_seed_offset + idx)
        cond = "no_interferer" if idx < n_no_interf else "with_interferer"
        utt_id = f"{split_name}_{idx:05d}_{cond}"

        noisy_p = noisy_dir / f"{utt_id}.wav"
        clean_p = clean_dir / f"{utt_id}.wav"
        enroll_p = enroll_dir / f"{utt_id}.wav"

        # Deterministic selection of target speaker, utterance, and 2 distinct enrollment utterances
        target_spk = str(spks[int(rng.integers(0, len(spks)))])
        spk_pool = vctk_utts[target_spk]
        chosen_indices = rng.choice(len(spk_pool), size=1 + enroll_utts_count, replace=False)
        target_rel = spk_pool[int(chosen_indices[0])]["rel_path"]
        enroll_rels = [spk_pool[int(i)]["rel_path"] for i in chosen_indices[1:]]

        # Deterministic SNR & SIR
        if split_name == "test":
            snr_db = float(snr_grid[idx % len(snr_grid)])
            sir_db = float(sir_grid[(idx // len(snr_grid)) % len(sir_grid)]) if cond == "with_interferer" else None
        else:
            snr_db = float(np.round(rng.uniform(-5.0, 15.0), 2))
            sir_db = float(np.round(rng.uniform(-5.0, 10.0), 2)) if cond == "with_interferer" else None

        noise_path = str(noises[int(rng.integers(0, len(noises)))])
        interf_spk = ""
        interf_rel = ""
        if cond == "with_interferer":
            other_spks = [s for s in spks if s != target_spk]
            interf_spk = str(other_spks[int(rng.integers(0, len(other_spks)))])
            i_pool = vctk_utts[interf_spk]
            interf_rel = i_pool[int(rng.integers(0, len(i_pool)))]["rel_path"]

        # Skip synthesizing audio if all 3 wavs exist and are valid
        need_synth = True
        if noisy_p.exists() and clean_p.exists() and enroll_p.exists():
            try:
                if (
                    sf.info(str(noisy_p)).frames == target_len
                    and sf.info(str(clean_p)).frames == target_len
                    and sf.info(str(enroll_p)).frames >= sr
                ):
                    need_synth = False
            except Exception:
                need_synth = True

        if need_synth:
            s_raw, _ = sf.read(str(vctk_dir / target_rel), dtype="float32")
            s_trim = trim_silence(s_raw, sr=sr)
            clean = fit_length(s_trim, target_len, rng, loop_if_short=False)
            p_clean = active_power(clean)

            # Background noise scaled to snr_db
            n_raw, n_sr = sf.read(noise_path, dtype="float32")
            if n_raw.ndim == 2:
                n_raw = n_raw.mean(axis=1)
            noise = fit_length(n_raw, target_len, rng, loop_if_short=True)
            p_noise = float(np.mean(noise ** 2) + 1e-12)
            noise_scale = np.sqrt(p_clean / (p_noise * (10.0 ** (snr_db / 10.0))))
            noisy = clean + noise * noise_scale

            if cond == "with_interferer":
                i_raw, _ = sf.read(str(vctk_dir / interf_rel), dtype="float32")
                i_trim = trim_silence(i_raw, sr=sr)
                interf = fit_length(i_trim, target_len, rng, loop_if_short=False)
                p_interf = active_power(interf)
                interf_scale = np.sqrt(p_clean / (p_interf * (10.0 ** (sir_db / 10.0))))
                noisy = noisy + interf * interf_scale

            # Shared peak normalization to 0.90 (preserving exact scale between noisy & clean)
            peak = float(max(np.max(np.abs(noisy)), np.max(np.abs(clean)), 1e-6))
            if peak > 0.90:
                gain = 0.90 / peak
                noisy = noisy * gain
                clean = clean * gain

            # Build real enrollment waveform by concatenating trimmed enrollment utterances (cap at 8s)
            enroll_chunks = []
            for er in enroll_rels:
                ew, _ = sf.read(str(vctk_dir / er), dtype="float32")
                enroll_chunks.append(trim_silence(ew, sr=sr))
            enroll_wav = np.concatenate(enroll_chunks, axis=0)
            if len(enroll_wav) > 8 * sr:
                enroll_wav = enroll_wav[: 8 * sr]
            if len(enroll_wav) < 2 * sr:
                enroll_wav = np.pad(enroll_wav, (0, 2 * sr - len(enroll_wav)), mode="wrap")
            e_peak = float(np.max(np.abs(enroll_wav)) + 1e-6)
            if e_peak > 0.90:
                enroll_wav = enroll_wav * (0.90 / e_peak)

            _atomic_write_wav(noisy_p, noisy, sr)
            _atomic_write_wav(clean_p, clean, sr)
            _atomic_write_wav(enroll_p, enroll_wav, sr)
        else:
            enroll_wav, _ = sf.read(str(enroll_p), dtype="float32")

        # Extract L2-normalized ECAPA embedding from actual enrollment audio
        ew_t = torch.from_numpy(enroll_wav.astype(np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = encoder(ew_t, l2_norm=True)[0].cpu().to(torch.float32)
        enroll_embeds[utt_id] = emb

        rows.append(
            {
                "utt_id": utt_id,
                "condition": cond,
                "target_spk": target_spk,
                "target_src": target_rel,
                "interf_spk": interf_spk,
                "interf_src": interf_rel,
                "noise_src": Path(noise_path).name,
                "snr_db": snr_db,
                "sir_db": "" if sir_db is None else sir_db,
                "enroll_srcs": ";".join(enroll_rels),
            }
        )

    # Atomic write metadata & embeddings
    tmp_csv = meta_path.with_suffix(".tmp.csv")
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(tmp_csv), str(meta_path))

    tmp_pt = emb_path.with_suffix(".tmp.pt")
    torch.save(enroll_embeds, str(tmp_pt))
    os.replace(str(tmp_pt), str(emb_path))

    done_marker.write_text(f"count={total}\n", encoding="utf-8")
    print(f"[{split_name}] Completed {total} samples ({n_no_interf} no_interferer + {n_with_interf} with_interferer).")


def main():
    parser = argparse.ArgumentParser(description="Build fixed deterministic Val & Test sets for PSE")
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
        "--out_root",
        type=str,
        default="/mnt/data/project/wxl_project/pse_data/vctk_dns_pse_v1",
    )
    parser.add_argument("--val_per_cond", type=int, default=1000)
    parser.add_argument("--test_per_cond", type=int, default=1000)
    parser.add_argument("--duration_s", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    encoder = PretrainedSpeakerEncoder(ckpt_path=args.ecapa_ckpt, C=1024, emb_dim=192, freeze=True).to(device)

    build_split(
        "val",
        manifest,
        out_root,
        encoder,
        device,
        n_no_interf=args.val_per_cond,
        n_with_interf=args.val_per_cond,
        duration_s=args.duration_s,
        seed=args.seed,
    )
    build_split(
        "test",
        manifest,
        out_root,
        encoder,
        device,
        n_no_interf=args.test_per_cond,
        n_with_interf=args.test_per_cond,
        duration_s=args.duration_s,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
