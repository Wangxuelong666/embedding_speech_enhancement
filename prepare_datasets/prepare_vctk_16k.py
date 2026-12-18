"""
Step 1 of PSE dataset preparation:
  1. Converts raw VCTK 0.92 `mic2` (48 kHz FLAC) -> 16 kHz mono PCM16 WAV (crash-resumable, parallel).
  2. Creates deterministic, strictly disjoint speaker splits (88 train / 10 val / 10 test),
     explicitly pinning VoiceBank-DEMAND test speakers (`p232`, `p257`) into the TEST split
     so cross-dataset evaluation on VoiceBank-DEMAND has ZERO speaker leakage.
  3. Creates strictly disjoint DNS3 noise splits (85% train / 7.5% val / 7.5% test).
  4. Saves complete manifest to `<out_dir>/splits_manifest.json`.
"""

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm


PINNED_TEST_SPEAKERS = ("p232", "p257")  # VoiceBank-DEMAND test speakers -> NEVER in train/val!


def _convert_one(task):
    src_path, dst_path, target_sr = task
    dst = Path(dst_path)
    if dst.exists() and dst.stat().st_size > 1024:
        try:
            info = sf.info(str(dst))
            if info.samplerate == target_sr and info.frames >= int(0.5 * target_sr):
                return str(dst), int(info.frames), "skipped"
        except Exception:
            pass

    wav, sr = sf.read(str(src_path), dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        # 48000 -> 16000 is exact 1:3 polyphase decimation
        g = int(np.gcd(sr, target_sr))
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)

    # Peak safety clip
    peak = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
    if peak > 0.99:
        wav = wav * (0.99 / peak)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.wav")
    sf.write(str(tmp), wav, target_sr, subtype="PCM_16")
    os.replace(str(tmp), str(dst))
    return str(dst), int(len(wav)), "converted"


def main():
    parser = argparse.ArgumentParser(description="Prepare 16 kHz VCTK & disjoint VCTK+DNS3 split manifest")
    parser.add_argument(
        "--raw_vctk_dir",
        type=str,
        default="/mnt/data/project/wxl_project/binaural_data/raw/vctk_mic2",
    )
    parser.add_argument(
        "--dns_noise_dir",
        type=str,
        default="/mnt/data/wxl/ICASSP_2021_DNS_Challenge/datasets/noise",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/mnt/data/project/wxl_project/pse_data",
    )
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--n_val_spks", type=int, default=10)
    parser.add_argument("--n_test_spks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    raw_vctk = Path(args.raw_vctk_dir)
    out_dir = Path(args.out_dir)
    vctk_16k = out_dir / "vctk_16k"
    vctk_16k.mkdir(parents=True, exist_ok=True)

    spk_dirs = sorted([d for d in raw_vctk.iterdir() if d.is_dir()])
    assert len(spk_dirs) >= args.n_val_spks + args.n_test_spks + 10, f"Too few speakers in {raw_vctk}: {len(spk_dirs)}"
    print(f"Found {len(spk_dirs)} speakers in {raw_vctk}")

    tasks = []
    for sd in spk_dirs:
        spk = sd.name
        audio_files = sorted(list(sd.glob("*.flac")) + list(sd.glob("*.wav")))
        for f in audio_files:
            # Normalize stem: p225_001_mic2.flac -> p225/p225_001_mic2.wav
            dst = vctk_16k / spk / f"{f.stem}.wav"
            tasks.append((str(f), str(dst), args.sr))

    print(f"Converting/verifying {len(tasks)} VCTK utterances to {args.sr} Hz WAV ({args.workers} workers)...")
    converted = 0
    skipped = 0
    spk_to_files = {}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_convert_one, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), ncols=100, desc="VCTK->16k"):
            dst_str, frames, status = fut.result()
            if status == "converted":
                converted += 1
            else:
                skipped += 1
            # Filter ultra-short clips (< 1.0 s)
            if frames >= args.sr:
                rel = Path(dst_str).relative_to(vctk_16k).as_posix()
                spk = rel.split("/")[0]
                spk_to_files.setdefault(spk, []).append({"rel_path": rel, "frames": frames})

    for spk in spk_to_files:
        spk_to_files[spk].sort(key=lambda x: x["rel_path"])

    print(f"Done VCTK 16k: converted={converted}, skipped={skipped}, valid_spks={len(spk_to_files)}")

    # Deterministic speaker split pinning VoiceBank-DEMAND test speakers into TEST
    all_spks = sorted(spk_to_files.keys())
    pinned_test = [s for s in PINNED_TEST_SPEAKERS if s in spk_to_files]
    remaining = [s for s in all_spks if s not in pinned_test]

    rng = random.Random(args.seed)
    rng.shuffle(remaining)

    n_extra_test = args.n_test_spks - len(pinned_test)
    test_spks = sorted(pinned_test + remaining[:n_extra_test])
    val_spks = sorted(remaining[n_extra_test : n_extra_test + args.n_val_spks])
    train_spks = sorted(remaining[n_extra_test + args.n_val_spks :])

    assert set(train_spks).isdisjoint(val_spks)
    assert set(train_spks).isdisjoint(test_spks)
    assert set(val_spks).isdisjoint(test_spks)
    for s in pinned_test:
        assert s in test_spks and s not in train_spks and s not in val_spks

    # Strictly disjoint DNS3 noise split (85% train / 7.5% val / 7.5% test)
    dns_dir = Path(args.dns_noise_dir)
    noise_files = sorted([str(p) for p in dns_dir.glob("*.wav")])
    assert len(noise_files) > 1000, f"Expected DNS3 noise wavs in {dns_dir}, found {len(noise_files)}"
    noise_rng = random.Random(args.seed + 1)
    noise_rng.shuffle(noise_files)

    n_tot_noise = len(noise_files)
    n_val_noise = int(0.075 * n_tot_noise)
    n_test_noise = int(0.075 * n_tot_noise)
    val_noises = sorted(noise_files[:n_val_noise])
    test_noises = sorted(noise_files[n_val_noise : n_val_noise + n_test_noise])
    train_noises = sorted(noise_files[n_val_noise + n_test_noise :])

    manifest = {
        "seed": args.seed,
        "sr": args.sr,
        "vctk_16k_dir": str(vctk_16k),
        "dns_noise_dir": str(dns_dir),
        "pinned_test_speakers": pinned_test,
        "speakers": {
            "train": train_spks,
            "val": val_spks,
            "test": test_spks,
        },
        "vctk_utterances": spk_to_files,
        "noises": {
            "train": train_noises,
            "val": val_noises,
            "test": test_noises,
        },
    }

    manifest_path = out_dir / "splits_manifest.json"
    tmp_m = manifest_path.with_suffix(".tmp.json")
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(str(tmp_m), str(manifest_path))

    print(
        f"Saved {manifest_path}\n"
        f"  Speakers: train={len(train_spks)}, val={len(val_spks)}, test={len(test_spks)} (pinned={pinned_test})\n"
        f"  Utterances: train={sum(len(spk_to_files[s]) for s in train_spks)}, "
        f"val={sum(len(spk_to_files[s]) for s in val_spks)}, test={sum(len(spk_to_files[s]) for s in test_spks)}\n"
        f"  DNS3 noises: train={len(train_noises)}, val={len(val_noises)}, test={len(test_noises)}"
    )


if __name__ == "__main__":
    main()
