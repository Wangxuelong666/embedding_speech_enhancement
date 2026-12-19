"""
Datasets for Personalized Speech Enhancement (ESEtrain):
  1. `DynamicPSETrainDataset`:
       - On-the-fly mixing from 88 train VCTK speakers + train DNS3 noises (zero disk bloat!).
       - Mixes `no_interferer` (background noise only) and `with_interferer` (interfering
         train speaker + optional background noise).
       - Uses precomputed 192-d ECAPA-TDNN embeddings (`vctk_ecapa_embeds.pt`), averaging
         1–3 OTHER utterances of the target speaker per step to match real 2–8s enrollment.
       - **Smart Enrollment Dropout**: ONLY drops `spk_emb` to zeros on `no_interferer`
         samples (prob `p_enroll_drop`, never on `with_interferer` samples!) so a single
         model seamlessly supports both personalized & no-enrollment fallback modes.
  2. `FixedPSEEvalDataset`:
       - Deterministic fixed Val / Test sets built by `prepare_datasets/build_fixed_eval_sets.py`.
       - Supports `use_enroll=True/False` for paired with-enrollment vs no-enrollment ablation.
  3. `VoiceBankPSETestDataset`:
       - Standard VoiceBank-DEMAND 16k test set (824 files, unseen speakers `p232` & `p257`),
         deterministically paired with 2 OTHER clean utterances of the same speaker as enrollment.
  4. `SyntheticSmokeDataset`:
       - Pure in-memory synthetic dataset for fast local CPU CI/smoke tests.
"""

import csv
import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


def _safe_torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _trim_silence(wav: np.ndarray, sr: int = 16000, top_db: float = 35.0, margin_s: float = 0.08) -> np.ndarray:
    if wav.size < int(0.3 * sr):
        return wav
    frame_len = 400
    hop = 160
    n_frames = max(1, (len(wav) - frame_len) // hop + 1)
    # Fast vectorized RMS over strided windows
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop
    rms = np.sqrt(np.mean(wav[idx] ** 2, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak < 1e-5:
        return wav
    active = np.where(rms >= peak * (10.0 ** (-top_db / 20.0)))[0]
    if active.size == 0:
        return wav
    margin = int(margin_s * sr)
    start = max(0, int(active[0]) * hop - margin)
    end = min(len(wav), int(active[-1]) * hop + frame_len + margin)
    return wav[start:end]


def _fit_length(wav: np.ndarray, target_len: int, loop_if_short: bool = False) -> np.ndarray:
    if len(wav) >= target_len:
        start = random.randint(0, len(wav) - target_len)
        return wav[start : start + target_len].astype(np.float32)
    if loop_if_short and len(wav) > 0:
        reps = int(np.ceil(target_len / len(wav)))
        return np.tile(wav, reps)[:target_len].astype(np.float32)
    out = np.zeros(target_len, dtype=np.float32)
    max_off = min(target_len - len(wav), int(0.35 * target_len))
    off = random.randint(0, max_off) if max_off > 0 else 0
    out[off : off + len(wav)] = wav
    return out


def _active_power(wav: np.ndarray) -> float:
    abs_w = np.abs(wav)
    peak = float(np.max(abs_w)) if abs_w.size > 0 else 0.0
    if peak < 1e-6:
        return 1e-12
    mask = abs_w >= peak * (10.0 ** (-30.0 / 20.0))
    if not np.any(mask):
        return float(np.mean(wav ** 2) + 1e-12)
    return float(np.mean(wav[mask] ** 2) + 1e-12)


def _read_speech_window(path: Path, sr: int = 16000, max_read_s: float = 6.0) -> np.ndarray:
    """Fast windowed reader for long utterances (e.g. 30s DNS3 read_speech) with silence retry."""
    max_frames = int(round(max_read_s * sr))
    info = sf.info(str(path))
    total = int(info.frames)
    if total <= max_frames:
        wav, _ = sf.read(str(path), dtype="float32")
    else:
        start = random.randint(0, total - max_frames)
        wav, _ = sf.read(str(path), dtype="float32", start=start, stop=start + max_frames)
        if np.max(np.abs(wav)) < 0.01:
            mid = max(0, (total - max_frames) // 2)
            wav, _ = sf.read(str(path), dtype="float32", start=mid, stop=mid + max_frames)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return wav.astype(np.float32)


def _apply_random_mic_eq(noisy: np.ndarray, clean: np.ndarray, sr: int = 16000, max_db: float = 8.0):
    """
    Applies the EXACT SAME smooth random microphone EQ (spectral tilt + mid-band bell)
    to both `noisy` and `clean` in the FFT domain, building invariance to cross-microphone
    frequency coloration (e.g. VCTK mic2 vs VoiceBank mic1) without altering SNR/SIR.
    """
    L = len(clean)
    freqs = np.fft.rfftfreq(L, d=1.0 / sr).astype(np.float32)
    log_f = np.log2(np.maximum(freqs, 100.0) / 1000.0)  # 0 at 1 kHz, ~+3 at 8 kHz, ~-3.3 at 100 Hz

    # Random spectral tilt across 200 Hz .. 8 kHz + random mid-band bell
    tilt_db = random.uniform(-max_db, max_db) * (np.clip(log_f, -2.5, 3.0) / 3.0)
    center_log = random.uniform(-1.3, 2.0)  # ~400 Hz .. 4000 Hz
    bw = random.uniform(0.6, 1.8)
    bell_db = random.uniform(-0.6 * max_db, 0.6 * max_db) * np.exp(-0.5 * ((log_f - center_log) / bw) ** 2)

    gain = (10.0 ** ((tilt_db + bell_db) / 20.0)).astype(np.float32)
    noisy_eq = np.fft.irfft(np.fft.rfft(noisy) * gain, n=L).astype(np.float32)
    clean_eq = np.fft.irfft(np.fft.rfft(clean) * gain, n=L).astype(np.float32)
    return noisy_eq, clean_eq


class DynamicPSETrainDataset(Dataset):
    """
    On-the-fly dynamic mixing dataset for personalized monaural speech enhancement.
    Supports both single-corpus VCTK (88 spks) and expanded VCTK + DNS3 read_speech (~1,800 spks),
    plus spherical embedding noise regularization and cross-microphone random EQ augmentation.
    """

    def __init__(
        self,
        manifest_path: str,
        embeds_path: str,
        dns_embeds_path: Optional[str] = None,
        vctk_sample_prob: float = 0.4,
        fs: int = 16000,
        length_in_seconds: float = 3.0,
        num_data_per_epoch: int = 10000,
        p_interferer: float = 0.5,
        p_noise_with_interf: float = 0.85,
        p_enroll_drop: float = 0.30,
        p_clean_identity: float = 0.0,
        emb_noise_std: float = 0.0,
        eq_aug_prob: float = 0.0,
        eq_max_db: float = 8.0,
        snr_range=(-5.0, 15.0),
        sir_range=(-5.0, 10.0),
        enroll_utt_range=(1, 3),
        emb_dim: int = 192,
    ):
        self.manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.vctk_dir = Path(self.manifest["vctk_16k_dir"])
        self.vctk_spks = list(self.manifest["speakers"]["train"])
        self.vctk_utts = {s: [u["rel_path"] for u in self.manifest["vctk_utterances"][s]] for s in self.vctk_spks}
        self.train_noises = list(self.manifest["noises"]["train"])
        self.vctk_embeds = _safe_torch_load(embeds_path)

        # Optional expanded DNS3 read_speech speaker pool (~1,700 extra speakers)
        self.use_dns_spks = False
        self.dns_dir = None
        self.dns_spks = []
        self.dns_utts = {}
        self.dns_embeds = {}
        if dns_embeds_path and "dns_train_speakers" in self.manifest:
            self.dns_dir = Path(self.manifest["dns_read_dir"])
            self.dns_embeds = _safe_torch_load(dns_embeds_path)
            self.dns_spks = list(self.manifest["dns_train_speakers"])
            self.dns_utts = {
                s: [u["rel_path"] for u in self.manifest["dns_utterances"][s] if u["rel_path"] in self.dns_embeds]
                for s in self.dns_spks
            }
            self.dns_spks = [s for s in self.dns_spks if len(self.dns_utts[s]) >= 2]
            self.use_dns_spks = len(self.dns_spks) > 0
            print(
                f"[DynamicPSETrainDataset] Multi-speaker pool active: "
                f"{len(self.vctk_spks)} VCTK + {len(self.dns_spks)} DNS3 = "
                f"{len(self.vctk_spks) + len(self.dns_spks)} train speakers "
                f"(vctk_prob={vctk_sample_prob}, eq_prob={eq_aug_prob}, emb_noise={emb_noise_std})"
            )

        # Keep VCTK flat list for backward-compatible single-corpus mode
        self.all_vctk_utts = [(s, rel) for s in self.vctk_spks for rel in self.vctk_utts[s] if rel in self.vctk_embeds]
        assert len(self.all_vctk_utts) > 0, "No valid VCTK training utterances with embeddings found."

        self.vctk_sample_prob = float(vctk_sample_prob)
        self.fs = fs
        self.L = int(round(length_in_seconds * fs))
        self.num_data_per_epoch = int(num_data_per_epoch)
        self.p_interferer = float(p_interferer)
        self.p_noise_with_interf = float(p_noise_with_interf)
        self.p_enroll_drop = float(p_enroll_drop)
        self.p_clean_identity = float(p_clean_identity)
        self.emb_noise_std = float(emb_noise_std)
        self.eq_aug_prob = float(eq_aug_prob)
        self.eq_max_db = float(eq_max_db)
        self.snr_range = tuple(snr_range)
        self.sir_range = tuple(sir_range)
        self.enroll_utt_range = tuple(enroll_utt_range)
        self.emb_dim = int(emb_dim)

        self.epoch_plan = []
        self.sample_data_per_epoch()

    def sample_data_per_epoch(self):
        if not self.use_dns_spks:
            n = min(len(self.all_vctk_utts), self.num_data_per_epoch)
            idxs = random.sample(range(len(self.all_vctk_utts)), n)
            self.epoch_plan = [("vctk", self.all_vctk_utts[i][0], self.all_vctk_utts[i][1]) for i in idxs]
        else:
            # Speaker-balanced sampling across VCTK & DNS3 pools
            plan = []
            for _ in range(self.num_data_per_epoch):
                if random.random() < self.vctk_sample_prob:
                    s = random.choice(self.vctk_spks)
                    rel = random.choice(self.vctk_utts[s])
                    plan.append(("vctk", s, rel))
                else:
                    s = random.choice(self.dns_spks)
                    rel = random.choice(self.dns_utts[s])
                    plan.append(("dns", s, rel))
            self.epoch_plan = plan

    def __len__(self):
        return len(self.epoch_plan)

    def _sample_enroll_emb(self, src_pool: str, target_spk: str, exclude_rel: str) -> torch.Tensor:
        utts_map = self.vctk_utts if src_pool == "vctk" else self.dns_utts
        emb_map = self.vctk_embeds if src_pool == "vctk" else self.dns_embeds
        pool = [r for r in utts_map[target_spk] if r != exclude_rel and r in emb_map]
        if not pool:
            pool = [exclude_rel]
        k = random.randint(self.enroll_utt_range[0], min(self.enroll_utt_range[1], len(pool)))
        chosen = random.sample(pool, k)
        emb = torch.stack([emb_map[r] for r in chosen], dim=0).mean(dim=0)
        emb = torch.nn.functional.normalize(emb, p=2, dim=0)
        if self.emb_noise_std > 0.0:
            emb = emb + torch.randn_like(emb) * self.emb_noise_std
            emb = torch.nn.functional.normalize(emb, p=2, dim=0)
        return emb.to(torch.float32)

    def _sample_interferer_wav(self, exclude_spk: str) -> np.ndarray:
        # Pick interferer from either VCTK or DNS3 (never same speaker as target)
        use_dns = self.use_dns_spks and (random.random() >= self.vctk_sample_prob)
        if use_dns:
            other_spk = exclude_spk
            while other_spk == exclude_spk:
                other_spk = random.choice(self.dns_spks)
            interf_rel = random.choice(self.dns_utts[other_spk])
            i_raw = _read_speech_window(self.dns_dir / interf_rel, sr=self.fs)
        else:
            other_spk = exclude_spk
            while other_spk == exclude_spk:
                other_spk = random.choice(self.vctk_spks)
            interf_rel = random.choice(self.vctk_utts[other_spk])
            i_raw = _read_speech_window(self.vctk_dir / interf_rel, sr=self.fs)
        return _fit_length(_trim_silence(i_raw, sr=self.fs), self.L, loop_if_short=False)

    def __getitem__(self, idx):
        src_pool, spk, target_rel = self.epoch_plan[idx]
        base_dir = self.vctk_dir if src_pool == "vctk" else self.dns_dir
        s_raw = _read_speech_window(base_dir / target_rel, sr=self.fs)
        clean = _fit_length(_trim_silence(s_raw, sr=self.fs), self.L, loop_if_short=False)
        p_clean = _active_power(clean)

        has_interf = random.random() < self.p_interferer
        noisy = clean.copy()

        # 1. Optional interfering speaker (strictly distinct speaker)
        if has_interf:
            interf = self._sample_interferer_wav(exclude_spk=spk)
            p_interf = _active_power(interf)
            sir_db = random.uniform(self.sir_range[0], self.sir_range[1])
            interf_scale = np.sqrt(p_clean / (p_interf * (10.0 ** (sir_db / 10.0))))
            noisy = noisy + interf * interf_scale

        # 2. Background DNS3 noise (with optional near-clean identity preservation samples)
        is_clean_id = (not has_interf) and (self.p_clean_identity > 0.0) and (random.random() < self.p_clean_identity)
        if (not is_clean_id) and ((not has_interf) or (random.random() < self.p_noise_with_interf)):
            noise_path = random.choice(self.train_noises)
            n_raw, _ = sf.read(noise_path, dtype="float32")
            if n_raw.ndim == 2:
                n_raw = n_raw.mean(axis=1)
            noise = _fit_length(n_raw, self.L, loop_if_short=True)
            p_noise = float(np.mean(noise ** 2) + 1e-12)
            snr_db = random.uniform(self.snr_range[0], self.snr_range[1])
            noise_scale = np.sqrt(p_clean / (p_noise * (10.0 ** (snr_db / 10.0))))
            noisy = noisy + noise * noise_scale

        # 3. Optional synchronized cross-microphone EQ augmentation
        if self.eq_aug_prob > 0.0 and random.random() < self.eq_aug_prob:
            noisy, clean = _apply_random_mic_eq(noisy, clean, sr=self.fs, max_db=self.eq_max_db)

        # Shared random overall level augmentation + peak protection
        peak = float(max(np.max(np.abs(noisy)), np.max(np.abs(clean)), 1e-6))
        target_peak = random.uniform(0.35, 0.90)
        gain = target_peak / peak
        noisy = (noisy * gain).astype(np.float32)
        clean = (clean * gain).astype(np.float32)

        # Smart Enrollment Dropout: ONLY drop embedding on no-interferer samples!
        if (not has_interf) and (random.random() < self.p_enroll_drop):
            spk_emb = torch.zeros(self.emb_dim, dtype=torch.float32)
        else:
            spk_emb = self._sample_enroll_emb(src_pool, spk, exclude_rel=target_rel)

        return torch.from_numpy(noisy), torch.from_numpy(clean), spk_emb, self.L


class FixedPSEEvalDataset(Dataset):
    """Deterministic fixed Val / Test dataset created by `build_fixed_eval_sets.py`."""

    def __init__(
        self,
        split_dir: str,
        use_enroll: bool = True,
        emb_dim: int = 192,
        max_samples: Optional[int] = None,
    ):
        self.split_dir = Path(split_dir)
        self.noisy_dir = self.split_dir / "noisy"
        self.clean_dir = self.split_dir / "clean"
        self.use_enroll = bool(use_enroll)
        self.emb_dim = int(emb_dim)

        with open(self.split_dir / "metadata.csv", "r", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        if max_samples is not None:
            self.rows = self.rows[: int(max_samples)]

        self.enroll_embeds = _safe_torch_load(str(self.split_dir / "enroll_embeds.pt"))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        utt_id = row["utt_id"]
        noisy, _ = sf.read(str(self.noisy_dir / f"{utt_id}.wav"), dtype="float32")
        clean, _ = sf.read(str(self.clean_dir / f"{utt_id}.wav"), dtype="float32")
        if noisy.ndim == 2:
            noisy = noisy.mean(axis=1)
        if clean.ndim == 2:
            clean = clean.mean(axis=1)

        if self.use_enroll:
            spk_emb = self.enroll_embeds[utt_id].to(torch.float32)
        else:
            spk_emb = torch.zeros(self.emb_dim, dtype=torch.float32)

        return (
            torch.from_numpy(noisy.astype(np.float32)),
            torch.from_numpy(clean.astype(np.float32)),
            spk_emb,
            int(len(clean)),
            utt_id,
            row["condition"],
        )


class VoiceBankPSETestDataset(Dataset):
    """
    Standard VoiceBank-DEMAND 16k test set (824 utterances, unseen speakers p232 & p257),
    deterministically paired with `n_enroll` OTHER clean utterances of the same speaker.
    """

    def __init__(
        self,
        noisy_dir: str,
        clean_dir: str,
        embeds_path: str,
        use_enroll: bool = True,
        n_enroll: int = 2,
        emb_dim: int = 192,
        seed: int = 2026,
    ):
        self.noisy_dir = Path(noisy_dir)
        self.clean_dir = Path(clean_dir)
        self.use_enroll = bool(use_enroll)
        self.emb_dim = int(emb_dim)
        self.embeds = _safe_torch_load(embeds_path)

        self.files = sorted([p.name for p in self.noisy_dir.glob("*.wav")])
        assert len(self.files) > 0, f"No wav files found in {self.noisy_dir}"

        # Group by speaker ID (`p232`, `p257`)
        spk_to_files = {}
        for fname in self.files:
            spk = fname.split("_")[0]
            spk_to_files.setdefault(spk, []).append(fname)

        # Deterministic enrollment pairing (strictly excluding the test file itself!)
        rng = random.Random(seed)
        self.paired_embeds = {}
        for fname in self.files:
            spk = fname.split("_")[0]
            pool = [f for f in spk_to_files[spk] if f != fname and f in self.embeds]
            chosen = rng.sample(pool, min(n_enroll, len(pool)))
            e = torch.stack([self.embeds[f] for f in chosen], dim=0).mean(dim=0)
            self.paired_embeds[fname] = torch.nn.functional.normalize(e, p=2, dim=0).to(torch.float32)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        noisy, _ = sf.read(str(self.noisy_dir / fname), dtype="float32")
        clean, _ = sf.read(str(self.clean_dir / fname), dtype="float32")
        if noisy.ndim == 2:
            noisy = noisy.mean(axis=1)
        if clean.ndim == 2:
            clean = clean.mean(axis=1)
        if self.use_enroll:
            spk_emb = self.paired_embeds[fname]
        else:
            spk_emb = torch.zeros(self.emb_dim, dtype=torch.float32)
        return (
            torch.from_numpy(noisy.astype(np.float32)),
            torch.from_numpy(clean.astype(np.float32)),
            spk_emb,
            int(len(clean)),
            Path(fname).stem,
            "voicebank_test",
        )


class SyntheticSmokeDataset(Dataset):
    """Tiny deterministic synthetic dataset for local CPU CI smoke testing."""

    def __init__(self, n_samples: int = 16, fs: int = 16000, length_in_seconds: float = 1.0, emb_dim: int = 192, is_eval: bool = False):
        self.n_samples = n_samples
        self.L = int(round(length_in_seconds * fs))
        self.emb_dim = emb_dim
        self.is_eval = is_eval

    def sample_data_per_epoch(self):
        pass

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(1000 + idx)
        t = torch.linspace(0, 1.0, self.L)
        f0 = 180.0 + 40.0 * (idx % 4)
        clean = 0.25 * torch.sin(2 * np.pi * f0 * t) + 0.12 * torch.sin(2 * np.pi * 2 * f0 * t)
        noise = 0.08 * torch.randn(self.L, generator=g)
        noisy = clean + noise
        emb = torch.nn.functional.normalize(torch.randn(self.emb_dim, generator=g), p=2, dim=0)
        if not self.is_eval:
            return noisy, clean, emb, self.L
        cond = "no_interferer" if idx % 2 == 0 else "with_interferer"
        return noisy, clean, emb, self.L, f"smoke_{idx:03d}", cond
