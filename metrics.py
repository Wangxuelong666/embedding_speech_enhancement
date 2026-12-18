"""
Monaural Personalized Speech Enhancement objective metrics:
  - Wideband PESQ (16 kHz)
  - STOI
  - SI-SNR (dB)
  - SDR (dB)
  - ECAPA-TDNN Speaker Cosine Similarity (`spk_sim`, computed on GPU in batch if encoder provided)
"""

from typing import Optional

import numpy as np

try:
    from pesq import pesq as _pesq_fn
except Exception:
    _pesq_fn = None

try:
    from pystoi import stoi as _stoi_fn
except Exception:
    _stoi_fn = None


def compute_sisnr(clean: np.ndarray, est: np.ndarray, eps: float = 1e-8) -> float:
    clean_zm = clean - np.mean(clean)
    est_zm = est - np.mean(est)
    s_energy = float(np.sum(clean_zm ** 2)) + eps
    alpha = float(np.sum(est_zm * clean_zm)) / s_energy
    proj = alpha * clean_zm
    noise = est_zm - proj
    return float(10.0 * np.log10((np.sum(proj ** 2) + eps) / (np.sum(noise ** 2) + eps)))


def compute_sdr(clean: np.ndarray, est: np.ndarray, eps: float = 1e-8) -> float:
    num = float(np.sum(clean ** 2)) + eps
    den = float(np.sum((clean - est) ** 2)) + eps
    return float(10.0 * np.log10(num / den))


def compute_sample_metrics(clean: np.ndarray, est: np.ndarray, sr: int = 16000) -> dict:
    L = min(len(clean), len(est))
    clean = np.asarray(clean[:L], dtype=np.float64)
    est = np.asarray(est[:L], dtype=np.float64)

    sisnr = compute_sisnr(clean, est)
    sdr = compute_sdr(clean, est)

    pesq_val: Optional[float] = None
    if _pesq_fn is not None:
        try:
            pesq_val = float(_pesq_fn(sr, clean, est, "wb"))
        except Exception:
            pesq_val = None

    stoi_val: Optional[float] = None
    if _stoi_fn is not None:
        try:
            stoi_val = float(_stoi_fn(clean, est, sr, extended=False))
        except Exception:
            stoi_val = None

    return {
        "pesq": pesq_val,
        "stoi": stoi_val,
        "sisnr": sisnr,
        "sdr": sdr,
    }
