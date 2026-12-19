"""
Loss functions for Personalized Monaural Speech Enhancement (`ESEtrain`).

`PersonalizedHybridLoss`:
  - Compressed Complex RI loss (c=0.3) + Compressed Magnitude loss (c=0.3)
  - Scale-Invariant SNR (SI-SNR) loss (matching SEtrain HybridLoss)
  - Optional ECAPA-TDNN Speaker Cosine Consistency Loss (`lamda_spk > 0`),
    penalizing `1 - cos(ECAPA(y_pred), ECAPA(y_true))` to preserve speaker timbre
    and suppress residual interfering speech leakage.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ecapa_tdnn import PretrainedSpeakerEncoder


class PersonalizedHybridLoss(nn.Module):
    def __init__(
        self,
        n_fft: int = 512,
        hop_len: int = 256,
        win_len: int = 512,
        compress_factor: float = 0.3,
        eps: float = 1e-12,
        lamda_ri: float = 30.0,
        lamda_mag: float = 70.0,
        lamda_sisnr: float = 1.0,
        lamda_snr: float = 0.0,
        lamda_spk: float = 0.0,
        ecapa_ckpt: Optional[str] = None,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = float(lamda_ri)
        self.lamda_mag = float(lamda_mag)
        self.lamda_sisnr = float(lamda_sisnr)
        self.lamda_snr = float(lamda_snr)
        self.lamda_spk = float(lamda_spk)
        self.register_buffer("window", torch.hann_window(win_len), persistent=False)

        self.spk_encoder = None
        if self.lamda_spk > 0.0:
            self.spk_encoder = PretrainedSpeakerEncoder(ckpt_path=ecapa_ckpt, C=1024, emb_dim=192, freeze=True)

    def _sisnr_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # Zero-mean for standard SI-SNR stability
        y_pred_zm = y_pred - y_pred.mean(dim=-1, keepdim=True)
        y_true_zm = y_true - y_true.mean(dim=-1, keepdim=True)
        dot = torch.sum(y_true_zm * y_pred_zm, dim=-1, keepdim=True)
        s_energy = torch.sum(y_true_zm ** 2, dim=-1, keepdim=True) + 1e-8
        proj = (dot / s_energy) * y_true_zm
        noise = y_pred_zm - proj
        # Match SEtrain scaling (-2 * log10 = -0.2 * SI-SNR_dB)
        ratio = torch.norm(proj, dim=-1) / (torch.norm(noise, dim=-1) + 1e-8)
        return (-2.0 * torch.log10(ratio + 1e-8)).mean()

    def _snr_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # Scale-preserving SNR loss preventing global gain drift (closes SDR vs SI-SNR gap)
        sig_norm = torch.norm(y_true, dim=-1)
        err_norm = torch.norm(y_pred - y_true, dim=-1) + 1e-8
        return (-2.0 * torch.log10((sig_norm / err_norm) + 1e-8)).mean()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, return_dict: bool = False):
        assert y_pred.shape == y_true.shape, f"Shape mismatch: {y_pred.shape} vs {y_true.shape}"

        pred_stft = torch.stft(
            y_pred, self.n_fft, self.hop_len, self.win_len, self.window, onesided=True, return_complex=True
        )
        true_stft = torch.stft(
            y_true, self.n_fft, self.hop_len, self.win_len, self.window, onesided=True, return_complex=True
        )

        pred_mag = torch.sqrt(pred_stft.real ** 2 + pred_stft.imag ** 2 + self.eps)
        true_mag = torch.sqrt(true_stft.real ** 2 + true_stft.imag ** 2 + self.eps)

        scale_p = pred_mag ** (1.0 - self.c)
        scale_t = true_mag ** (1.0 - self.c)
        real_loss = torch.mean((pred_stft.real / scale_p - true_stft.real / scale_t) ** 2)
        imag_loss = torch.mean((pred_stft.imag / scale_p - true_stft.imag / scale_t) ** 2)
        ri_loss = real_loss + imag_loss
        mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        sisnr_loss = self._sisnr_loss(y_pred, y_true)
        total = self.lamda_ri * ri_loss + self.lamda_mag * mag_loss + self.lamda_sisnr * sisnr_loss

        snr_loss_val = 0.0
        if self.lamda_snr > 0.0:
            snr_loss = self._snr_loss(y_pred, y_true)
            total = total + self.lamda_snr * snr_loss
            snr_loss_val = float(snr_loss.detach())

        spk_loss_val = 0.0
        if self.spk_encoder is not None and self.lamda_spk > 0.0:
            emb_pred = self.spk_encoder(y_pred, l2_norm=True, differentiable=True)
            with torch.no_grad():
                emb_true = self.spk_encoder(y_true, l2_norm=True, differentiable=False)
            spk_loss = (1.0 - F.cosine_similarity(emb_pred, emb_true, dim=-1)).mean()
            total = total + self.lamda_spk * spk_loss
            spk_loss_val = float(spk_loss.detach())

        if return_dict:
            return total, {
                "ri": float(ri_loss.detach()),
                "mag": float(mag_loss.detach()),
                "sisnr": float(sisnr_loss.detach()),
                "snr": snr_loss_val,
                "spk": spk_loss_val,
                "total": float(total.detach()),
            }
        return total
