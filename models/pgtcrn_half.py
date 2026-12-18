"""
Personalized GTCRN_Half (`pGTCRN_Half`):
Ultra-lightweight strictly causal speaker-conditioned monaural speech enhancement model.

Key architectural innovations over monaural `GTCRN_Half`:
  1. Decoupled One-Time Enrollment:
       - Uses a frozen VoxCeleb2-pretrained ECAPA-TDNN (`PretrainedSpeakerEncoder`) to extract
         a 192-d L2-normalized target speaker embedding ONCE at enrollment time.
       - Zero ECAPA compute overhead during real-time streaming frame enhancement!
  2. Factorized Channel-Frequency FiLM (`SpkFreqFiLM2d`):
       - Standard channel-only FiLM on a 16-ch lightweight model lacks spectral selectivity
         to track a speaker's pitch harmonics and formant ridges against interfering speech.
       - `SpkFreqFiLM2d` synthesizes a full `(B, C, 1, F)` speaker-specific spectral-channel
         modulation (`gamma`, `beta`) via low-rank bilinear factorization (rank `r=4`),
         computed once per utterance (negligible MACs, 100% strictly causal!).
  3. Exact Zero-Fallback Dual-Mode Compatibility (Enrollment Dropout):
       - Explicitly checks `has_enroll = (|spk_emb|_1 > 1e-6)` and gates all speaker
         modulations by `has_enroll`, with zero-initialized output projections.
       - When `spk_emb` is `None` or all-zero, `gamma == 0, beta == 0` identically,
         gracefully falling back to general monaural speech enhancement!
  4. Relaxed Complex Ratio Mask (`mask_scale * Tanh`):
       - Relaxes CRM amplitude bound from (-1, 1) to (-mask_scale, mask_scale) for better
         target harmonic reconstruction under low SIR/SNR.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gtcrn_half import DPGRNN, Encoder, HalfDecoder, LearnableFilterBank, Mask, SFE


class SpeakerAdapter(nn.Module):
    """Projects 192-d L2-normalized ECAPA-TDNN embedding to compact conditioning code z."""

    def __init__(self, spk_dim: int = 192, cond_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(spk_dim),
            nn.Linear(spk_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

    def forward(self, spk_emb: torch.Tensor) -> torch.Tensor:
        return self.net(spk_emb)


class SpkFreqFiLM2d(nn.Module):
    """
    Low-rank factorized Channel x Frequency FiLM modulation:
      h_out = h * (1 + gate * gamma_cf) + gate * beta_cf
    where gamma_cf, beta_cf have shape (B, C, 1, F) and are strictly zero when `has_enroll == 0`.
    """

    def __init__(self, cond_dim: int, channels: int, freq_bins: int, rank: int = 4):
        super().__init__()
        self.channels = channels
        self.freq_bins = freq_bins
        self.rank = rank

        # Factorized gamma & beta factors
        self.gamma_c = nn.Linear(cond_dim, channels * rank)
        self.gamma_f = nn.Linear(cond_dim, freq_bins * rank)
        self.beta_c = nn.Linear(cond_dim, channels * rank)
        self.beta_f = nn.Linear(cond_dim, freq_bins * rank)

        # Learnable modulation scale initialized near zero for smooth warm-start / fallback
        self.gamma_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.beta_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.05))
        nn.init.zeros_(self.gamma_f.bias)
        nn.init.zeros_(self.beta_f.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor, has_enroll: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, T, F)
        z: (B, cond_dim)
        has_enroll: (B, 1) binary float mask in {0.0, 1.0}
        """
        b = x.shape[0]
        gc = self.gamma_c(z).view(b, self.channels, self.rank)
        gf = self.gamma_f(z).view(b, self.freq_bins, self.rank)
        gamma = torch.einsum("bcr,bfr->bcf", gc, gf).unsqueeze(2) / (self.rank ** 0.5)
        gamma = torch.tanh(gamma) * self.gamma_scale

        bc = self.beta_c(z).view(b, self.channels, self.rank)
        bf = self.beta_f(z).view(b, self.freq_bins, self.rank)
        beta = torch.einsum("bcr,bfr->bcf", bc, bf).unsqueeze(2) / (self.rank ** 0.5)
        beta = torch.tanh(beta) * self.beta_scale

        mask = has_enroll.view(b, 1, 1, 1)
        return x * (1.0 + mask * gamma) + mask * beta


class SpkChannelFreqGate2d(nn.Module):
    """Lightweight additive channel + frequency FiLM for higher-resolution decoder fusion."""

    def __init__(self, cond_dim: int, channels: int, freq_bins: int):
        super().__init__()
        self.ch_proj = nn.Linear(cond_dim, channels * 2)
        self.fr_proj = nn.Linear(cond_dim, freq_bins * 2)
        nn.init.zeros_(self.ch_proj.weight)
        nn.init.zeros_(self.ch_proj.bias)
        nn.init.zeros_(self.fr_proj.weight)
        nn.init.zeros_(self.fr_proj.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor, has_enroll: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        gc, bc = self.ch_proj(z).chunk(2, dim=-1)  # (B, C)
        gf, bf = self.fr_proj(z).chunk(2, dim=-1)  # (B, F)
        gamma = torch.tanh(gc.view(b, -1, 1, 1) + gf.view(b, 1, 1, -1))
        beta = torch.tanh(bc.view(b, -1, 1, 1) + bf.view(b, 1, 1, -1))
        mask = has_enroll.view(b, 1, 1, 1)
        return x * (1.0 + mask * gamma) + mask * beta


class pGTCRN_Half(nn.Module):
    """
    Personalized GTCRN_Half (ECAPA-TDNN embedding conditioned, strictly causal).
    Supports both:
      - `spk_emb` (B, 192): precomputed or online ECAPA embedding (zero ECAPA cost in enhancer!)
      - `spk_emb=None` or zeros: seamless general monaural fallback mode
    """

    def __init__(
        self,
        n_fft: int = 512,
        hop_len: int = 256,
        win_len: int = 512,
        low_subband: int = 65,
        high_subband: int = 64,
        hidden_channels: int = 16,
        spk_dim: int = 192,
        cond_dim: int = 64,
        film_rank: int = 4,
        mask_scale: float = 1.5,
        init_with_erb: bool = True,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.spk_dim = spk_dim
        self.register_buffer("window", torch.hann_window(win_len), persistent=False)

        self.erb = LearnableFilterBank(low_subband, high_subband, nfft=n_fft, init_with_erb=init_with_erb)
        self.sfe = SFE(3, 1)
        self.encoder = Encoder(in_channels=3 * 3, hidden_channels=hidden_channels)

        f_trans = low_subband + high_subband  # 129
        f_mid = (f_trans + 1) // 2  # 65
        width = (f_mid + 1) // 2  # 33

        self.spk_adapter = SpeakerAdapter(spk_dim=spk_dim, cond_dim=cond_dim)
        self.film_enc = SpkFreqFiLM2d(cond_dim, hidden_channels, width, rank=film_rank)
        self.film_mid = SpkFreqFiLM2d(cond_dim, hidden_channels, width, rank=film_rank)
        self.film_dec = SpkChannelFreqGate2d(cond_dim, hidden_channels, f_mid)

        self.dpgrnn1 = DPGRNN(hidden_channels, width, hidden_channels)
        self.dpgrnn2 = DPGRNN(hidden_channels, width, hidden_channels)

        self.decoder = HalfDecoder(in_channels=hidden_channels, out_channels=2)
        self.mask_scale = nn.Parameter(torch.full((1, 2, 1, 1), float(mask_scale)))
        self.mask = Mask()

    def forward(self, x: torch.Tensor, spk_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, L) noisy monaural waveform
        spk_emb: optional (B, 192) L2-normalized target speaker embedding (None or all-zeros -> general SE mode)
        returns: (B, L) enhanced target waveform
        """
        b, n_samples = x.shape
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            onesided=True,
            return_complex=True,
        )
        spec_ri = torch.view_as_real(spec)  # (B, F, T, 2)
        spec_real = spec_ri[..., 0].permute(0, 2, 1)
        spec_imag = spec_ri[..., 1].permute(0, 2, 1)
        spec_mag = torch.sqrt(spec_real ** 2 + spec_imag ** 2 + 1e-12)
        feat = torch.stack([spec_mag, spec_real, spec_imag], dim=1)  # (B, 3, T, 257)
        spec_2tf = spec_ri.permute(0, 3, 2, 1)  # (B, 2, T, 257)

        feat = self.sfe(self.erb.bm(feat))  # (B, 9, T, 129)
        feat, en_outs = self.encoder(feat)  # feat: (B, C, T, 33)

        if spk_emb is not None:
            has_enroll = (spk_emb.abs().sum(dim=-1, keepdim=True) > 1e-6).to(x.dtype)
            # Ensure L2 normalization when active
            emb_norm = F.normalize(spk_emb, p=2, dim=-1) * has_enroll
            z = self.spk_adapter(emb_norm)
            feat = self.film_enc(feat, z, has_enroll)
            feat = self.dpgrnn1(feat)
            feat = self.film_mid(feat, z, has_enroll)
            feat = self.dpgrnn2(feat)
            # Condition the shallowest skip connection too so target harmonics pass cleanly into HalfDecoder
            en_outs = [self.film_dec(en_outs[0], z, has_enroll)] + en_outs[1:]
        else:
            feat = self.dpgrnn1(feat)
            feat = self.dpgrnn2(feat)

        m_feat = self.decoder(feat, en_outs)  # (B, 2, T, 129), Tanh in (-1, 1)
        m = self.erb.bs(m_feat) * self.mask_scale  # (B, 2, T, 257)

        spec_enh = self.mask(m, spec_2tf).permute(0, 3, 2, 1).contiguous()
        spec_c = torch.complex(spec_enh[..., 0], spec_enh[..., 1])
        return torch.istft(
            spec_c,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            onesided=True,
            length=n_samples,
        )
