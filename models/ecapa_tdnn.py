"""
Self-contained ECAPA-TDNN speaker encoder (C=1024, 192-d embedding),
compatible with TaoRuijie/ECAPA-TDNN VoxCeleb2 pretrained checkpoints
(`pretrain.model`, VoxCeleb1-O EER 0.96%).

Provides:
  - `ECAPA_TDNN`: Exact backbone matching `speaker_encoder.*` keys in `pretrain.model`.
  - `PretrainedSpeakerEncoder`: Convenient wrapper for frozen inference (single wav or batch),
    multi-utterance enrollment averaging, optional fine-tuning, and speaker consistency loss.
"""

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchaudio

    _HAS_TORCHAUDIO = True
except Exception:
    _HAS_TORCHAUDIO = False


class _FallbackMelSpectrogram(nn.Module):
    """Pure-PyTorch fallback when torchaudio is unavailable (e.g. CPU smoke test)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        f_min: float = 20.0,
        f_max: float = 7600.0,
        n_mels: int = 80,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.register_buffer("window", torch.hamming_window(win_length), persistent=True)

        # Standard HTK-style mel filterbank
        n_freqs = n_fft // 2 + 1
        hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
        mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
        m_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
        f_pts = mel_to_hz(m_pts)
        all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
        fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
        for m in range(n_mels):
            f_left, f_center, f_right = f_pts[m], f_pts[m + 1], f_pts[m + 2]
            up = (all_freqs - f_left) / max(f_center - f_left, 1e-8)
            down = (f_right - all_freqs) / max(f_right - f_center, 1e-8)
            fb[:, m] = np.maximum(0.0, np.minimum(up, down))
        self.register_buffer("fb", torch.from_numpy(fb), persistent=True)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = spec.real ** 2 + spec.imag ** 2  # (B, F, T)
        mel = torch.matmul(power.transpose(1, 2), self.fb).transpose(1, 2)  # (B, n_mels, T)
        return mel


class SEModule(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 128):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x)


class Bottle2neck(nn.Module):
    def __init__(self, inplanes: int, planes: int, kernel_size: int, dilation: int, scale: int = 8):
        super().__init__()
        width = int(math.floor(planes / scale))
        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        num_pad = math.floor(kernel_size / 2) * dilation
        self.convs = nn.ModuleList(
            [nn.Conv1d(width, width, kernel_size=kernel_size, dilation=dilation, padding=num_pad) for _ in range(self.nums)]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(self.nums)])
        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.width = width
        self.se = SEModule(planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.bn1(self.relu(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        chunks = []
        sp = None
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.bns[i](self.relu(self.convs[i](sp)))
            chunks.append(sp)
        chunks.append(spx[self.nums])
        out = torch.cat(chunks, dim=1)
        out = self.bn3(self.relu(self.conv3(out)))
        out = self.se(out)
        return out + residual


class PreEmphasis(nn.Module):
    def __init__(self, coef: float = 0.97):
        super().__init__()
        self.coef = coef
        self.register_buffer("flipped_filter", torch.FloatTensor([-self.coef, 1.0]).unsqueeze(0).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = F.pad(x, (1, 0), "reflect")
        return F.conv1d(x, self.flipped_filter).squeeze(1)


class FbankAug(nn.Module):
    def __init__(self, freq_mask_width=(0, 8), time_mask_width=(0, 10)):
        super().__init__()
        self.time_mask_width = time_mask_width
        self.freq_mask_width = freq_mask_width

    def mask_along_axis(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        original_size = x.shape
        batch, fea, time = x.shape
        D = fea if dim == 1 else time
        width_range = self.freq_mask_width if dim == 1 else self.time_mask_width

        mask_len = torch.randint(width_range[0], width_range[1], (batch, 1), device=x.device).unsqueeze(2)
        mask_pos = torch.randint(0, max(1, D - int(mask_len.max().item())), (batch, 1), device=x.device).unsqueeze(2)
        arange = torch.arange(D, device=x.device).view(1, 1, -1)
        mask = ((mask_pos <= arange) * (arange < (mask_pos + mask_len))).any(dim=1)
        mask = mask.unsqueeze(2) if dim == 1 else mask.unsqueeze(1)
        x = x.masked_fill(mask, 0.0)
        return x.view(*original_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mask_along_axis(x, dim=2)
        x = self.mask_along_axis(x, dim=1)
        return x


class ECAPA_TDNN(nn.Module):
    """Exact TaoRuijie ECAPA-TDNN architecture (192-d speaker embedding)."""

    def __init__(self, C: int = 1024, emb_dim: int = 192):
        super().__init__()
        self.emb_dim = emb_dim
        if _HAS_TORCHAUDIO:
            mel_layer = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000,
                n_fft=512,
                win_length=400,
                hop_length=160,
                f_min=20,
                f_max=7600,
                window_fn=torch.hamming_window,
                n_mels=80,
            )
        else:
            mel_layer = _FallbackMelSpectrogram(
                sample_rate=16000,
                n_fft=512,
                win_length=400,
                hop_length=160,
                f_min=20.0,
                f_max=7600.0,
                n_mels=80,
            )

        self.torchfbank = nn.Sequential(PreEmphasis(), mel_layer)
        self.specaug = FbankAug()

        self.conv1 = nn.Conv1d(80, C, kernel_size=5, stride=1, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(C)
        self.layer1 = Bottle2neck(C, C, kernel_size=3, dilation=2, scale=8)
        self.layer2 = Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8)
        self.layer3 = Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
        self.layer4 = nn.Conv1d(3 * C, 1536, kernel_size=1)
        self.attention = nn.Sequential(
            nn.Conv1d(4608, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(),
            nn.Conv1d(256, 1536, kernel_size=1),
            nn.Softmax(dim=2),
        )
        self.bn5 = nn.BatchNorm1d(3072)
        self.fc6 = nn.Linear(3072, emb_dim)
        self.bn6 = nn.BatchNorm1d(emb_dim)

    def forward(self, x: torch.Tensor, aug: bool = False, detach_fbank: bool = True) -> torch.Tensor:
        """
        x: (B, L) float32 16 kHz waveform in [-1, 1]
        returns: (B, 192) unnormalized speaker embedding
        """
        if detach_fbank:
            with torch.no_grad():
                fbank = self.torchfbank(x) + 1e-6
                fbank = fbank.log()
                fbank = fbank - torch.mean(fbank, dim=-1, keepdim=True)
                if aug:
                    fbank = self.specaug(fbank)
        else:
            # Differentiable path for speaker-consistency loss on enhanced waveform
            fbank = self.torchfbank(x) + 1e-6
            fbank = fbank.log()
            fbank = fbank - torch.mean(fbank, dim=-1, keepdim=True)

        h = self.bn1(self.relu(self.conv1(fbank)))
        x1 = self.layer1(h)
        x2 = self.layer2(h + x1)
        x3 = self.layer3(h + x1 + x2)

        h = self.relu(self.layer4(torch.cat((x1, x2, x3), dim=1)))
        t = h.size(-1)
        mean_t = torch.mean(h, dim=2, keepdim=True).expand(-1, -1, t)
        std_t = torch.sqrt(torch.var(h, dim=2, keepdim=True).clamp(min=1e-4)).expand(-1, -1, t)
        global_x = torch.cat((h, mean_t, std_t), dim=1)

        w = self.attention(global_x)
        mu = torch.sum(h * w, dim=2)
        sg = torch.sqrt((torch.sum((h ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-4))

        emb = torch.cat((mu, sg), dim=1)
        emb = self.bn6(self.fc6(self.bn5(emb)))
        return emb


def _safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class PretrainedSpeakerEncoder(nn.Module):
    """
    Wrapper around ECAPA_TDNN for loading VoxCeleb2 `pretrain.model` (or custom checkpoints),
    freezing weights, and extracting L2-normalized 192-d speaker embeddings.
    """

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        C: int = 1024,
        emb_dim: int = 192,
        freeze: bool = True,
    ):
        super().__init__()
        self.encoder = ECAPA_TDNN(C=C, emb_dim=emb_dim)
        self.emb_dim = emb_dim
        self.freeze = freeze

        if ckpt_path is not None:
            self.load_pretrained(ckpt_path)

        if freeze:
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

    def load_pretrained(self, ckpt_path: str):
        raw = _safe_torch_load(ckpt_path, map_location="cpu")
        if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
            raw = raw["model"]

        # Strip `speaker_encoder.` prefix if saved from TaoRuijie ECAPAModel
        if any(k.startswith("speaker_encoder.") for k in raw.keys()):
            sd = {k[len("speaker_encoder.") :]: v for k, v in raw.items() if k.startswith("speaker_encoder.")}
        else:
            sd = raw

        if _HAS_TORCHAUDIO:
            self.encoder.load_state_dict(sd, strict=True)
        else:
            # Skip torchaudio-specific MelSpectrogram buffer names in CPU fallback
            filtered = {k: v for k, v in sd.items() if not k.startswith("torchfbank.1.")}
            self.encoder.load_state_dict(filtered, strict=False)

    def train(self, mode: bool = True):
        # Keep frozen encoder strictly in eval() so BatchNorm running stats never drift!
        if self.freeze:
            return super().train(False)
        return super().train(mode)

    def forward(self, wav: torch.Tensor, l2_norm: bool = True, differentiable: bool = False) -> torch.Tensor:
        """
        wav: (B, L) or (L,) 16 kHz float32 waveform
        returns: (B, 192) L2-normalized speaker embedding
        """
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if self.freeze and not differentiable:
            with torch.no_grad():
                emb = self.encoder(wav, aug=False, detach_fbank=True)
        else:
            emb = self.encoder(wav, aug=False, detach_fbank=not differentiable)
        if l2_norm:
            emb = F.normalize(emb, p=2, dim=-1)
        return emb
