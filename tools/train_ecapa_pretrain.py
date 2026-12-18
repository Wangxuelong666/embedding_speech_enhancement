"""
Optional ECAPA-TDNN self-training / fine-tuning script with AAM-Softmax loss.

By default, ESEtrain reuses the VoxCeleb2-pretrained `ECAPA-TDNN` checkpoint
(`pretrain.model`, 192-d, EER 0.96%) which already generalizes strongly to unseen speakers.
Use this script if you want to:
  - Fine-tune `ECAPA_TDNN` on domain-specific speech (e.g., noisy / reverberant enrollment), or
  - Pretrain a lighter custom ECAPA-TDNN (e.g., `C=256` or `C=512`) from scratch.
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models.ecapa_tdnn import ECAPA_TDNN, _safe_torch_load


class AAMSoftmax(nn.Module):
    def __init__(self, emb_dim: int, n_classes: int, margin: float = 0.2, scale: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(n_classes, emb_dim))
        nn.init.xavier_normal_(self.weight)
        self.margin = margin
        self.scale = scale
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor):
        cosine = F.linear(F.normalize(emb), F.normalize(self.weight))
        sine = torch.sqrt((1.0 - torch.clamp(cosine * cosine, 0.0, 1.0)) + 1e-8)
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale
        loss = F.cross_entropy(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean().item()
        return loss, acc


class SpeakerUtteranceDataset(Dataset):
    def __init__(self, manifest_path: str, split: str = "train", duration_s: float = 2.0, sr: int = 16000):
        m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.vctk_dir = Path(m["vctk_16k_dir"])
        spks = sorted(m["speakers"][split])
        self.spk2id = {s: i for i, s in enumerate(spks)}
        self.items = [(self.spk2id[s], u["rel_path"]) for s in spks for u in m["vctk_utterances"][s]]
        self.L = int(round(duration_s * sr))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        label, rel = self.items[idx]
        wav, _ = sf.read(str(self.vctk_dir / rel), dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if len(wav) < self.L:
            wav = np.pad(wav, (0, self.L - len(wav)), mode="wrap")
        else:
            start = random.randint(0, len(wav) - self.L)
            wav = wav[start : start + self.L]
        return torch.from_numpy(wav.astype(np.float32)), label


def main():
    parser = argparse.ArgumentParser(description="Pretrain or fine-tune ECAPA-TDNN with AAM-Softmax")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--init_ckpt", type=str, default=None, help="Optional pretrained ECAPA checkpoint to fine-tune")
    parser.add_argument("--C", type=int, default=1024)
    parser.add_argument("--emb_dim", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("-D", "--device", type=str, default="0")
    args = parser.parse_args()

    if args.device.lower() != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")

    ds = SpeakerUtteranceDataset(args.manifest, split="train")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)

    encoder = ECAPA_TDNN(C=args.C, emb_dim=args.emb_dim).to(device)
    if args.init_ckpt:
        raw = _safe_torch_load(args.init_ckpt, map_location="cpu")
        if any(k.startswith("speaker_encoder.") for k in raw.keys()):
            raw = {k[len("speaker_encoder.") :]: v for k, v in raw.items() if k.startswith("speaker_encoder.")}
        encoder.load_state_dict(raw, strict=True)
        print(f"Initialized ECAPA_TDNN(C={args.C}) from {args.init_ckpt}")

    criterion = AAMSoftmax(args.emb_dim, n_classes=len(ds.spk2id)).to(device)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(criterion.parameters()), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        encoder.train()
        tot_loss, tot_acc = 0.0, 0.0
        for wav, label in tqdm(loader, ncols=100, desc=f"ECAPA Ep[{epoch}/{args.epochs}]"):
            wav, label = wav.to(device), label.to(device)
            emb = encoder(wav, aug=True, detach_fbank=True)
            loss, acc = criterion(emb, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item())
            tot_acc += acc
        scheduler.step()
        print(f"[Epoch {epoch:02d}] loss={tot_loss/len(loader):.4f}, train_acc={tot_acc/len(loader)*100:.2f}%")
        torch.save({"model": encoder.state_dict(), "C": args.C, "emb_dim": args.emb_dim}, str(out_dir / "ecapa_latest.pt"))


if __name__ == "__main__":
    main()
