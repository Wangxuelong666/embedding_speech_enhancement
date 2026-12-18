"""
Crash-resumable trainer for Personalized Monaural Speech Enhancement (`ESEtrain`).

Features:
  - Supports pure monaural `GTCRN_Half` and speaker-conditioned `pGTCRN_Half`.
  - Sets `CUDA_VISIBLE_DEVICES` BEFORE any CUDA call (safe for multi-GPU parallel runs).
  - Atomic per-epoch `checkpoints/latest.tar` + `auto_resume: true` + `.stage3_done`.
  - Stratified validation logging (`overall`, `no_interferer`, `with_interferer`) every `val_metric_interval` epochs.
  - Exports paired listening samples (`noisy`, `clean`, `enh_with_enroll`, `enh_no_enroll`).
"""

import argparse
import csv
import os
import random
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from joblib import Parallel, delayed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import DynamicPSETrainDataset, FixedPSEEvalDataset, SyntheticSmokeDataset
from loss_factory import PersonalizedHybridLoss
from metrics import compute_sample_metrics
from models import build_model
from scheduler import LinearWarmupCosineAnnealingLR

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


def _safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _atomic_torch_save(obj, path: str):
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_seed(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eval_one(clean_1d: np.ndarray, enh_1d: np.ndarray, real_len: int, sr: int, cond: str):
    m = compute_sample_metrics(clean_1d[:real_len], enh_1d[:real_len], sr=sr)
    m["condition"] = cond
    return m


def _build_datasets(cfg):
    ds_type = cfg.train_dataset.get("type", "dynamic_pse")
    if ds_type == "synthetic_smoke":
        train_ds = SyntheticSmokeDataset(
            n_samples=cfg.train_dataset.get("n_samples", 16),
            fs=cfg.samplerate,
            length_in_seconds=cfg.train_dataset.get("length_in_seconds", 1.0),
            is_eval=False,
        )
        val_ds = SyntheticSmokeDataset(
            n_samples=cfg.validation_dataset.get("n_samples", 8),
            fs=cfg.samplerate,
            length_in_seconds=cfg.validation_dataset.get("length_in_seconds", 1.0),
            is_eval=True,
        )
        return train_ds, val_ds

    train_kwargs = {k: v for k, v in OmegaConf.to_container(cfg.train_dataset, resolve=True).items() if k != "type"}
    val_kwargs = {k: v for k, v in OmegaConf.to_container(cfg.validation_dataset, resolve=True).items() if k != "type"}
    train_ds = DynamicPSETrainDataset(**train_kwargs)
    val_ds = FixedPSEEvalDataset(**val_kwargs)
    return train_ds, val_ds


class Trainer:
    def __init__(self, cfg, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.sr = int(cfg.samplerate)
        self.epochs = int(cfg.trainer.epochs)
        self.val_metric_interval = int(cfg.trainer.get("val_metric_interval", 5))
        self.val_n_jobs = int(cfg.trainer.get("val_n_jobs", 8))
        self.save_checkpoint_interval = int(cfg.trainer.get("save_checkpoint_interval", 10))
        self.save_sample_interval = int(cfg.trainer.get("save_sample_interval", 25))
        self.clip_grad_norm_value = float(cfg.trainer.get("clip_grad_norm_value", 3.0))
        self.auto_resume = bool(cfg.trainer.get("auto_resume", True))

        self.exp_path = Path(cfg.trainer.exp_path)
        self.ckpt_dir = self.exp_path / "checkpoints"
        self.log_dir = self.exp_path / "logs"
        self.sample_dir = self.exp_path / "samples"
        for d in (self.exp_path, self.ckpt_dir, self.log_dir, self.sample_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.metrics_csv = self.log_dir / "metrics.csv"
        self.done_marker = self.exp_path / ".stage3_done"

        # Save config copy
        OmegaConf.save(cfg, str(self.exp_path / "config.yaml"))

        # Model
        net_cfg = OmegaConf.to_container(cfg.network_config, resolve=True)
        self.model = build_model(**net_cfg).to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[Model] {net_cfg.get('name', 'pGTCRN_Half')} | params={n_params/1e3:.2f}K | device={self.device}")

        # Loss
        loss_cfg = OmegaConf.to_container(cfg.loss, resolve=True)
        self.loss_func = PersonalizedHybridLoss(**loss_cfg).to(self.device)

        # Optimizer & Scheduler
        wd = float(cfg.optimizer.get("weight_decay", 0.0))
        if wd > 0.0:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=float(cfg.optimizer.lr), weight_decay=wd)
        else:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(cfg.optimizer.lr))
        self.scheduler = LinearWarmupCosineAnnealingLR(self.optimizer, **cfg.scheduler.kwargs)
        self.sched_interval = cfg.scheduler.get("update_interval", "step")

        # Data
        train_ds, val_ds = _build_datasets(cfg)
        self.train_loader = DataLoader(
            train_ds,
            batch_size=int(cfg.train_dataloader.batch_size),
            shuffle=True,
            num_workers=int(cfg.train_dataloader.num_workers),
            drop_last=bool(cfg.train_dataloader.get("drop_last", True)),
            pin_memory=bool(cfg.train_dataloader.get("pin_memory", True)) and self.device.type == "cuda",
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=int(cfg.validation_dataloader.batch_size),
            shuffle=False,
            num_workers=int(cfg.validation_dataloader.num_workers),
            pin_memory=bool(cfg.validation_dataloader.get("pin_memory", True)) and self.device.type == "cuda",
        )

        self.writer = SummaryWriter(log_dir=str(self.log_dir)) if SummaryWriter is not None else None
        self.start_epoch = 1
        self.best_score = -1e9

        if self.auto_resume:
            self._try_resume()

    def _try_resume(self):
        latest = self.ckpt_dir / "latest.tar"
        if not latest.exists():
            return
        ck = _safe_torch_load(str(latest), map_location=self.device)
        self.model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        self.start_epoch = int(ck["epoch"]) + 1
        self.best_score = float(ck.get("best_score", -1e9))
        try:
            if "python_rng" in ck:
                random.setstate(ck["python_rng"])
            if "numpy_rng" in ck:
                np.random.set_state(ck["numpy_rng"])
            if "torch_rng" in ck:
                torch.set_rng_state(ck["torch_rng"].cpu())
            if self.device.type == "cuda" and ck.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device=self.device)
        except Exception as exc:
            print(f"[resume] RNG restore skipped: {exc}")
        print(
            f"[resume] Loaded {latest} (completed epoch {ck['epoch']}, best_score={self.best_score:.4f}); "
            f"resuming from epoch {self.start_epoch}/{self.epochs}."
        )

    def _save_checkpoint(self, epoch: int, score: float, val_metrics: dict):
        is_best = score > self.best_score
        if is_best:
            self.best_score = score

        state = {
            "epoch": epoch,
            "best_score": self.best_score,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "val_metrics": val_metrics,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }
        _atomic_torch_save(state, str(self.ckpt_dir / "latest.tar"))
        if epoch % self.save_checkpoint_interval == 0:
            _atomic_torch_save(state, str(self.ckpt_dir / f"model_{epoch:03d}.tar"))
        if is_best:
            _atomic_torch_save(state, str(self.ckpt_dir / "best_model.tar"))

    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        if hasattr(self.train_loader.dataset, "sample_data_per_epoch"):
            self.train_loader.dataset.sample_data_per_epoch()

        running = {}
        bar = tqdm(self.train_loader, ncols=115)
        step = 0
        for step, (noisy, clean, spk_emb, _) in enumerate(bar, 1):
            noisy = noisy.to(self.device, non_blocking=True)
            clean = clean.to(self.device, non_blocking=True)
            spk_emb = spk_emb.to(self.device, non_blocking=True)

            enh = self.model(noisy, spk_emb)
            loss, details = self.loss_func(enh, clean, return_dict=True)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm_value)
            self.optimizer.step()

            if self.sched_interval == "step":
                self.scheduler.step()

            for k, v in details.items():
                running[k] = running.get(k, 0.0) + v

            bar.set_description(f"train[{epoch}/{self.epochs}]")
            bar.set_postfix(
                loss=f"{running['total']/step:.3f}",
                ri=f"{running['ri']/step:.3f}",
                sisnr=f"{running['sisnr']/step:.2f}",
            )

        avg = {k: v / max(step, 1) for k, v in running.items()}
        if self.writer is not None:
            self.writer.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], epoch)
            for k, v in avg.items():
                self.writer.add_scalar(f"train/{k}", v, epoch)
        return avg

    @torch.inference_mode()
    def _validate_epoch(self, epoch: int, compute_metrics: bool) -> dict:
        self.model.eval()
        total_loss = 0.0
        all_m = []
        bar = tqdm(self.val_loader, ncols=120)
        step = 0

        for step, (noisy, clean, spk_emb, real_len, utt_ids, conds) in enumerate(bar, 1):
            noisy = noisy.to(self.device, non_blocking=True)
            clean = clean.to(self.device, non_blocking=True)
            spk_emb = spk_emb.to(self.device, non_blocking=True)

            enh = self.model(noisy, spk_emb)
            loss = self.loss_func(enh, clean)
            total_loss += float(loss.item())

            if compute_metrics:
                clean_np = clean.cpu().numpy()
                enh_np = enh.cpu().numpy()
                len_np = real_len.cpu().numpy()

                if self.val_n_jobs > 1 or self.val_n_jobs == -1:
                    batch_m = Parallel(n_jobs=self.val_n_jobs)(
                        delayed(_eval_one)(c, e, int(L), self.sr, cond)
                        for c, e, L, cond in zip(clean_np, enh_np, len_np, conds)
                    )
                else:
                    batch_m = [
                        _eval_one(c, e, int(L), self.sr, cond)
                        for c, e, L, cond in zip(clean_np, enh_np, len_np, conds)
                    ]
                all_m.extend(batch_m)

                # Save a couple of listening samples (both with & without enrollment)
                if (epoch == 1 or epoch % self.save_sample_interval == 0) and step == 1:
                    enh_no_enr = self.model(noisy[:2], torch.zeros_like(spk_emb[:2])).cpu().numpy()
                    noisy_np = noisy[:2].cpu().numpy()
                    for bi in range(min(2, len(noisy_np))):
                        tag = f"sample{bi}_{conds[bi]}"
                        n_path = self.sample_dir / f"{tag}_noisy.wav"
                        c_path = self.sample_dir / f"{tag}_clean.wav"
                        if not n_path.exists():
                            sf.write(str(n_path), noisy_np[bi], self.sr)
                            sf.write(str(c_path), clean_np[bi], self.sr)
                        sf.write(str(self.sample_dir / f"{tag}_ep{epoch:03d}_enroll.wav"), enh_np[bi], self.sr)
                        sf.write(str(self.sample_dir / f"{tag}_ep{epoch:03d}_noenroll.wav"), enh_no_enr[bi], self.sr)

                bar.set_description(f"val  [{epoch}/{self.epochs}]")
                bar.set_postfix(loss=f"{total_loss/step:.3f}")
            else:
                bar.set_description(f"val* [{epoch}/{self.epochs}]")
                bar.set_postfix(loss=f"{total_loss/step:.3f}")

        def _agg(subset):
            if not subset:
                return {"pesq": None, "stoi": None, "sisnr": None, "sdr": None}
            pesqs = [m["pesq"] for m in subset if m["pesq"] is not None]
            stois = [m["stoi"] for m in subset if m["stoi"] is not None]
            return {
                "pesq": float(np.mean(pesqs)) if pesqs else None,
                "stoi": float(np.mean(stois)) if stois else None,
                "sisnr": float(np.mean([m["sisnr"] for m in subset])),
                "sdr": float(np.mean([m["sdr"] for m in subset])),
            }

        ov = _agg(all_m)
        no_i = _agg([m for m in all_m if m["condition"] == "no_interferer"])
        wi_i = _agg([m for m in all_m if m["condition"] == "with_interferer"])

        out = {
            "val_loss": total_loss / max(step, 1),
            "pesq": ov["pesq"],
            "stoi": ov["stoi"],
            "sisnr": ov["sisnr"],
            "no_interf_pesq": no_i["pesq"],
            "no_interf_sisnr": no_i["sisnr"],
            "with_interf_pesq": wi_i["pesq"],
            "with_interf_sisnr": wi_i["sisnr"],
        }
        if self.writer is not None:
            for k, v in out.items():
                if v is not None:
                    self.writer.add_scalar(f"val/{k}", v, epoch)
        return out

    def _append_csv(self, epoch: int, train_avg: dict, val_metrics: dict):
        row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"]}
        for k, v in train_avg.items():
            row[f"train_{k}"] = round(v, 6)
        for k, v in val_metrics.items():
            row[f"val_{k}"] = "" if v is None else round(v, 6)
        write_header = not self.metrics_csv.exists()
        with open(self.metrics_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def train(self):
        if self.auto_resume and self.done_marker.exists() and self.start_epoch > self.epochs:
            print(f"[auto_resume] Training already completed ({self.done_marker}), skipping.")
            return

        for epoch in range(self.start_epoch, self.epochs + 1):
            train_avg = self._train_epoch(epoch)
            do_metrics = (epoch == 1) or (epoch % self.val_metric_interval == 0) or (epoch == self.epochs)
            val_metrics = self._validate_epoch(epoch, compute_metrics=do_metrics)

            if self.sched_interval == "epoch":
                self.scheduler.step()

            if do_metrics:
                if val_metrics["pesq"] is not None:
                    score = val_metrics["pesq"]
                elif val_metrics["sisnr"] is not None:
                    score = val_metrics["sisnr"]
                else:
                    score = -val_metrics["val_loss"]
            else:
                score = -1e9

            self._append_csv(epoch, train_avg, val_metrics)
            if do_metrics and val_metrics["pesq"] is not None:
                print(
                    f"[Epoch {epoch:03d}] train_loss={train_avg['total']:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
                    f"ALL(PESQ={val_metrics['pesq']:.3f}, STOI={val_metrics['stoi']:.3f}, SISNR={val_metrics['sisnr']:.2f}dB) | "
                    f"NoInt({val_metrics['no_interf_pesq'] or 0:.3f}/{val_metrics['no_interf_sisnr'] or 0:.2f}dB) | "
                    f"WithInt({val_metrics['with_interf_pesq'] or 0:.3f}/{val_metrics['with_interf_sisnr'] or 0:.2f}dB)"
                )
            elif do_metrics:
                print(
                    f"[Epoch {epoch:03d}] train_loss={train_avg['total']:.4f} | val_loss={val_metrics['val_loss']:.4f}, "
                    f"SISNR={val_metrics['sisnr']:.2f}dB"
                )
            else:
                print(
                    f"[Epoch {epoch:03d}] train_loss={train_avg['total']:.4f} | "
                    f"val_loss={val_metrics['val_loss']:.4f} (metrics skipped; interval={self.val_metric_interval})"
                )

            self._save_checkpoint(epoch, score, val_metrics)

        if self.writer is not None:
            self.writer.close()
        self.done_marker.write_text(f"completed_epochs={self.epochs}\n", encoding="utf-8")
        print(f"------------ Training done! Artifacts saved in: {self.exp_path} ------------")


def main():
    parser = argparse.ArgumentParser(description="Train Personalized Speech Enhancement (ESEtrain)")
    parser.add_argument("-C", "--config", type=str, required=True)
    parser.add_argument("-D", "--device", type=str, default="0", help="GPU id (e.g. '0') or 'cpu'")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    # CRITICAL: Set CUDA_VISIBLE_DEVICES before any torch.cuda call!
    if args.device.lower() != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")

    set_seed(args.seed)
    cfg = OmegaConf.load(args.config)
    trainer = Trainer(cfg, device=device)
    trainer.train()


if __name__ == "__main__":
    main()
