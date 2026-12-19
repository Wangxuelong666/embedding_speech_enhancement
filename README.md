# ESEtrain — Embedding-Conditioned Personalized Speech Enhancement

Lightweight, strictly causal monaural **Personalized Speech Enhancement (PSE)** & **Target Speaker Extraction (TSE)** framework built on top of `GTCRN_Half` (`Abs-Hunet`: `LearnableFilterBank` + `HalfDecoder`) and VoxCeleb2-pretrained **ECAPA-TDNN** speaker embeddings (`192-d`).

When a short enrollment recording (3–6 s) of a new target user is provided beforehand, the system extracts a fixed 192-d speaker embedding **once** (zero ECAPA compute during real-time streaming enhancement, **zero fine-tuning or retraining on the new user**) to significantly improve both background denoising and interfering-speaker suppression. Through **Smart Enrollment Dropout** and explicit zero-gating (`Zero=None` error `0.00e+00`), the exact same model seamlessly falls back to general monaural speech enhancement when no enrollment audio is supplied.

- **Full Beginner-Friendly Technical & Experimental Report (Chinese)**: [`docs/ESEtrain_个性化单耳增强演进与实验报告.md`](./docs/ESEtrain_个性化单耳增强演进与实验报告.md)
- **Representative Listening Demo Guide & Per-Sample Metrics**: [`demos/README.md`](./demos/README.md) · [`demos/demo_metrics.json`](./demos/demo_metrics.json)
- **Archived Structured Evaluation JSONs**: [`docs/results/`](./docs/results/)

## Three-Generation Evolution Summary

All models are verified **strictly frame-causal** (`past_diff == 0.00e+00`) and evaluated under a strict **zero speaker/noise leakage** protocol on both fixed `vctk_dns_pse_v1/test` (2,000 samples: 1,000 `no_interferer` + 1,000 `with_interferer`) and cross-dataset `VoiceBank-DEMAND 16k/test` (824 samples, unseen speakers `p232` & `p257`):

| Generation / Model | Params | MMACs/s | Single-Core CPU RTF | Key Method Upgrade | PSE Overall (`with_enroll`)<br/>PESQ / STOI / SI-SNR / SDR / SpkSim | `with_interferer`<br/>SI-SNR / SDR / SpkSim | `no_interferer`<br/>PESQ / SI-SNR / SpkSim | VoiceBank-DEMAND<br/>PESQ / SI-SNR / SDR |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Noisy Input** | — | — | — | Raw input | 1.221 / 0.711 / -1.58 / -1.59 / 0.549 | -3.58 / -3.59 / 0.431 | 1.294 / +0.42 / 0.667 | 1.980 / +8.45 / +8.45 |
| **Exp #1** `pGTCRN_Half` | 121.7K | 23.72 | 0.0264 | Low-rank static `SpkFreqFiLM2d` (88 VCTK spks) | 1.545 / 0.749 / +5.27 / +5.16 / 0.525 | +2.09 / +3.69 / 0.453 | 1.766 / +8.46 / 0.596 | 1.891 / +9.53 / +6.17 |
| **Exp #2** `pGTCRN_Half_V2` | **92.1K** | 48.62 | 0.0322 | `C=24` + `CausalSpkCrossGate` + 1,810 spks + Mic EQ + ECAPA loss | 1.608 / 0.771 / +6.36 / +5.49 / 0.617 | +2.70 / +3.88 / 0.543 | 1.859 / +10.01 / 0.691 | 2.203 / +15.24 / +9.13 |
| **Exp #3** `Mono C=32 3DP` (Matched Control) | 97.0K | 88.17 | 0.0407 | Equal-capacity pure monaural baseline (`NoiseOnly`, 200 ep) | 1.656 / 0.754 / +5.74 / +7.01 / 0.513 | +0.28 / +2.15 / 0.393 | 2.013 / +11.19 / 0.634 | 2.143 / +16.85 / +16.93 |
| **Exp #3** `pGTCRN_Half_V3 (NoiseOnly)` | 164.2K | 104.32 | 0.0452 | Pure-noise specialist (`p_interferer=0`, beats matched Mono on all 5 metrics!) | 1.696 / 0.766 / +6.19 / +7.32 / 0.597 | +0.91 / +2.57 / 0.480 | **2.064 / +11.47 / 0.715** | **2.360 / +17.21 / +17.29** |
| **Exp #3** `pGTCRN_Half_V3 (Mixed)` | **164.2K** | **104.32** | **0.0452** | `C=32` + Early FiLM (`F=65`) + 3×DPGRNN + 2×4-Head CrossGate + Scale-Preserving SNR | **1.697 / 0.776 / +6.84 / +8.06 / 0.649** | **+3.25 / +5.18 / 0.585** | 1.965 / +10.44 / 0.713 | 2.230 / +14.82 / +14.68 (`no_enroll`: **2.434**) |

## Project Structure

```text
ESEtrain/
├── models/
│   ├── __init__.py
│   ├── ecapa_tdnn.py          # ECAPA-TDNN (C=1024, 192-d) + PretrainedSpeakerEncoder wrapper
│   ├── gtcrn_half.py          # Pure monaural GTCRN_Half baseline (supports C=16/24/32, num_dpgrnn=2/3)
│   ├── pgtcrn_half.py         # Exp #1: pGTCRN_Half (Factorized Channel-Freq FiLM, 121.7K)
│   ├── pgtcrn_half_v2.py      # Exp #2: pGTCRN_Half_V2 (C=24 + Causal T-F Speaker Cross-Gate, 92.1K)
│   └── pgtcrn_half_v3.py      # Exp #3: pGTCRN_Half_V3 (C=32 + Early FiLM + 3xDPGRNN + 2x4-Head Cross-Gate, 164.2K)
├── prepare_datasets/
│   ├── prepare_vctk_16k.py            # 48k FLAC -> 16k WAV + zero-leakage speaker/noise splits
│   ├── add_dns_speakers.py            # Expand train pool with 1,722 DNS3 read_speech speakers (1,810 total)
│   ├── precompute_ecapa_embeddings.py # Precompute 192-d ECAPA embeddings + unseen-speaker EER audit
│   └── build_fixed_eval_sets.py       # Deterministic Val & Test sets (no_interferer + with_interferer)
├── docs/
│   ├── ESEtrain_个性化单耳增强演进与实验报告.md  # Complete beginner-friendly technical & experimental archive
│   └── results/                       # Archived structured evaluation JSONs (Exp #1/#2/#3 + ECAPA audit)
├── demos/
│   ├── README.md                      # 5-case listening comparison guide & per-track metrics
│   └── demo_metrics.json              # Exact PESQ/STOI/SI-SNR/SDR/SpkSim for all exported demo tracks
├── dataloader.py              # DynamicPSETrainDataset (+ Mic EQ & Emb Noise), FixedPSEEvalDataset, VoiceBankPSETestDataset
├── loss_factory.py            # PersonalizedHybridLoss (Compressed RI/Mag + SI-SNR + Scale-Preserving SNR + ECAPA cosine)
├── metrics.py                 # Wideband PESQ, STOI, SI-SNR, SDR
├── scheduler.py               # LinearWarmupCosineAnnealingLR
├── train.py                   # Crash-resumable trainer with stratified val metrics
├── infer.py                   # Dual-benchmark evaluator (PSE Test + VoiceBank-DEMAND, with/no enroll)
├── tools/
│   ├── benchmark_efficiency.py        # Params, MMACs/s, strict causality, zero-fallback, CPU/GPU RTF
│   ├── export_listening_demos.py      # Reproducibly export 5 comparison listening demo groups (9 tracks/case)
│   └── train_ecapa_pretrain.py        # Optional AAM-Softmax ECAPA-TDNN fine-tuning / pretraining
└── configs/                           # Full configs for Exp #1, Exp #2, Exp #3 (Mixed / NoiseOnly / Matched Mono)
```

## Quick Start

```bash
# 1. Local CPU smoke test & model efficiency/causality check
python tools/benchmark_efficiency.py --cpu_runs 4
python train.py -C configs/cfg_train_smoke.yaml -D cpu

# 2. Prepare 16 kHz VCTK, expand 1,810-speaker pool, precompute ECAPA embeddings, and build fixed Val/Test sets
python prepare_datasets/prepare_vctk_16k.py
python prepare_datasets/precompute_ecapa_embeddings.py
python prepare_datasets/build_fixed_eval_sets.py
python prepare_datasets/add_dns_speakers.py

# 3. Train Exp #3 flagship (Mixed, NoiseOnly, and Matched Mono C=32 3DP)
python train.py -C configs/cfg_train_exp3_pgtcrn_v3.yaml -D 0
python train.py -C configs/cfg_train_exp3_pgtcrn_v3_noiseonly.yaml -D 1
python train.py -C configs/cfg_train_exp3_mono_c32_noiseonly.yaml -D 2

# 4. Evaluate on VCTK+DNS3 PSE Test & VoiceBank-DEMAND Test (both with_enroll & no_enroll)
python infer.py --exp_dir /mnt/data/project/wxl_project/pse_exps/exp3_pgtcrn_v3_mixed -D 0 --n_jobs 8

# 5. Export the 5 representative listening demo groups (9 aligned 16 kHz WAVs per case)
python tools/export_listening_demos.py -D 0
```
