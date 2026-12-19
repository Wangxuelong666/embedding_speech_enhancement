# ESEtrain — Embedding-Conditioned Personalized Speech Enhancement

Lightweight, strictly causal monaural **Personalized Speech Enhancement (PSE)** & **Target Speaker Extraction (TSE)** framework built on top of `GTCRN_Half` (`Abs-Hunet`: `LearnableFilterBank` + `HalfDecoder`) and pretrained **ECAPA-TDNN** speaker embeddings (`192-d`).

When a short enrollment recording (2–8 s) of the target speaker is provided in advance, the enhancer extracts a fixed 192-d speaker embedding **once** (zero ECAPA overhead during real-time frame-by-frame enhancement) to significantly improve both background denoising and interfering-speaker suppression. Through **Smart Enrollment Dropout**, the exact same model gracefully falls back to general monaural speech enhancement when no enrollment audio is supplied (`spk_emb = None` or zeros).

## Key Features

- **Decoupled One-Time ECAPA-TDNN Enrollment (`models/ecapa_tdnn.py`)**:
  - Directly loads VoxCeleb2-pretrained `ECAPA-TDNN(C=1024)` (`pretrain.model`, 192-d, EER 0.96%) with zero third-party framework bloat.
  - Also includes an AAM-Softmax pretraining / fine-tuning script (`tools/train_ecapa_pretrain.py`).
- **Ultra-Lightweight Strictly Causal Personalized Enhancer (`models/pgtcrn_half.py`)**:
  - Extends `GTCRN_Half` (~43K params) with **Low-Rank Factorized Channel×Frequency FiLM (`SpkFreqFiLM2d`)** before/between DPGRNN blocks and a lightweight decoder skip gate (`SpkChannelFreqGate2d`), adding minimal parameters and virtually zero extra per-frame MACs while maintaining strict frame-level causality (`past_diff == 0.00e+00`).
  - Explicit `has_enroll` gating guarantees bit-exact equivalence between `spk_emb=None` and `spk_emb=0` fallback mode.
- **Smart Enrollment Dropout & Zero-Leakage Data Protocol**:
  - Uses VCTK 0.92 (108 speakers: **88 train / 10 val / 10 test**, explicitly pinning VoiceBank-DEMAND test speakers `p232` & `p257` into `test` to guarantee zero speaker leakage on cross-dataset evaluation) + DNS3 (65,302 noises, strictly disjoint 85% / 7.5% / 7.5% split).
  - Dynamic on-the-fly mixing (`no_interferer` + `with_interferer`), applying Enrollment Dropout **only** on `no_interferer` samples so interfering-speaker supervision never suffers target-speaker ambiguity.
- **Crash-Resumable Training & Dual-Benchmark Evaluation**:
  - Atomic per-epoch `latest.tar` + `auto_resume: true` + `.stage3_done`.
  - Stratified evaluation on both fixed `vctk_dns_pse_v1/test` (`no_interferer` vs `with_interferer`, by SNR/SIR, `with_enroll` vs `no_enroll`, plus ECAPA `spk_sim`) and standard `VoiceBank-DEMAND 16k/test` (824 unseen utterances).

## Project Structure

```text
ESEtrain/
├── models/
│   ├── __init__.py
│   ├── ecapa_tdnn.py          # ECAPA-TDNN (C=1024, 192-d) + PretrainedSpeakerEncoder wrapper
│   ├── gtcrn_half.py          # Pure monaural GTCRN_Half baseline (supports C=16/24/32, num_dpgrnn=2/3)
│   ├── pgtcrn_half.py         # Exp #1: Personalized pGTCRN_Half (Factorized Channel-Freq FiLM)
│   ├── pgtcrn_half_v2.py      # Exp #2: pGTCRN_Half_V2 (C=24 + Causal T-F Speaker Cross-Gate, 92.1K)
│   └── pgtcrn_half_v3.py      # Exp #3: pGTCRN_Half_V3 (C=32 + Early FiLM + 3xDPGRNN + 2x4-Head Cross-Gate)
├── prepare_datasets/
│   ├── prepare_vctk_16k.py            # 48k FLAC -> 16k WAV + zero-leakage speaker/noise splits
│   ├── add_dns_speakers.py            # Exp #2+: Expand train pool with 1,722 DNS3 read_speech speakers
│   ├── precompute_ecapa_embeddings.py # Precompute 192-d ECAPA embeddings + unseen-speaker EER audit
│   └── build_fixed_eval_sets.py       # Deterministic Val & Test sets (no_interferer + with_interferer)
├── docs/
│   ├── ESEtrain_个性化单耳增强演进与实验报告.md  # Full technical guide & Exp #1/#2 results
│   └── results/                       # Archived structured evaluation JSONs
├── dataloader.py              # DynamicPSETrainDataset, FixedPSEEvalDataset, VoiceBankPSETestDataset
├── loss_factory.py            # PersonalizedHybridLoss (Compressed RI/Mag + SI-SNR + optional ECAPA cosine)
├── metrics.py                 # Wideband PESQ, STOI, SI-SNR, SDR
├── scheduler.py               # LinearWarmupCosineAnnealingLR
├── train.py                   # Crash-resumable trainer with stratified val metrics
├── infer.py                   # Dual-benchmark evaluator (PSE Test + VoiceBank-DEMAND, with/no enroll)
├── tools/
│   ├── benchmark_efficiency.py        # Params, MMACs/s, strict causality, zero-fallback, CPU/GPU RTF
│   └── train_ecapa_pretrain.py        # Optional AAM-Softmax ECAPA-TDNN fine-tuning / pretraining
└── configs/
    ├── cfg_train_smoke.yaml
    ├── cfg_train_baseline_mono_noiseonly.yaml
    ├── cfg_train_baseline_mono.yaml
    └── cfg_train_pgtcrn_b1.yaml
```

## Quick Start

```bash
# 1. Local CPU smoke test & model verification
python tools/benchmark_efficiency.py --cpu_runs 4
python train.py -C configs/cfg_train_smoke.yaml -D cpu

# 2. Prepare 16 kHz VCTK, precompute ECAPA embeddings, and build fixed Val/Test sets (server)
python prepare_datasets/prepare_vctk_16k.py
python prepare_datasets/precompute_ecapa_embeddings.py
python prepare_datasets/build_fixed_eval_sets.py

# 3. Train pure monaural baselines & personalized pGTCRN_Half in parallel
python train.py -C configs/cfg_train_pgtcrn_b1.yaml -D 0
python train.py -C configs/cfg_train_baseline_mono.yaml -D 1
python train.py -C configs/cfg_train_baseline_mono_noiseonly.yaml -D 2

# 4. Evaluate on VCTK+DNS3 PSE Test & VoiceBank-DEMAND Test (both with_enroll & no_enroll)
python infer.py --exp_dir /mnt/data/project/wxl_project/pse_exps/exp1_pgtcrn_half_film -D 0 --n_jobs 8
```
