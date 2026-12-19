# ESEtrain 典型对比试听样本导览（5 大场景 × 9 轨逐版本对照）

本目录包含通过 [`tools/export_listening_demos.py`](../tools/export_listening_demos.py) 从**完全未参与训练的测试说话人与测试噪声**中导出的 **5 组典型对比试听音频**（16 kHz / 16-bit PCM WAV），完整指标数据同步归档于 [`demo_metrics.json`](./demo_metrics.json)。

> **试听说明**：由于仓库 `.gitignore` 默认忽略 `*.wav` 以防 Git 体积膨胀，音频文件保存在本地 `demos/case*/` 目录与服务器 `/mnt/data/project/wxl_project/pse_demos/`；任何环境下均可运行 `python tools/export_listening_demos.py -D 0` 一键复现完全一致的样本。

---

## 一、每组目录内 9 条音频文件命名对照

| 文件名 | 含义说明 | 所属版本与参数量 |
| :--- | :--- | :--- |
| `01_noisy_input.wav` | **原始带噪 / 含旁人干扰输入** | 原始音频 |
| `02_clean_target.wav` | **目标用户真实干净语音（参考标准答案）** | 真值参考 |
| `03_enroll_speaker.wav` | **用户提前录入的 2 句注册声纹音频**（与当前测试句完全不同） | 注册输入（送入 ECAPA 提取 192 维声纹） |
| `04_pure_mono_gtcrn_c32.wav` | **纯单耳最强基线**（无声纹，仅做通用降噪） | `GTCRN_Half (C=32, 3×DPGRNN)`, `97.0K` |
| `05_exp1_pgtcrn_v1_enroll.wav` | **Exp #1 第一代个性化模型（有注册）** | `pGTCRN_Half (C=16, 静态FiLM)`, `121.7K` |
| `06_exp2_pgtcrn_v2_enroll.wav` | **Exp #2 第二代个性化模型（有注册）** | `pGTCRN_Half_V2 (C=24, 单头交叉门控+声纹损失)`, `92.1K` |
| `07_exp3_v3_mixed_no_enroll.wav` | **Exp #3 全能旗舰版（关闭注册 / 传全 0 声纹）** | `pGTCRN_Half_V3 (Mixed, 无注册回退模式)`, `164.2K` |
| `08_exp3_v3_mixed_with_enroll.wav` | **Exp #3 全能旗舰版（开启注册 / 传入声纹）** | `pGTCRN_Half_V3 (Mixed, 有注册模式)`, `164.2K` |
| `09_exp3_v3_noiseonly_with_enroll.wav` | **Exp #3 纯噪声专精版（开启注册 / 仅纯噪训练）** | `pGTCRN_Half_V3 (NoiseOnly, 有注册模式)`, `164.2K` |

### 推荐听法（三步最容易听出差别）
1. **先听 `03_enroll_speaker.wav`**：花 3 秒记住目标用户的音色。
2. **再听 `01_noisy_input.wav` 与 `04_pure_mono_gtcrn_c32.wav` / `07_exp3_v3_mixed_no_enroll.wav`**：感受原始干扰有多大，以及传统纯单耳/未注册模型为什么无能为力。
3. **最后依次对比 `05` → `06` → `08`（干扰人声场景）或 `04` vs `09`（纯噪声/跨库场景）**：直观听出三代演进的清晰度、人声剥离度与音色自然度跃迁，最后用 `02_clean_target.wav` 对照真值。

---

## 二、5 组试听场景详解与逐轨实测指标

### 场景 1：`case01_interferer_sir_neg5dB/` — 极难强旁人干扰（SIR = -5 dB）
- **样本信息**：`vctk_dns_pse_v1/test` / `test_01944_with_interferer`（3.0s），目标 `p257` vs 旁人 `p345`，`SIR = -5 dB`（**旁人比目标响 5 dB**），`SNR = 15 dB`。
- **重点听什么**：
  - 听 `04_pure_mono` 和 `07_v3_mixed_no_enroll`：因为旁人更响，模型完全把**旁人**当成了主角，目标用户声音几乎被切没（`SpkSim` 跌至 `0.09–0.13`，`SI-SNR` 跌至 `-10 ~ -11.5 dB`）。
  - 依次听 `05 (Exp#1)` → `06 (Exp#2)` → `08 (Exp#3 Mixed 有注册)`：仅靠传入 `03` 提取的 192 维声纹，`08` 把更轻声的目标用户清晰“拎”了出来，旁人几乎消失，`SI-SNR` 较无注册暴涨 **`+18.39 dB`**！
  - 对比 `09 (V3 NoiseOnly)`：因为纯噪声专精版训练时没见过干扰人声，所以不会主动压掉旁人——一眼听懂 `Mixed` 与 `NoiseOnly` 的分工。

| 音频轨 | PESQ ↑ | STOI ↑ | SI-SNR (dB) ↑ | SDR (dB) ↑ | SpkSim ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01_noisy_input.wav` | 1.053 | 0.744 | -3.62 | -3.93 | 0.420 |
| `04_pure_mono_gtcrn_c32.wav` | 1.058 | 0.573 | -10.08 | -3.76 | 0.127 |
| `07_exp3_v3_mixed_no_enroll.wav` | 1.155 | 0.393 | -11.53 | -3.83 | 0.093 |
| `05_exp1_pgtcrn_v1_enroll.wav` | 1.151 | 0.657 | -0.99 | +1.86 | 0.453 |
| `06_exp2_pgtcrn_v2_enroll.wav` | 1.248 | 0.851 | +3.09 | +4.52 | **0.806** |
| **`08_exp3_v3_mixed_with_enroll.wav`** | **1.356** | **0.856** | **+6.86** | **+7.46** | 0.790 |
| `09_exp3_v3_noiseonly_with_enroll.wav` | 1.124 | 0.742 | -3.85 | -2.89 | 0.743 |

---

### 场景 2：`case02_interferer_sir_0dB/` — 等响鸡尾酒会双人重叠（SIR = 0 dB）
- **样本信息**：`vctk_dns_pse_v1/test` / `test_01149_with_interferer`（3.0s），目标 `p341` vs 旁人 `p275`，`SIR = 0 dB`（两人一样响），`SNR = 15 dB`。
- **重点听什么**：
  - `04_pure_mono` 与 `07_no_enroll` 只去掉了背景噪，两个说话人声音几乎原封不动混在一起（`SI-SNR ≈ +3.3 dB`）。
  - 对比 `05 (Exp#1)` → `06 (Exp#2)` → `08 (Exp#3 Mixed 有注册)`：三代逐级更干净，`08` 的 `SI-SNR` 冲到 **`+17.58 dB`**、`PESQ = 2.536`！
  - **特别留意响度/绝对尺度修复**：`05` 和 `06` 虽然 `SI-SNR` 已达 `12.8–14.6 dB`，但 `SDR` 只有 `8.1–8.9 dB`（增益漂移导致音量与原声不一致）；`08` 引入保尺度 SNR 损失后，`SDR` 直接追平到 **`+17.43 dB`**！

| 音频轨 | PESQ ↑ | STOI ↑ | SI-SNR (dB) ↑ | SDR (dB) ↑ | SpkSim ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01_noisy_input.wav` | 1.285 | 0.782 | +2.46 | +2.43 | 0.674 |
| `04_pure_mono_gtcrn_c32.wav` | 1.800 | 0.825 | +3.31 | +3.37 | 0.748 |
| `07_exp3_v3_mixed_no_enroll.wav` | 1.702 | 0.821 | +3.33 | +3.44 | 0.699 |
| `05_exp1_pgtcrn_v1_enroll.wav` | 2.460 | 0.905 | +12.78 | +8.86 | 0.720 |
| `06_exp2_pgtcrn_v2_enroll.wav` | 2.270 | 0.900 | +14.55 | +8.05 | **0.810** |
| **`08_exp3_v3_mixed_with_enroll.wav`** | **2.536** | **0.916** | **+17.58** | **+17.43** | 0.786 |
| `09_exp3_v3_noiseonly_with_enroll.wav` | 1.863 | 0.835 | +3.33 | +3.41 | 0.784 |

---

### 场景 3：`case03_interferer_noisy_sir_5dB/` — 强背景噪声 + 旁人谈话（SNR = 5 dB, SIR = 5 dB）
- **样本信息**：`vctk_dns_pse_v1/test` / `test_01772_with_interferer`（3.0s），目标 `p257` vs 旁人 `p345`，`SNR = 5 dB`、`SIR = +5 dB`（贴近咖啡厅/开放式办公室通话）。
- **重点听什么**：
  - `04_pure_mono` 去掉了环境噪声，但旁人声音依然清晰留在耳边（`SI-SNR +2.51 dB`，`SpkSim` 仅 `0.137`）。
  - `08 (Exp#3 Mixed 有注册)` 同时压制背景噪和旁人谈话，`SI-SNR` 升至 **`+13.21 dB`**、`SDR` 达 **`+13.20 dB`**、`SpkSim` 飙升至 **`0.618`**。

| 音频轨 | PESQ ↑ | STOI ↑ | SI-SNR (dB) ↑ | SDR (dB) ↑ | SpkSim ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01_noisy_input.wav` | 1.058 | 0.773 | -3.02 | -3.01 | 0.278 |
| `04_pure_mono_gtcrn_c32.wav` | 1.178 | 0.822 | +2.51 | +3.16 | 0.137 |
| `07_exp3_v3_mixed_no_enroll.wav` | 1.152 | 0.824 | +2.01 | +3.07 | 0.219 |
| `05_exp1_pgtcrn_v1_enroll.wav` | 1.330 | 0.848 | +11.51 | +8.18 | 0.516 |
| `06_exp2_pgtcrn_v2_enroll.wav` | 1.306 | **0.850** | +12.65 | +7.80 | 0.598 |
| **`08_exp3_v3_mixed_with_enroll.wav`** | **1.417** | 0.846 | **+13.21** | **+13.20** | **0.618** |
| `09_exp3_v3_noiseonly_with_enroll.wav` | 1.174 | 0.824 | +2.58 | +3.35 | 0.320 |

---

### 场景 4：`case04_pure_noise_snr_0dB/` — 纯强环境噪声（无旁人，SNR = 0 dB）
- **样本信息**：`vctk_dns_pse_v1/test` / `test_00216_no_interferer`（3.0s），目标 `p257`，无干扰人声，`SNR = 0 dB`。
- **重点听什么**：
  - 验证核心问题：**“旁边没人说话、只有纯环境噪时，提前录声音还能更清晰吗？”**
  - `05 (Exp#1)` 因为 88 人过拟合，反而不如纯单耳 `04`（`PESQ 1.633 vs 1.820`）。
  - 到 Exp #3：同一模型的 `07 (无注册)` → `08 (有注册)` 已经实现正收益（`PESQ 1.748 → 1.871`）；而与 `04` 完全同数据同容量对照的 **`09 (Exp#3 NoiseOnly 有注册)`** 更冲到 **`PESQ = 2.037 (+0.218)`、`SI-SNR = +12.82 dB`、`SpkSim = 0.844`**，人声残噪更少、音色更接近真实 `02`。

| 音频轨 | PESQ ↑ | STOI ↑ | SI-SNR (dB) ↑ | SDR (dB) ↑ | SpkSim ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01_noisy_input.wav` | 1.108 | 0.913 | -7.85 | -8.00 | 0.762 |
| `04_pure_mono_gtcrn_c32.wav`（同容量纯单耳） | 1.820 | 0.967 | +12.16 | +12.41 | 0.792 |
| `05_exp1_pgtcrn_v1_enroll.wav` | 1.633 | 0.942 | +10.08 | +7.04 | 0.811 |
| `06_exp2_pgtcrn_v2_enroll.wav` | 1.680 | 0.964 | +11.92 | +7.38 | 0.808 |
| `07_exp3_v3_mixed_no_enroll.wav` | 1.748 | **0.970** | +12.04 | +12.27 | 0.787 |
| `08_exp3_v3_mixed_with_enroll.wav` | 1.871 | 0.968 | +12.53 | +12.56 | 0.838 |
| **`09_exp3_v3_noiseonly_with_enroll.wav`** | **2.037** | 0.967 | **+12.82** | **+13.04** | **0.844** |

---

### 场景 5：`case05_voicebank_cross_mic/` — 跨数据集、跨麦克风泛化（VoiceBank-DEMAND `p232_063`）
- **样本信息**：`VoiceBank-DEMAND/16k/test` / `p232_063.wav`（2.26s），零泄露未见说话人 `p232`（`mic1` 频响与训练主体 VCTK `mic2` 明显不同），注册语料为同人另两句 `p232_109` + `p232_160`。
- **重点听什么**：
  - 对比 `05 (Exp#1)` → `06 (Exp#2)` → `09 (Exp#3 NoiseOnly)`：
    - `05 (Exp#1)` 没见过多样麦克风和 EQ 增强，高频被误杀、听感发闷（`PESQ 2.266, STOI 0.937, SDR 7.64 dB`）；
    - `06 (Exp#2)` 加入 1,810 说话人 + 跨麦 EQ 后清晰度大涨（`PESQ 2.938, SI-SNR +17.06 dB`），但仍存在增益尺度漂移（`SDR 10.51 dB`）；
    - `08 (Exp#3 Mixed)` 与 **`09 (Exp#3 NoiseOnly)`** 既保住了亮透高频，又把 `SDR` 完全拉平到 `16.94 / 17.62 dB`，**`09` 的 PESQ 达到 `3.175`（大幅领先同容量纯单耳 `04` 的 `2.427` 整整 `+0.748`！）**，几乎贴近干净原声 `02`。

| 音频轨 | PESQ ↑ | STOI ↑ | SI-SNR (dB) ↑ | SDR (dB) ↑ | SpkSim ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01_noisy_input.wav` | 1.930 | 0.984 | +5.45 | +5.44 | 0.938 |
| `04_pure_mono_gtcrn_c32.wav`（同容量纯单耳） | 2.427 | 0.971 | +15.43 | +15.36 | 0.831 |
| `05_exp1_pgtcrn_v1_enroll.wav` | 2.266 | 0.937 | +11.65 | +7.64 | 0.837 |
| `06_exp2_pgtcrn_v2_enroll.wav` | 2.938 | 0.979 | +17.06 | +10.51 | 0.895 |
| `07_exp3_v3_mixed_no_enroll.wav` | 2.959 | 0.986 | +15.83 | +15.49 | 0.895 |
| `08_exp3_v3_mixed_with_enroll.wav` | 3.119 | 0.984 | +17.15 | +16.94 | 0.889 |
| **`09_exp3_v3_noiseonly_with_enroll.wav`** | **3.175** | **0.988** | **+17.62** | **+17.62** | **0.908** |
