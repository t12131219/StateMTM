# StateMTM: Multi-State Consistency Masked Time-Series Pre-Training

**StateMTM** 是一个面向多元时间序列的通用自监督预训练框架，融合了**掩码时序建模（生成式重建）**与**多状态一致性（对比学习）**。模型在可见补丁上执行多尺度时频分解，并通过带相对滞后偏置与自适应比例稀疏筛选的跨通道软注意力聚合全局潜在状态，在 **StateMTM-v2（`--arch v2`）** 中进一步引入跨掩码同态一致性、逐通道掩码解码与门控全局状态融合，覆盖**长期预测、多变量分类（含少样本）、跨域迁移与无监督异常检测**四大任务。

---

## 架构总览与 V2 升级

![StateMTM Architecture](assets/statemtm_architecture.jpg)

### 核心设计（`v1` 与 `v2`）
1. **可见区域防泄露归一化与多尺度时频分解**（[decomposition.py](state_pretrain/layers/decomposition.py)）
   - `RevIN` 与 `MultiScaleDecomposition` 严格仅基于 `visible` 掩码区域统计均值/方差，分解出多尺度移动平均趋势（`trends`）、季节残差（`seasonals`）以及按补丁计算的 FFT 频域幅值（`frequency`）。
2. **权重共享 & 分块安全的 Patch Transformer 编码器**（[state_mtm.py](state_pretrain/models/state_mtm.py)）
   - 叠加位置嵌入（`position`）与特征视图嵌入（`feature`），通过参数共享的 `TransformerEncoder` 提取局部表征 `encoded`；支持 `encode_chunk_size=4096` 分块编码，规避 321 通道 `Electricity` / 862 通道 `Traffic` 的 CUDA SDPA `gridDim` 限制。
3. **滞后感知跨通道软聚合（`LagAwareSoftAttention`）**（[soft_connection.py](state_pretrain/layers/soft_connection.py)）
   - 引入有符号相对补丁偏移偏置 `lag_bias` 显式建模通道间领先-滞后关系；当通道数 `> 16` 时默认启用比例稀疏 `top_k_ratio=0.20`（至少保留 8 个关键上下文），聚合成共享的 `global_state`。
4. **StateMTM-v2 核心升级（`--arch v2`，默认 `v1` 保持向后兼容）**
   - **跨掩码同态状态一致性**（[state_losses.py](state_pretrain/losses/state_losses.py)）：开启 `same_state_consistency=True`，在两次随机掩码视图间对齐**相同物理状态**（`Trend ↔ Trend`、`Seasonal ↔ Seasonal`、`Freq ↔ Freq` + `Global ↔ Global`），避免多尺度特征坍塌，保留互补性。
   - **逐通道掩码解码 + 门控全局状态**：引入可学习 `mask_token`、分块共享 1 层 `v2_channel_decoder` 与可学习门控 `v2_global_gate`，解除高维通道压缩进单向量的重构瓶颈；预测分支 `forecast()` 通过零初始化 `v2_forecast_gate` 平滑注入 `global_state`。
   - **逐通道 + 全局门控重构（异常检测）**：`reconstruct(x, mask_ratio=...)` 结合逐通道多尺度表征与门控全局状态，配合 `--ad_mask_ratio`（如 `0.25`）进行去噪重构训练。
   - **双分支通道保留分类（`classify()`）**：拼接注意力池化 `global_state`（`[B, D]`）与逐通道池化表征 `encoded.mean(dim=(2, 3)).flatten(1)`（`[B, C·D]`）送入 `v2_classification_head`，兼顾长序列全局语义与短序列逐通道空间判别力。
   - **下游优化协议对齐**：在 `run_experiment.py` 与 `run_classification.py` 中支持 `--cosine_lr`、`--patience` 与 `--encoder_lr_scale`。

---

## 目录结构

```text
Project/
├── assets/
│   └── statemtm_architecture.jpg          # StateMTM 架构示意图
├── results/
│   ├── fair_v2/                           # 3 种子双轨公平对比基线结果（318 份 JSON）
│   └── v2_main/                           # StateMTM-v2 全量 3 种子结果（60 份 JSON）
├── state_pretrain/
│   ├── data/dataset.py                    # 预测（ETT/Weather/Electricity/Traffic/Exchange/Synthetic）与分类数据加载
│   ├── layers/
│   │   ├── decomposition.py               # 可见区域 RevIN 与多尺度时频分解
│   │   └── soft_connection.py             # LagAwareSoftAttention（滞后偏置 + 比例 top-k）
│   ├── losses/state_losses.py             # StateConsistencyLoss（支持 same_state_consistency）& AutomaticWeightedLoss
│   ├── models/
│   │   ├── state_mtm.py                   # StateMTM（支持 arch=v1/v2）、ForecastingHead、ClassificationHead
│   │   └── baselines.py                   # 外部基线（PatchTST、ShuffleMTM、SimMTM、TS2Vec Official、TimesNet AD）
│   ├── run_experiment.py                  # 多元长序列预测 & 跨域迁移实验脚本
│   ├── run_classification.py              # 多元时间序列分类实验脚本（支持少样本 label_fraction）
│   ├── run_anomaly.py                     # 无监督异常检测评估脚本（PA-F1 + Raw-F1 + ROC-AUC）
│   ├── run_baseline.py                    # 双轨制基线统一评估脚本（forecast / classify）
│   ├── analyze_mechanisms.py              # 线性 CKA 与 Capacity-Robustness 机制诊断脚本
│   ├── analyze_interpretability.py        # 滞后与注意力可解释性分析脚本
│   └── plot_results.py                    # 结果可视化脚本
├── tests/
│   ├── test_state_mtm.py
│   ├── test_baselines.py
│   ├── test_phase1_fair.py
│   └── test_state_mtm_v2.py
└── requirements.txt
```

---

## 环境安装与快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行全部单元测试（67 项用例）

```bash
pytest tests/ -v
```

### 3. 运行 StateMTM-v2 与基线实验

- **多元长序列预测（`--arch v2`）**：
  ```bash
  # 中低维数据集（C <= 16，推荐 encoder_lr_scale=0.3）
  python -m state_pretrain.run_experiment --dataset ETTh1 --mode mode2 --ablation full --arch v2 \
    --pretrain_epochs 30 --lp_epochs 5 --ft_epochs 15 --patience 5 --cosine_lr --encoder_lr_scale 0.3 --amp

  # 高维数据集（C > 16，如 862 通道 Traffic，推荐 encoder_lr_scale=1.0）
  python -m state_pretrain.run_experiment --dataset traffic --mode mode2 --ablation full --arch v2 \
    --horizons 96,192 --pretrain_epochs 10 --lp_epochs 2 --ft_epochs 12 --patience 5 --cosine_lr \
    --encoder_lr_scale 1.0 --batch_size 16 --stride 4 --amp
  ```
- **多元时间序列分类（支持少样本 `--label_fraction`）**：
  ```bash
  python -m state_pretrain.run_classification --dataset NATOPS --mode mode2 --ablation full --arch v2 \
    --patch_size 4 --label_fraction 1.0 --pretrain_epochs 40 --lp_epochs 10 --ft_epochs 25 \
    --patience 7 --cosine_lr --encoder_lr_scale 0.3 --batch_size 16 --amp
  ```
- **无监督异常检测（`PSM` / `MSL` / `SMAP` / `SWaT` / `synthetic`）**：
  ```bash
  python -m state_pretrain.run_anomaly --dataset PSM --model statemtm --arch v2 --ad_mask_ratio 0.25 \
    --win_size 100 --step 100 --train_step 50 --patch_size 4 --pretrain_epochs 15 --ft_epochs 10 --amp
  ```
- **外部基线与同骨干锚点（`random_init`, `patchtst`, `shufflemtm`, `simmtm`, `ts2vec`, `timesnet`）**：
  ```bash
  python -m state_pretrain.run_baseline --task forecast --model shufflemtm --dataset ETTh1 --cosine_lr --patience 5
  python -m state_pretrain.run_baseline --task classify --model ts2vec --ts2vec_official --dataset NATOPS
  ```

---

## 双轨制公平对比主表结果（3 种子 `42/43/44` Mean ± Std）

以下均出自统一双轨公平评测（`results/v2_main/` 与 `results/fair_v2/`）：轨道 A 采用同构骨干控制变量 + `Random Init.`（无预训练同骨干锚点），轨道 B 引入异构官方协议基线（`TS2Vec Official` 10 层扩张因果卷积 + `dim=320` + 冻结表征 RBF 核分类器、`TimesNet`）。

### 1. 长期时序预测主表（8 大数据集，Test Average MSE / MAE）

| 数据集 | `Random Init.` (StateMTM 骨干) | `PatchTST` | `ShuffleMTM` | `SimMTM` | **`StateMTM-v2` (Ours)** |
|---|---|---|---|---|---|
| **ETTh1** | 0.5474 ± 0.0026 / **0.5183** | **0.5383 ± 0.0015** / 0.5192 | 0.5467 ± 0.0030 / 0.5192 | 0.5619 ± 0.0068 / 0.5321 | 0.5523 ± 0.0037 / 0.5230 |
| **ETTh2** | 0.3219 ± 0.0038 / 0.3784 | 0.3222 ± 0.0026 / 0.3800 | 0.3221 ± 0.0011 / **0.3782** | 0.3220 ± 0.0041 / 0.3820 | **0.3178 ± 0.0015** / 0.3783 |
| **ETTm1** | **0.4715 ± 0.0003** / **0.4564** | 0.4870 ± 0.0022 / 0.4636 | 0.4857 ± 0.0041 / 0.4635 | 0.4816 ± 0.0045 / 0.4629 | **0.4814 ± 0.0023** / 0.4632 |
| **ETTm2** | **0.2242 ± 0.0014** / **0.3133** | 0.2302 ± 0.0024 / 0.3186 | 0.2262 ± 0.0011 / 0.3159 | 0.2355 ± 0.0008 / 0.3236 | **0.2260 ± 0.0017** / 0.3155 |
| **Weather** | 0.2587 ± 0.0014 / 0.2798 | 0.2569 ± 0.0007 / 0.2805 | **0.2550 ± 0.0008** / 0.2798 | 0.2551 ± 0.0003 / **0.2792** | 0.2560 ± 0.0010 / 0.2798 |
| **Exchange** | **0.3794 ± 0.0067** / **0.4134** | 0.3818 ± 0.0044 / 0.4148 | 0.3957 ± 0.0068 / 0.4199 | 0.3830 ± 0.0140 / 0.4143 | 0.4065 ± 0.0186 / 0.4256 |
| **Electricity** (321ch) | **0.1912 ± 0.0002** / **0.2732** | 0.1957 ± 0.0008 / 0.2790 | 0.1919 ± 0.0005 / 0.2757 | 0.1958 ± 0.0012 / 0.2797 | 0.1922 ± 0.0020 / 0.2794 |
| **Traffic** (862ch) | 0.5080 ± 0.0015 / 0.3359 | 0.5040 ± 0.0030 / **0.3235** | 0.5079 ± 0.0012 / 0.3327 | 0.5049 ± 0.0007 / 0.3325 | **0.4886 ± 0.0027** / 0.3305 |
| **Avg Rank (MSE / MAE)** | **2.38 / 1.88** | 3.38 / 3.50 | 3.00 / 3.00 | 3.62 / 3.50 | **2.62** / 3.12 |

- **客观定位与现状**：在 8 大预测集上，`StateMTM-v2` 的 MSE 平均排名（`2.62`）优于外部基线 `ShuffleMTM`（`3.00`）、`PatchTST`（`3.38`）与 `SimMTM`（`3.62`），并在 862 通道 `Traffic`（`0.4886`）与 `ETTh2`（`0.3178`）取得最优；但尚未稳定超越同骨干无预训练的 **`Random Init.`（`2.38 / 1.88`）**（在 5/8 数据集上 MSE 仍略逊于 `Random Init.`，仅在启用 `encoder_lr_scale=1.0` 的 `Weather` 与 `Traffic` 上实现了反超）。
- **跨域迁移（3 种子）**：`StateMTM-v1` 在低维跨域迁移表现最优（`ETTh2 → ETTm1`: **0.4757 / 0.4565**，`Weather → ETTh1`: 0.5523 / **0.5215**，优于 `ShuffleMTM` 与 `SimMTM`）。

### 2. 多变量时间序列分类主表（Test Accuracy Mean ± Std）

| 数据集 / 标注比例 | `Random Init.` | `PatchTST` | `ShuffleMTM` | `SimMTM` | **`StateMTM-v2` (Ours)** | `TS2Vec Official` |
|---|---|---|---|---|---|---|
| **BasicMotions** (100%) | 0.3917 ± 0.2454 | 0.8500 ± 0.2385 | 0.8167 ± 0.0629 | 0.7583 ± 0.0764 | **0.7417 ± 0.0764** | **0.9083 ± 0.0577** |
| **NATOPS** (20% labels) | 0.1667 ± 0.0000 | 0.5000 ± 0.0222 | 0.4944 ± 0.0949 | 0.6685 ± 0.0452 | **0.5759 ± 0.0589** | **0.8000 ± 0.0962** |
| **NATOPS** (50% labels) | 0.2630 ± 0.0624 | 0.6870 ± 0.0472 | 0.6519 ± 0.0695 | 0.7537 ± 0.0545 | **0.7148 ± 0.0170** | **0.9000 ± 0.0389** |
| **NATOPS** (100% labels) | 0.4074 ± 0.2158 | 0.8241 ± 0.0140 | 0.7481 ± 0.0570 | 0.7963 ± 0.0285 | **0.7981 ± 0.0170** | **0.9241 ± 0.0339** |
| **Heartbeat** (100%) | 0.7220 ± 0.0000 | 0.7154 ± 0.0056 | 0.7073 ± 0.0129 | 0.6537 ± 0.0297 | 0.6780 ± 0.0495（`v1`: **0.7350**） | **0.7333 ± 0.0171** |
| **SelfRegulationSCP1** (100%) | **0.8350 ± 0.0466** | 0.7577 ± 0.0419 | 0.7383 ± 0.0724 | 0.7656 ± 0.0478 | **0.8180 ± 0.0154** | 0.7622 ± 0.0188 |
| **Avg Acc Rank** | 4.50 | 3.33 | 4.67 | 3.50 | **3.50** | **1.50** |

### 3. 无监督时序异常检测主表（PA-F1 / Raw-F1 Mean ± Std）

| 数据集 | `Random Init.` | `PatchTST` | `ShuffleMTM` | `SimMTM` | **`StateMTM-v2` (Ours)** | `TimesNet` |
|---|---|---|---|---|---|---|
| **MSL** (PA / Raw) | 0.8681 / 0.0711 | **0.8898** / 0.0644 | 0.8783 / 0.0601 | 0.8815 / 0.0731 | 0.8406 / **0.0771** | 0.8313 / **0.1012** |
| **PSM** (PA / Raw) | 0.9498 / 0.0410 | **0.9586** / 0.0316 | 0.9562 / 0.0351 | 0.9395 / 0.0353 | **0.9556** / **0.0489** | 0.9400 / **0.0566** |
| **SMAP** (PA / Raw) | 0.6938 / 0.0141 | 0.7334 / 0.0172 | **0.7490** / 0.0196 | 0.7441 / 0.0216 | 0.7164 / **0.0257** | 0.7005 / 0.0255 |
| **SWaT** (PA / Raw) | 0.8765 / 0.0360 | **0.9284** / 0.0222 | 0.9273 / 0.0226 | 0.9259 / 0.0270 | **0.9055** / 0.0273 | 0.9159 / **0.0820** |
| **Avg Rank (PA / Raw)** | 5.00 / 3.75 | **1.50** / 5.50 | 2.00 / 5.00 | 3.25 / 3.50 | **4.25 / 2.00** | 5.00 / **1.25** |

- **客观说明**：
  - **多变量分类**：`StateMTM-v2` 平均排名为 `3.50 / 6`（与 `SimMTM` 并列中游），在 `NATOPS` 与 `SelfRegulationSCP1` 上较 `v1` 有明显改善，但仍显著落后于官方协议的 `TS2Vec`（`1.50`），且在 61 通道 `Heartbeat` 上因拼接 `C·D` 维线性头过拟合而低于 `v1`。
  - **无监督异常检测**：`StateMTM-v2` 在 `PA-F1`（`4.25 / 6`）与 `ROC-AUC`（`4.50 / 6`）上仍明显落后于 `PatchTST`（`1.50`）、`ShuffleMTM`（`2.00`）与 `SimMTM`（`3.25`），整体处于偏弱水平（`Raw-F1` 虽相对其他 Transformer 基线有提升，但各方法绝对值均在 `0.01~0.10` 区间）。
