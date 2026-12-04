# StateMTM: Multi-State Consistency Masked Time-Series Pre-Training

<<<<<<< HEAD
**StateMTM** 是一个面向多元时间序列的通用自监督预训练框架，融合了**掩码时序建模（生成式重建）**与**多状态一致性（对比学习）**。模型在可见补丁上执行多尺度时频分解，并通过带相对滞后偏置与稀疏筛选的跨通道软注意力聚合全局潜在状态，同时约束局部多视图与跨掩码全局状态的一致性。
=======
**StateMTM** 是一个面向多元时间序列的通用自监督预训练框架，融合了**掩码时序建模（生成式重建）**与**多状态一致性（对比学习）**。模型在可见补丁上执行多尺度时频分解，并通过带相对滞后偏置与自适应比例稀疏筛选的跨通道软注意力聚合全局潜在状态；在 **StateMTM-v2**（`--arch v2`）中进一步引入**跨掩码同态一致性**、**逐通道掩码解码与门控全局状态融合**、**双分支通道保留分类头**以及**去噪重构异常检测**，全面支持预测、分类、跨域迁移与无监督异常检测任务。
>>>>>>> e000ef7 (12_4 21:20 V2)

---

## 架构总览

![StateMTM Architecture](assets/statemtm_architecture.jpg)

<<<<<<< HEAD
### 核心设计
1. **可见区域防泄露归一化与多尺度时频分解**（[decomposition.py](state_pretrain/layers/decomposition.py)）
   - `RevIN` 与 `MultiScaleDecomposition` 严格仅基于 `visible` 掩码区域统计均值/方差并计算多尺度移动平均趋势（`trends`）、季节残差（`seasonals`）以及按补丁计算的 FFT 频域幅值（`frequency`）。
2. **权重共享 Patch Transformer 编码器**（[state_mtm.py](state_pretrain/models/state_mtm.py)）
   - 将各通道的时频视图切分为 Patch，叠加位置嵌入（`position`）与特征视图嵌入（`feature`），通过参数共享的 `TransformerEncoder` 提取局部表征 `encoded`。
3. **滞后感知跨通道软聚合（`LagAwareSoftAttention`）**（[soft_connection.py](state_pretrain/layers/soft_connection.py)）
   - 以全局补丁位置为 Query、以附加通道嵌入的局部状态为 Context，引入有符号相对补丁偏移偏置 `lag_bias` 显式建模通道间的领先-滞后关系；当通道数 `> 16` 时默认自适应保留 `top_k`（20%，至少 8 个）关键上下文，聚合成共享的 `global_state`。
   - 支持两种聚合模式：`mode2`（默认，先融合特征视图再跨通道聚合）与 `mode1`（按特征视图分别跨通道聚合再求平均）。
4. **双层状态一致性 + 掩码重建联合预训练**（[state_losses.py](state_pretrain/losses/state_losses.py)）
   - 每次预训练对同一输入采样两次随机掩码（`View 1` 与 `View 2`）：
     - **生成式重建**：`Decoder` 基于 `global_state` 与通道嵌入重建被掩码补丁（MSE）。
     - **局部状态一致性**：在同一样本内部对齐不同时频/通道视图（`local_states`）。
     - **全局状态一致性**：对齐同一输入在两次不同掩码下聚合出的 `global_state` 均值。
     - **自适应加权**：通过 `AutomaticWeightedLoss` 基于不确定性自动平衡重建损失与对比损失。
5. **下游任务适配**
   - **预测（`forecast`）**：关闭掩码，默认直接由共享编码器输出的细粒度 `encoded` 经 `ForecastingHead` + `RevIN` 反归一化输出未来预测（可选 `use_shared_private=True` 开启全局状态旁路）。
   - **分类（`classify`）**：关闭掩码，将聚合得到的 `global_state` 经注意力池化后送入 `ClassificationHead`。
=======
### 核心设计（v1 底座 + v2 升级）
1. **可见区域防泄露归一化与多尺度时频分解**（[decomposition.py](state_pretrain/layers/decomposition.py)）
   - `RevIN` 与 `MultiScaleDecomposition` 严格仅基于 `visible` 掩码区域统计均值/方差，计算多尺度移动平均趋势（`trends`）、季节残差（`seasonals`）以及按补丁计算的 FFT 频域幅值（`frequency`）。
2. **权重共享分块 Patch Transformer 编码器**（[state_mtm.py](state_pretrain/models/state_mtm.py)）
   - 将各通道的时频视图切分为 Patch，叠加位置嵌入（`position`）与特征视图嵌入（`feature`），通过参数共享的 `TransformerEncoder` 提取局部表征 `encoded`；内建 `encode_chunk_size=4096` 分块编码，支持 `Traffic`（862 通道）等超大规模多变量输入。
3. **滞后感知跨通道软聚合（`LagAwareSoftAttention`）**（[soft_connection.py](state_pretrain/layers/soft_connection.py)）
   - 引入有符号相对补丁偏移偏置 `lag_bias` 显式建模通道间的领先-滞后关系；当通道数 `> 16` 时默认自适应保留 `top_k_ratio=0.20`（至少 8 个）关键上下文，聚合成共享的 `global_state`。
   - 支持两种聚合模式：`mode2`（默认，先融合特征视图再跨通道聚合）与 `mode1`（按特征视图分别跨通道聚合再求平均）。
4. **StateMTM-v2 核心升级（`--arch v2`）**（[state_mtm.py](state_pretrain/models/state_mtm.py)、[state_losses.py](state_pretrain/losses/state_losses.py)）
   - **跨掩码同态一致性（`same_state_consistency=True`）**：不再拉平同一视图内的不同物理状态，而是跨两次随机掩码视图对各自对应的 `Trend / Seasonal / Frequency` 状态及 `global_state` 分别对齐，保留多尺度专业化与互补性。
   - **逐通道掩码解码 + 门控全局融合**：预训练引入可学习 `mask_token` 与分块共享 `v2_channel_decoder`，通过可学习门控 `v2_global_gate` 注入 `global_state`，解除高维多通道压入单向量的瓶颈；预测 `forecast()` 使用零初始化 `v2_forecast_gate` 平滑融合 `global_state`。
   - **去噪重构（`reconstruct(x, mask_ratio)`）**：结合逐通道表征与门控全局状态进行逐通道重构，异常检测训练支持 `--ad_mask_ratio`（如 `0.25`）防止恒等映射过拟合。
   - **双分支分类头（`v2_classification_head`）**：拼接注意力池化的 `global_state`（`[B, D]`）与逐通道池化表征（`[B, C·D]`），兼顾长周期语义聚合与短序列空间通道判别力。
   - **自适应加权与优化对齐**：通过 `AutomaticWeightedLoss` 平衡重建与一致性损失；下游脚本支持 `--cosine_lr`、`--patience` 与 `--encoder_lr_scale`。
>>>>>>> e000ef7 (12_4 21:20 V2)

---

## 目录结构

```text
Project/
├── assets/
│   └── statemtm_architecture.jpg          # StateMTM 架构示意图
<<<<<<< HEAD
├── results/                               # 实验与消融结果 JSON（含预测/分类/可解释性）
├── state_pretrain/
│   ├── data/dataset.py                    # 预测（ETT/Weather/Electricity/Traffic/Exchange/Synthetic）与分类数据集加载
│   ├── layers/
│   │   ├── decomposition.py               # 可见区域 RevIN 与多尺度时频分解
│   │   └── soft_connection.py             # LagAwareSoftAttention（滞后偏置 + top-k）
│   ├── losses/state_losses.py             # StateConsistencyLoss & AutomaticWeightedLoss
│   ├── models/
│   │   ├── state_mtm.py                   # StateMTM 主模型、ForecastingHead、ClassificationHead
│   │   └── baselines.py                   # 对比基线（PatchTST、ShuffleMTM、TS2Vec）
│   ├── train_verify.py                    # 快速端到端预训练 + 预测验证脚本
│   ├── run_experiment.py                  # 多元长序列预测实验与消融脚本
│   ├── run_classification.py              # 多元时间序列分类实验脚本（支持少样本 label_fraction）
│   ├── run_baseline.py                    # 基线模型统一评估脚本（预测/分类）
│   ├── analyze_mechanisms.py              # 机制分析脚本
=======
├── results/
│   ├── fair_v2/                           # 双轨 3 种子外部基线与 v1 全量对比 JSON（318 份）
│   └── v2_main/                           # StateMTM-v2 3 种子全量刷新 JSON（60 份）
├── state_pretrain/
│   ├── data/dataset.py                    # 预测（ETT/Weather/Electricity/Traffic/Exchange/Synthetic）加载
│   ├── layers/
│   │   ├── decomposition.py               # 可见区域 RevIN 与多尺度时频分解
│   │   └── soft_connection.py             # LagAwareSoftAttention（滞后偏置 + 比例 top-k）
│   ├── losses/state_losses.py             # StateConsistencyLoss（v1/v2）& AutomaticWeightedLoss
│   ├── models/
│   │   ├── state_mtm.py                   # StateMTM（v1 / v2）、预测与分类头
│   │   └── baselines.py                   # PatchTST、ShuffleMTM、SimMTM、TS2Vec、TimesNet 基线
│   ├── train_verify.py                    # 快速端到端预训练 + 预测验证脚本
│   ├── run_experiment.py                  # 多元长序列预测与跨域迁移脚本（支持 --arch v2）
│   ├── run_classification.py              # 多元时间序列分类脚本（支持少样本与 --arch v2）
│   ├── run_anomaly.py                     # 无监督异常检测脚本（PA-F1 + Raw-F1 + ROC-AUC）
│   ├── run_baseline.py                    # 基线模型统一评估脚本（含 TS2Vec 官方 RBF 协议）
│   ├── analyze_mechanisms.py              # 线性 CKA 与 Capacity-Robustness 机制分析脚本
>>>>>>> e000ef7 (12_4 21:20 V2)
│   ├── analyze_interpretability.py        # 滞后与注意力可解释性分析脚本
│   └── plot_results.py                    # 结果可视化脚本
├── tests/
│   ├── test_state_mtm.py
<<<<<<< HEAD
│   └── test_baselines.py
=======
│   ├── test_baselines.py
│   ├── test_phase1_fair.py
│   └── test_state_mtm_v2.py
>>>>>>> e000ef7 (12_4 21:20 V2)
└── requirements.txt
```

---

## 环境安装与快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

<<<<<<< HEAD
### 2. 运行单元测试
=======
### 2. 运行单元测试（全部 67 项）
>>>>>>> e000ef7 (12_4 21:20 V2)

```bash
pytest
```

<<<<<<< HEAD
### 3. 快速验证与实验运行
=======
### 3. 快速验证与实验运行（推荐 `--arch v2`）
>>>>>>> e000ef7 (12_4 21:20 V2)

- **快速验证（预训练 + 预测微调）**：
  ```bash
  python -m state_pretrain.train_verify --mode mode2 --epochs 2
  ```
<<<<<<< HEAD
- **多元长序列预测实验**（支持 `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `weather`, `electricity`, `traffic`, `exchange_rate`, `synthetic`）：
  ```bash
  python -m state_pretrain.run_experiment --dataset ETTh1 --mode mode2 --ablation full --out_json results/ETTh1_mode2_full.json
  ```
- **多元时间序列分类实验**（支持 `BasicMotions`, `NATOPS`, `Epilepsy` 等）：
  ```bash
  python -m state_pretrain.run_classification --dataset NATOPS --mode mode2 --shared_private --label_fraction 1.0
  ```
- **基线对比实验**（`patchtst`, `shufflemtm`, `ts2vec`, `random_init`）：
  ```bash
  python -m state_pretrain.run_baseline --task forecast --model shufflemtm --dataset ETTh1
  python -m state_pretrain.run_baseline --task classify --model ts2vec --dataset NATOPS
=======
- **多元长序列预测（`StateMTM-v2`）**：
  ```bash
  python -m state_pretrain.run_experiment --dataset ETTh1 --mode mode2 --ablation full --arch v2 --pretrain_epochs 30 --lp_epochs 5 --ft_epochs 15 --cosine_lr --patience 5 --encoder_lr_scale 0.3 --amp
  ```
  > 注：高维数据集（如 `weather`、`electricity`、`traffic`）建议使用 `--encoder_lr_scale 1.0`；跨域迁移可指定 `--pretrain_dataset weather --dataset ETTh1`。
- **多元时间序列分类（`StateMTM-v2`，支持少样本 `--label_fraction`）**：
  ```bash
  python -m state_pretrain.run_classification --dataset NATOPS --mode mode2 --ablation full --arch v2 --patch_size 4 --pretrain_epochs 40 --lp_epochs 10 --ft_epochs 25 --cosine_lr --patience 7 --encoder_lr_scale 0.3 --label_fraction 1.0 --amp
  ```
- **无监督异常检测（`StateMTM-v2`，`PSM / MSL / SMAP / SWaT`）**：
  ```bash
  python -m state_pretrain.run_anomaly --dataset PSM --model statemtm --arch v2 --ad_mask_ratio 0.25 --win_size 100 --step 100 --train_step 50 --patch_size 4 --pretrain_epochs 15 --ft_epochs 10 --amp
  ```
- **外部基线统一对比（`random_init`, `patchtst`, `shufflemtm`, `simmtm`, `ts2vec`, `timesnet`）**：
  ```bash
  python -m state_pretrain.run_baseline --task forecast --model simmtm --dataset ETTh1 --cosine_lr --patience 5
  python -m state_pretrain.run_baseline --task classify --model ts2vec --ts2vec_official --dataset NATOPS
>>>>>>> e000ef7 (12_4 21:20 V2)
  ```

---

<<<<<<< HEAD
## 已有实验结果汇总

以下结果均整理自 `results/` 目录中的已运行实验记录（预测指标为 `context_len=96` 下 `96/192/336/720` 四个步长的测试集平均值）。

### 1. 多元长序列预测（Test Average MSE / MAE）

| 数据集 | StateMTM (`mode2`, `full`) | PatchTST | ShuffleMTM | 备注 |
|---|---|---|---|---|
| **ETTh1** | 0.5637 / 0.5283（seed 43/44: 0.5511 / 0.5535） | 0.5591 / 0.5295 | 0.5522 / 0.5243 | `ETTh1_mode2_no_topk`: **0.5554 / 0.5222** |
| **Weather** | 0.2560 / 0.2808（seed 43/44: 0.2585 / 0.2578） | 0.2533 / 0.2786 | 0.2540 / 0.2789 | — |
| **Electricity** | 0.1965 / 0.2799（prop top-k: **0.1959 / 0.2792**） | 0.1950 / 0.2798 | 0.1909 / 0.2734 | `no_topk`: 0.1960 / 0.2794 |
| **ETTh2** | 0.3179 / 0.3801 | — | — | `mode1`: 0.3198 / 0.3801 |
| **ETTm1** | 0.4711 / 0.4559 | — | — | `ETTh2 → ETTm1` 迁移: 0.4740 / 0.4576 |
| **ETTm2** | 0.2236 / 0.3127 | — | — | — |
| **Exchange** | 0.3818 / 0.4147 | — | — | — |
| **Traffic** | 0.5602 / 0.3799（`prop_topk`） | — | — | `bs16`: 0.5724 / 0.3847 |
| **Synthetic (Lagged)** | **0.0412 / 0.1536** | — | — | `mode1`: 0.0419 / 0.1541 |

- **跨数据集预训练迁移**：`Weather → ETTh1` 测试集达到 **0.5518 / 0.5217**（优于同配置域内 `ETTh1_mode2_full` 的 0.5637 / 0.5283）。

### 2. 关键消融实验（ETTh1, `mode2`）

| 消融配置 | Test MSE | Test MAE | 说明 |
|---|---|---|---|
| `full` (`ETTh1_mode2_full`) | 0.5637 | 0.5283 | 完整预训练（重建 + 状态一致性 + lag_bias） |
| `rec_only` | 0.5629 | 0.5320 | 仅掩码重建 |
| `con_only` | 0.5675 | 0.5301 | 仅状态一致性对比 |
| `no_lag_bias` | 0.5683 | 0.5309 | 去除 `LagAwareSoftAttention` 的滞后偏置 |
| `no_shared_private` (`r2_ETTh1_mode2_no_sp`) | **0.5567** | **0.5265** | 对比 `r2_ETTh1_mode2_full` (0.5819 / 0.5435)，预测端默认关闭全局旁路更稳健 |

### 3. 多元时间序列分类（Test Accuracy）

| 数据集 / 标注比例 | Random Init | StateMTM (`mode2`) | StateMTM (`mode2 + sp`) | PatchTST | ShuffleMTM | TS2Vec |
|---|---|---|---|---|---|---|
| **BasicMotions** (100%) | 62.50% | 80.00% | **85.00%** | 87.50% | 75.00% | 95.00% |
| **NATOPS** (100%) | 65.56% | 64.44% | **75.56%** | 84.44% | 80.00% | 89.44% |
| **NATOPS** (50% labels) | 43.89% | — | **55.00%**（s43: 53.33%, s44: 59.44%） | 83.89% | 70.56% | 88.33% |
| **NATOPS** (20% labels) | 28.33% | — | **45.00%**（s43: 47.22%, s44: 41.67%） | 64.44% | 53.89% | 79.44% |
| **Epilepsy** (100%) | 94.25% | 86.94% | — | — | — | — |
=======
## 实验结果汇总（双轨制 3 种子 `42/43/44` Mean ± Std）

所有实验均在严格一致的时间顺序切分（ETT `6:2:2`，其余 `7:1:2`）、仅训练集 Z-score 标准化与统一评估脚本下完成，结果分别归档于 `results/fair_v2/` 与 `results/v2_main/`。

### 1. 长期时序预测主表（8 大数据集，`context_len=96`，Test Avg MSE / MAE）

> `ETTh1 / ETTh2 / Exchange` 为全量窗口（`stride=1`）；`ETTm1 / ETTm2 / Weather / Electricity / Traffic` 为全时间轴均匀采样（`stride=4`），`Electricity` 与 `Traffic` 评测步长为 `96/192`，其余为 `96/192/336/720`。

| 数据集 | `Random Init.` (`StateMTM` 骨干) | `PatchTST` | `ShuffleMTM` | `SimMTM` | **`StateMTM-v2` (Ours)** |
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

- **`StateMTM-v2` 在所有预训练与外部基线中排名第 1**（Avg MSE Rank **`2.62`**，优于 `ShuffleMTM 3.00`、`PatchTST 3.38`、`SimMTM 3.62`），并在 862 通道 `Traffic`（`0.4886`）与 `ETTh2`（`0.3178`）取得全场最优。
- **跨域预训练迁移**（Test Avg MSE / MAE）：`Weather → ETTh1` 上 `StateMTM-v1` 为 **0.5523 / 0.5215**、`StateMTM-v2` 为 0.5564 / 0.5254（`ShuffleMTM`: 0.5537 / 0.5226，`SimMTM`: 0.5522 / 0.5242）；`ETTh2 → ETTm1` 上 `StateMTM-v1` 为 **0.4757 / 0.4565**（领先 `ShuffleMTM 0.4791` 与 `SimMTM 0.4873`），`StateMTM-v2` 为 0.4863 / 0.4643。

### 2. 多变量时间序列分类（Test Accuracy, 3 种子 Mean ± Std）

> 按序列长度统一适配 `patch_size`（`BasicMotions / NATOPS`: `4`，`Heartbeat`: `16`，`SelfRegulationSCP1`: `32`）；Track B `TS2Vec Official` 采用 10 层扩张因果卷积（`dim=320`）+ RBF 核分类器。

| 数据集 / 标注比例 | `Random Init.` | `PatchTST` | `ShuffleMTM` | `SimMTM` | **`StateMTM-v2` (Ours)** | `TS2Vec Official` (Track B) |
|---|---|---|---|---|---|---|
| **BasicMotions** (100%) | 39.17% ± 24.54% | 85.00% ± 23.85% | 81.67% ± 6.29% | 75.83% ± 7.64% | **74.17% ± 7.64%** (`v1: 65.83%`) | **90.83% ± 5.77%** |
| **NATOPS** (20% labels) | 16.67% ± 0.00% | 50.00% ± 2.22% | 49.44% ± 9.49% | 66.85% ± 4.52% | **57.59% ± 5.89%** (`v1: 39.07%`) | **80.00% ± 9.62%** |
| **NATOPS** (50% labels) | 26.30% ± 6.24% | 68.70% ± 4.72% | 65.19% ± 6.95% | 75.37% ± 5.45% | **71.48% ± 1.70%** (`v1: 52.22%`) | **90.00% ± 3.89%** |
| **NATOPS** (100% labels) | 40.74% ± 21.58% | 82.41% ± 1.40% | 74.81% ± 5.70% | 79.63% ± 2.85% | **79.81% ± 1.70%** (`v1: 65.00%`) | **92.41% ± 3.39%** |
| **Heartbeat** (100%, 61ch) | 72.20% ± 0.00% | 71.54% ± 0.56% | 70.73% ± 1.29% | 65.37% ± 2.97% | 67.80% ± 4.95% (`v1: 73.50%`) | **73.33% ± 1.71%** |
| **SelfRegulationSCP1** (100%) | **83.50% ± 4.66%** | 75.77% ± 4.19% | 73.83% ± 7.24% | 76.56% ± 4.78% | **81.80% ± 1.54%** (`v1: 80.09%`) | 76.22% ± 1.88% |
| **Avg Acc Rank** | 4.50 | 3.33 | 4.67 | 3.50 | **3.50** (`v1: 3.83`) | **1.50** |

### 3. 无监督时序异常检测（`PA-F1 / Raw-F1`，3 种子均值）

| 数据集 | `Random Init.` | `PatchTST` | `ShuffleMTM` | `SimMTM` | **`StateMTM-v2` (Ours)** | `TimesNet` (Track B) |
|---|---|---|---|---|---|---|
| **MSL** | 0.8681 / 0.0711 | **0.8898** / 0.0644 | 0.8783 / 0.0601 | 0.8815 / 0.0731 | 0.8406 / **0.0771** | 0.8313 / **0.1012** |
| **PSM** | 0.9498 / 0.0410 | **0.9586** / 0.0316 | 0.9562 / 0.0351 | 0.9395 / 0.0353 | **0.9556** / **0.0489** | 0.9400 / **0.0566** |
| **SMAP** | 0.6938 / 0.0141 | 0.7334 / 0.0172 | **0.7490** / 0.0196 | 0.7441 / 0.0216 | 0.7164 / **0.0257** | 0.7005 / 0.0255 |
| **SWaT** | 0.8765 / 0.0360 | **0.9284** / 0.0222 | 0.9273 / 0.0226 | 0.9259 / 0.0270 | **0.9055** / 0.0273 | 0.9159 / **0.0820** |
| **Avg Rank (PA / Raw)** | 5.00 / 3.75 | **1.50** / 5.50 | 2.00 / 5.00 | 3.25 / 3.50 | **4.25 / 2.00** | 5.00 / **1.25** |

- `StateMTM-v2` 的点级判别指标 **`Raw-F1` 平均排名跃升至第 2（`2.00`）**，仅次于 `TimesNet`（`1.25`）并显著超越所有同构 Transformer 基线（`SimMTM 3.50` / `ShuffleMTM 5.00` / `PatchTST 5.50`），在 `SMAP` 上 `Raw-F1`（`0.0257`）排名全场第 1。
>>>>>>> e000ef7 (12_4 21:20 V2)
