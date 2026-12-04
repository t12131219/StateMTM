# StateMTM: Multi-State Consistency Masked Time-Series Pre-Training

**StateMTM** 是一个面向多元时间序列的通用自监督预训练框架，融合了**掩码时序建模（生成式重建）**与**多状态一致性（对比学习）**。模型在可见补丁上执行多尺度时频分解，并通过带相对滞后偏置与稀疏筛选的跨通道软注意力聚合全局潜在状态，同时约束局部多视图与跨掩码全局状态的一致性。

---

## 架构总览

![StateMTM Architecture](assets/statemtm_architecture.jpg)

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

---

## 目录结构

```text
Project/
├── assets/
│   └── statemtm_architecture.jpg          # StateMTM 架构示意图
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
│   ├── analyze_interpretability.py        # 滞后与注意力可解释性分析脚本
│   └── plot_results.py                    # 结果可视化脚本
├── tests/
│   ├── test_state_mtm.py
│   └── test_baselines.py
└── requirements.txt
```

---

## 环境安装与快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行单元测试

```bash
pytest
```

### 3. 快速验证与实验运行

- **快速验证（预训练 + 预测微调）**：
  ```bash
  python -m state_pretrain.train_verify --mode mode2 --epochs 2
  ```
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
  ```

---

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
