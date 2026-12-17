<div align="center">

# QuoTA: Pre-Retrieval Quota Allocation for Multi-Stage Recommendation via Differentiable Union-Coverage Learning

**面向多阶段推荐的调用前配额分配：基于可微联合覆盖学习的方法**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#4-quick-start--reproduction)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](#4-quick-start--reproduction)
[![Params: 30,043](https://img.shields.io/badge/Planner%20Params-30%2C043-10B981)](#1-overview)
[![Latency: <1 ms/req](https://img.shields.io/badge/CPU%20Latency-%3C1%20ms%2Freq-0EA5E9)](#4-quick-start--reproduction)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)

[**English**](#english) | [**简体中文**](#简体中文)

</div>

---

<a id="english"></a>

## English

### 1. Overview

In multi-stage recommender systems, retrieval resource allocation can be moved **prior to retrieval execution**. **`QuoTA`** (**Quo**ta Allocation via **T**ool-Conditioned **T**emporal **A**ttention) is a lightweight pre-retrieval planning framework (**30,043 parameters**, **<1 ms/req** CPU inference) that allocates exact integer quotas ($\sum_{m=1}^{M} q_{u,m} = B$) across a heterogeneous 9-channel retrieval pool *solely from pre-retrieval user history*, and coordinates with downstream ranking to achieve a superior trade-off among candidate coverage, final recommendation quality, and computational cost.

<p align="center">
  <img src="figures/Fig1_Cascade_PreCall_Overview.png" width="96%" alt="Pre-Retrieval Planning vs. Full Fan-Out Cascade Overview"/>
</p>

**Core Mechanisms:**

- **Zero-Anchored Differentiable Union-OR Objective ($\mathcal{L}_{\text{OR}}$)**: Directly optimizes the smooth expected set-union hit probability $1 - \prod_{m}(1 - \hat{p}_{u,m}(B \cdot s_{u,m}))$ using zero-anchored, prefix-monotonic hit curves—capturing cross-channel complementarity end-to-end without single-channel supervision bias, high-variance policy gradients, or auxiliary KL anchoring.
- **Dual-Stream Tool-Conditioned Temporal Attention (`M0+` + `TA`)**: Combines a 28-dimensional pre-retrieval user state summary (`M0+`) with 9 learnable tool prototypes (`d = 32`) that attend selectively over each user's recent interaction sequence (`L = 50`), guarded by a negatively initialized residual gate (`b_g = -2.5`, initial `g ≈ 0.076`) for safe fallback on sparse histories.
- **Budget-Conserving Rounding, Parameter-Free Quota-Weighted RRF, and Elastic Budget Control**: Converts predicted shares into exact budget-conserving integer quotas via largest-remainder rounding, reuses quotas downstream via parameter-free $\log(1 + q_{u,m})$ Reciprocal Rank Fusion (`k = 60`), and supports **zero-retraining inference-time budget scaling** ($B \in \{600, 900, 1800, 2700, 3600\}$) for downstream pre-ranking cascades.

<p align="center">
  <img src="figures/Fig2_QuoTA_Architecture.png" width="96%" alt="QuoTA Planner Architecture"/>
</p>

---

### 2. Main Experimental Results

#### (1) Single-Stage Blind Test (`B = 200`, `S9` 9-Channel Pool, `official_test`, `N = 2,000`)

| Dataset | Metric | `Uniform` | `SingleBest` | `CEM` | `REINFORCE-TA` | `MoE-KL-TA` | `NeuralUCB-TA` | **`QuoTA` (3-Seed Mean / Ens)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon Movies & TV** | `Recall@200` | 14.55% | 18.10% | 19.55% | 21.12% | 21.35% | 22.15% | **22.37% / 22.65%** |
| **Amazon Movies & TV** | `NDCG@10` | 0.01823 | 0.03619 | 0.03696 | 0.04574 | 0.03183 | 0.04728 | **0.05046 / 0.05064** |
| **Amazon Books** | `Recall@200` | 13.15% | 12.40% | 16.00% | 15.95% | 15.87% | 15.87% | **17.47% / 17.45%** |
| **Amazon Books** | `NDCG@10` | 0.01949 | 0.01224 | 0.02457 | 0.02482 | 0.02840 | 0.02642 | **0.02632 / 0.02763** |
| **Yelp** | `Recall@200` | 7.75% | 9.05% | 9.15% | 8.98% | 9.55% | 10.12% | **9.58% / 9.65%** |
| **Yelp** | `NDCG@10` | 0.00599 | 0.00449 | 0.00940 | 0.00885 | 0.00865 | 0.00872 | **0.00854 / 0.00982** |
| **Yelp (`B = 2,700`*)** | `Recall@200` / `NDCG@10` | — | — | — | — | — | — | **10.25% / 10.30%** \| **0.00735 / 0.00701** |

*\*Zero-retraining inference-time elastic budget decoding (`B = 2,700`) using the exact same `B = 200` locked Yelp planner weights, automatically relaxing pruning under severe domain sparsity.*

#### (2) Downstream Pre-Ranking Cascade (`PostRanker`, 3,265 Params, `valid`, `N = 2,000`)

| Dataset | Setting | Final `Recall@200` | Candidate Load vs. `Uniform 3,600` | Active Tools (`K_act`) | End-to-End Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Amazon Movies & TV** | `Uniform (B = 3,600)` | 23.90% | 100.0% (baseline) | 9.00 | 5.76 ms |
| **Amazon Movies & TV** | **`QuoTA (B = 600)`** | **24.93% (+1.03 pp)** | **-80.1%** | **4.25** | **1.47 ms (`3.9×` faster)** |
| **Amazon Books** | `Uniform (B = 3,600)` | 14.30% | 100.0% (baseline) | 9.00 | 5.57 ms |
| **Amazon Books** | **`QuoTA (B = 600)`** | **16.93% (+2.63 pp)** | **-79.6%** | **5.13** | **1.50 ms (`3.7×` faster)** |
| **Yelp** | `Uniform (B = 3,600)` | 14.70% | 100.0% (baseline) | 9.00 | 5.30 ms |
| **Yelp** | **`QuoTA (B = 2,700 / 3,600)`** | **14.78% / 15.50% (+0.80 pp)** | **-23.8% / 0.0%** | **8.98 / 9.00** | **4.08 ms / 5.29 ms** |

<p align="center">
  <img src="figures/Fig5_Cascade_System_2x3.png" width="96%" alt="Cross-Budget Pre-Ranking Cascade System Metrics"/>
</p>

---

### 3. Repository Structure

```text
QuoTA/
├── models.py                    # [Model] QuoTA (SeqToolAttnRouter), ablations, Union-OR loss, rounding & RRF kernel
├── nine_tools.py                # [9 Tools] Frozen 9-channel recall pool (ItemCF, BPR-MF, SASRec, Pop, Semantic)
├── validate_tools.py            # [Tool Validation] Fit & validate all 9 recall tools (catalog/dedup/prefix invariants)
├── train.py                     # [Training] Train QuoTA planner with zero-anchored Union-OR loss & early stopping
├── evaluate.py                  # [Evaluation] Verify all 9 locked checkpoints, benchmark CPU latency & blind test
├── evaluate_cascade.py          # [Cascade] 3,265-param PostRanker & zero-retraining elastic budget sweep (B=600..3600)
├── configs/
│   └── nine_tool_check.json     # Strict chronological cutoff & 9-tool hyperparameters
├── checkpoints/                 # Locked 3-seed QuoTA weights (.pt), *_norm.npz & sha256_manifest.json (Movies/Books/Yelp)
├── figures/                     # Publication figures (Overview, Architecture, Cascade System Metrics)
├── requirements.txt             # Minimal Python dependencies
└── LICENSE                      # MIT License
```

---

### 4. Quick Start & Reproduction

```bash
pip install -r requirements.txt

# 1. Out-of-the-box verification (no external dataset required, runs in <10s):
python validate_tools.py --smoke_test          # Verify all 9 recall tools & strict causal filtering
python train.py --smoke_test                   # Verify QuoTA (30,043 params) training & gradient flow
python evaluate.py --verify_checkpoints        # Verify SHA-256 of all 9 locked checkpoints & CPU latency
python evaluate_cascade.py --smoke_test        # Verify PostRanker (3,265 params) & elastic budget scaling (B=600..3600)

# 2. Full pipeline with public datasets:
#    - Amazon Reviews 2023 (Movies & TV, Books): https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
#    - Yelp Open Dataset: https://www.yelp.com/dataset
#    Place raw dataset files under dataset/, then run:
python validate_tools.py --stage all --config configs/nine_tool_check.json
python train.py --data_dir data_packs/movies --out_dir checkpoints/custom_quota --arch quota
python evaluate.py --data_dir data_packs/movies --split test --checkpoints "checkpoints/movies_quota_s9_seed*.pt" --norm_path checkpoints/movies_norm.npz
```

---

### 5. Citation

If you find `QuoTA` useful in your research, please consider citing:

```bibtex
@article{quota2026,
  title   = {Pre-Retrieval Quota Allocation for Multi-Stage Recommendation via Differentiable Union-Coverage Learning},
  author  = {Anonymous Authors},
  journal = {Submitted to Knowledge-Based Systems},
  year    = {2026}
}
```

---

### 6. License

This repository is released under the [MIT License](LICENSE).

---

<a id="简体中文"></a>

## 简体中文

### 1. 项目简介

在多阶段推荐系统中，召回资源分配可以前移至**检索执行之前**。**`QuoTA`**（**Quo**ta Allocation via **T**ool-Conditioned **T**emporal **A**ttention，基于工具条件时间注意力的调用前配额规划框架）是一个轻量级调用前规划器（仅 **30,043 个参数**、CPU 推理延迟 **<1 ms/req**），能够*仅依据用户历史*在 9 路异构召回工具池上完成精确的整数配额分配（$\sum_{m=1}^{M} q_{u,m} = B$），并与下游排序协同，在候选覆盖、最终推荐质量与计算开销之间取得更优权衡。

<p align="center">
  <img src="figures/Fig1_Cascade_PreCall_Overview.png" width="96%" alt="调用前规划与全扇出多阶段级联对比总览"/>
</p>

**核心机制：**

- **零锚定可微联合覆盖代理损失（$\mathcal{L}_{\text{OR}}$）**：基于零锚定、前缀单调的通道命中概率曲线，直接端到端优化多通道集合并集期望覆盖概率 $1 - \prod_{m}(1 - \hat{p}_{u,m}(B \cdot s_{u,m}))$，无需单通道硬标签监督、高方差策略梯度或额外 KL 锚定项即可刻画跨通道互补性。
- **双流工具条件时间注意力架构（`M0+` + `TA`）**：融合 28 维调用前用户状态摘要（`M0+`）与 9 个可学习工具原型（`d = 32`）对用户最近 `L = 50` 条历史交互的细粒度交叉注意力，并引入负初值门控残差机制（`b_g = -2.5`，初始门控 `g ≈ 0.076`）以保障稀疏历史用户的稳健回退。
- **保预算取整、零参数配额加权 RRF 与弹性预算调节**：通过最大余数法将连续份额精确转换为保预算整数配额，在下游通过零参数 $\log(1 + q_{u,m})$ 倒数排名融合（`k = 60`）复用配额信号，并支持面向下游粗排级联的**免重训推理期弹性预算缩放**（$B \in \{600, 900, 1800, 2700, 3600\}$）。

<p align="center">
  <img src="figures/Fig2_QuoTA_Architecture.png" width="96%" alt="QuoTA 规划器网络架构"/>
</p>

---

### 2. 核心实验结果

#### （1）单阶段盲测结果（`B = 200`，`S9` 九通道工具池，`official_test`，`N = 2,000`）

| 数据集 | 指标 | `Uniform` | `SingleBest` | `CEM` | `REINFORCE-TA` | `MoE-KL-TA` | `NeuralUCB-TA` | **`QuoTA`（三随机种子均值 / 集成）** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon Movies & TV** | `Recall@200` | 14.55% | 18.10% | 19.55% | 21.12% | 21.35% | 22.15% | **22.37% / 22.65%** |
| **Amazon Movies & TV** | `NDCG@10` | 0.01823 | 0.03619 | 0.03696 | 0.04574 | 0.03183 | 0.04728 | **0.05046 / 0.05064** |
| **Amazon Books** | `Recall@200` | 13.15% | 12.40% | 16.00% | 15.95% | 15.87% | 15.87% | **17.47% / 17.45%** |
| **Amazon Books** | `NDCG@10` | 0.01949 | 0.01224 | 0.02457 | 0.02482 | 0.02840 | 0.02642 | **0.02632 / 0.02763** |
| **Yelp** | `Recall@200` | 7.75% | 9.05% | 9.15% | 8.98% | 9.55% | 10.12% | **9.58% / 9.65%** |
| **Yelp** | `NDCG@10` | 0.00599 | 0.00449 | 0.00940 | 0.00885 | 0.00865 | 0.00872 | **0.00854 / 0.00982** |
| **Yelp（`B = 2,700`*）** | `Recall@200` / `NDCG@10` | — | — | — | — | — | — | **10.25% / 10.30%** \| **0.00735 / 0.00701** |

*\*使用与 `B = 200` 完全相同的锁定 Yelp 规划器权重，仅在推理期免重训调大预算解码至 `B = 2,700`，在跨域极端稀疏场景下自动放宽通道剪枝。*

#### （2）下游粗排级联结果（`PostRanker`，3,265 参数，`valid`，`N = 2,000`）

| 数据集 | 配置 | 最终 `Recall@200` | 候选池负载（对比 `Uniform 3,600`） | 激活工具数（`K_act`） | 端到端延迟 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Amazon Movies & TV** | `Uniform (B = 3,600)` | 23.90% | 100.0%（基线） | 9.00 | 5.76 ms |
| **Amazon Movies & TV** | **`QuoTA (B = 600)`** | **24.93% (+1.03 pp)** | **-80.1%** | **4.25** | **1.47 ms（提速 `3.9×`）** |
| **Amazon Books** | `Uniform (B = 3,600)` | 14.30% | 100.0%（基线） | 9.00 | 5.57 ms |
| **Amazon Books** | **`QuoTA (B = 600)`** | **16.93% (+2.63 pp)** | **-79.6%** | **5.13** | **1.50 ms（提速 `3.7×`）** |
| **Yelp** | `Uniform (B = 3,600)` | 14.70% | 100.0%（基线） | 9.00 | 5.30 ms |
| **Yelp** | **`QuoTA (B = 2,700 / 3,600)`** | **14.78% / 15.50% (+0.80 pp)** | **-23.8% / 0.0%** | **8.98 / 9.00** | **4.08 ms / 5.29 ms** |

<p align="center">
  <img src="figures/Fig5_Cascade_System_2x3.png" width="96%" alt="跨预算下游粗排级联系统指标对比"/>
</p>

---

### 3. 仓库结构

```text
QuoTA/
├── models.py                    # [模型定义] QuoTA（SeqToolAttnRouter）、消融变体、联合覆盖损失、取整与 RRF 核
├── nine_tools.py                # [9 路召回工具] 冻结的 9 通道异构召回池（ItemCF、BPR-MF、SASRec、流行度、语义检索）
├── validate_tools.py            # [工具验证] 9 工具预训练与目录/去重/前缀一致性防泄漏校验
├── train.py                     # [训练脚本] 基于零锚定联合覆盖损失训练 QuoTA 规划器并支持早停
├── evaluate.py                  # [评测脚本] 校验全部 9 个锁定权重 SHA-256 指纹、CPU 延迟基准与盲测评估
├── evaluate_cascade.py          # [级联评测] 3,265 参数 PostRanker 粗排与免重训弹性预算扫描（B=600..3600）
├── configs/
│   └── nine_tool_check.json     # 严格时序切分点与 9 工具超参数配置
├── checkpoints/                 # Movies / Books / Yelp 三数据集共 9 个锁定权重（.pt）、*_norm.npz 与 sha256_manifest.json
├── figures/                     # 论文核心图表（总览图、网络架构图、粗排级联系统指标图）
├── requirements.txt             # 最小 Python 依赖列表
└── LICENSE                      # MIT 开源协议
```

---

### 4. 快速上手与复现

```bash
pip install -r requirements.txt

# 1. 免数据集一键自检（克隆仓库后立即可跑，耗时约 10 秒）：
python validate_tools.py --smoke_test          # 验证 9 路召回工具及严格防泄漏过滤协议
python train.py --smoke_test                   # 验证 QuoTA（30,043 参数）训练与梯度反传
python evaluate.py --verify_checkpoints        # 校验全部 9 个锁定权重的 SHA-256 指纹与 CPU 延迟
python evaluate_cascade.py --smoke_test        # 验证 PostRanker（3,265 参数）与弹性预算缩放（B=600..3600）

# 2. 公开数据集全量训练与评测：
#    - Amazon Reviews 2023（Movies & TV、Books）：https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
#    - Yelp Open Dataset：https://www.yelp.com/dataset
#    将原始数据放入 dataset/ 目录后执行：
python validate_tools.py --stage all --config configs/nine_tool_check.json
python train.py --data_dir data_packs/movies --out_dir checkpoints/custom_quota --arch quota
python evaluate.py --data_dir data_packs/movies --split test --checkpoints "checkpoints/movies_quota_s9_seed*.pt" --norm_path checkpoints/movies_norm.npz
```

---

### 5. 引用

如果本项目对您的研究有所帮助，欢迎引用：

```bibtex
@article{quota2026,
  title   = {Pre-Retrieval Quota Allocation for Multi-Stage Recommendation via Differentiable Union-Coverage Learning},
  author  = {Anonymous Authors},
  journal = {Submitted to Knowledge-Based Systems},
  year    = {2026}
}
```

---

### 6. 开源协议

本仓库基于 [MIT License](LICENSE) 开源。
