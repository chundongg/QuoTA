<div align="center">

# QuoTA: Pre-Call Quota Allocation via Tool-Conditioned Temporal Attention and Decoupled Fusion for Multi-Channel Recommendation Retrieval

**基于工具条件时间注意力与解耦融合的多路推荐检索预调用配额规划框架**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#3-quick-start--快速上手)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](#3-quick-start--快速上手)
[![Params: 30K](https://img.shields.io/badge/Planner%20Params-30%2C043-10B981)](#1-overview--项目简介)
[![Latency: ~1ms](https://img.shields.io/badge/CPU%20Latency-~1%20ms%2Freq-0EA5E9)](#3-quick-start--快速上手)

[**English**](#english) | [**简体中文**](#简体中文)

</div>

---

<p align="center">
  <img src="figures/Fig1_QuoTA_Architecture.png" width="94%" alt="QuoTA Architecture"/>
</p>

---

<a id="english"></a>

## English

### 1. Overview

**`QuoTA`** (**Quo**ta Allocation via **T**ool-Conditioned **T**emporal **A**ttention) solves **pre-call integer quota allocation** ($\sum_{m=1}^{M} q_{u,m} = B$, $B=200$) across a heterogeneous 9-channel recommendation retrieval pool *before* issuing truncated `Top-q` candidate queries:

- **Anchored Differentiable Union-OR Surrogate**: Smooth expected set-union hit objective regularized by symmetric KL anchoring (`λ_anchor = 0.05`) toward static validation priors.
- **Tool-Conditioned Temporal Attention & Safe Gated Residual**: 9 learnable tool prototypes (`d = 32`) attend selectively over each user's recent interaction sequence (`L = 20`), guarded by a negatively initialized residual gate (`b_gate = -2.5`, initial `g ≈ 0.076`) for safe fallback on sparse histories.
- **Largest-Remainder Rounding & Zero-Parameter Quota-Weighted RRF**: Exact budget-conserving integer conversion coupled with parameter-free `log1p(q)` Reciprocal Rank Fusion (`k = 60`).

| Benchmark (`B = 200`, `S9` Blind Test) | `Uniform` | `SingleBest` | `CEM` | `REINFORCE-TA` | `NeuralUCB-TA` | **`QuoTA` (Seed Mean / Ens)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon Movies & TV** (`Recall@200`) | 14.55% | 18.10% | 19.55% | 21.12% | 22.15% | **22.37% / 22.65%** |
| **Amazon Movies & TV** (`NDCG@10`) | 0.01823 | 0.03619 | 0.03696 | 0.04574 | 0.04728 | **0.05046 / 0.05064** |
| **Amazon Books** (`Recall@200`) | 13.15% | 12.40% | 16.00% | 15.95% | 15.87% | **17.47% / 17.45%** |
| **Amazon Books** (`NDCG@10`) | 0.01949 | 0.01224 | 0.02457 | 0.02482 | 0.02642 | **0.02632 / 0.02763** |

---

### 2. Minimal Repository Structure

```text
QuoTA/
├── models.py                    # [Model] QuoTA (SeqToolAttnRouter), ablations, Union-OR loss, rounding & RRF kernel
├── nine_tools.py                # [9 Tools] Frozen 9-channel recall pool (ItemCF, BPR-MF, SASRec, Pop, Semantic)
├── validate_tools.py            # [Tool Validation] Fit & validate all 9 recall tools (catalog/dedup/prefix invariants)
├── train.py                     # [Training] Train QuoTA planner with Anchored Union-OR loss & early stopping
├── evaluate.py                  # [Evaluation] Verify locked checkpoints, benchmark latency, & run blind test evaluation
├── configs/
│   └── nine_tool_check.json     # Strict chronological cutoff & 9-tool hyperparameters
├── checkpoints/                 # Locked 3-seed QuoTA checkpoints (.pt) & normalization stats for Movies & Books
└── figures/
    └── Fig1_QuoTA_Architecture.png
```

---

### 3. Quick Start

```bash
pip install -r requirements.txt

# 1. Out-of-the-box verification (no external dataset required, runs in <10s):
python validate_tools.py --smoke_test          # Verify all 9 recall tools & strict causal filtering
python train.py --smoke_test                   # Verify QuoTA (30,043 params) training & gradient flow
python evaluate.py --verify_checkpoints        # Verify SHA-256 of all 6 locked checkpoints & CPU latency

# 2. Full pipeline with Amazon Reviews 2023 (place raw CSV & metadata in dataset/):
python validate_tools.py --stage all --config configs/nine_tool_check.json
python train.py --data_dir data_packs/movies --out_dir checkpoints/custom_quota --arch quota
python evaluate.py --data_dir data_packs/movies --split test --checkpoints "checkpoints/movies_quota_s9_seed*.pt" --norm_path checkpoints/movies_norm.npz
```

---

<a id="简体中文"></a>

## 简体中文

### 1. 项目简介

本仓库开源 **`QuoTA`（基于工具条件时间注意力与解耦融合的多路推荐检索预调用配额规划框架）** 的最精简核心代码与锁定权重。针对多通道异构召回场景（预算 $B=200$），`QuoTA` 仅用 **30,043 个参数** 与 **~1 ms/req** 的 CPU 推理开销，在向底层 9 路召回工具发起截断查询前完成用户级动态整数配额分配。

### 2. 核心文件说明（仅保留 5 个核心脚本）

| 文件 / 目录 | 模块定位 | 功能说明 |
| :--- | :--- | :--- |
| `models.py` | **模型定义** | `QuoTA`（`SeqToolAttnRouter`）及消融变体（`Stat` / `Mean` / `GlobalAttn`）、锚定并集代理损失、最大余数保预算取整、`Quota-Weighted RRF` 评测核 |
| `nine_tools.py` | **9 路召回工具** | 严格拟合于时序切分点前的 9 路异构召回池（`ItemCF` 长短期、`BPR-MF`、`SASRec`、全局/近期/类目流行度、长短期语义向量检索） |
| `validate_tools.py` | **工具验证脚本** | 9 工具预训练、文本编码，以及目录边界掩码、已交互过滤、去重和 `Top-200/600` 前缀一致性验证 |
| `train.py` | **规划器训练脚本** | 基于锚定可微并集代理损失训练 `QuoTA` 规划器，支持验证集 `Recall@200` 早停与最优权重保存 |
| `evaluate.py` | **规划器验证脚本** | 加载锁定 `.pt` 权重验证 SHA-256 完整性、评测 `Recall@200` / `NDCG@200`、配对 Bootstrap 置信区间及 CPU 延迟 |
| `checkpoints/` | **锁定模型权重** | 论文盲测锁定的 Movies & TV 与 Books 三随机种子 `QuoTA` 权重（共约 `750 KB`）及特征归一化参数 |

![图 3：双数据集 S9 一次性盲测集配对 95% 置信区间森林图](figures/Fig3_Blind_Test_Forest_CI.png)

### 3. 快速上手与复现

1. **免数据集一键自检（克隆仓库后立即可跑，耗时约 5 秒）**：
   ```bash
   pip install -r requirements.txt
   python validate_tools.py --smoke_test       # 验证 9 路召回工具及防泄漏协议
   python train.py --smoke_test                # 验证 QuoTA 训练、反向传播与 30,043 参数规模
   python evaluate.py --verify_checkpoints     # 校验 6 个锁定权重的 SHA-256 指纹、严格加载与 CPU 延迟
   ```
2. **全量数据训练与评测**（将 [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) 数据放入 `dataset/` 后执行）：
   ```bash
   python validate_tools.py --stage all --config configs/nine_tool_check.json
   python train.py --data_dir data_packs/movies --out_dir checkpoints/custom_quota --arch quota
   python evaluate.py --data_dir data_packs/movies --split test --checkpoints "checkpoints/movies_quota_s9_seed*.pt" --norm_path checkpoints/movies_norm.npz
   ```

## License

MIT License.
