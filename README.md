# ReMESH-CF: Structure-Aware Counterfactual & Distribution-Adaptive Heterogeneous Graph Contrastive Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)](#environment-setup)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-orange.svg)](#environment-setup)

Official implementation and reproducible experimental suite for **ReMESH** (*Reliability-Enhanced Multi-View Self-Supervised Representation Learning for Heterogeneous Graphs*) and **ReMESH-CF** (*Structure-Aware Counterfactual Sample Construction and Beta-Mixture Distribution-Adaptive Debiasing for Heterogeneous Graph Contrastive Learning*).

---

## Overview

ReMESH-CF extends the dual-view reliability-enhanced heterogeneous graph backbone (**ReMESH**) along the **sample-quality dimension** with five modular, ablatable components:

1. **Unsupervised Semantic Prototype Head ($q_\psi$)** — initialized via K-Means at the end of warmup ($T_{\mathrm{warm}}$) and trained on detached embeddings with entropy minimization + marginal uniformity regularization.
2. **Dual-Path Key Hop-Token Attribution** — fuses last-layer Hop2Token Transformer multi-head attention and prototype-entropy gradient norms to separate critical ($\mathcal{K}^{\mathrm{crit}}$) vs. non-critical ($\mathcal{K}^{\mathrm{non}}$) hop tokens while freezing the 0-hop self-feature.
3. **Minimal-Perturbation Counterfactual Generator ($G_\phi$)** — lightweight 2-layer MLP generating $L_2$-bounded hop-level perturbations for counterfactual hard negatives (CF-Neg) and counterfactual robust positives (CF-Pos) in an alternating frozen-backbone substep.
4. **Meta-Path Structural Similarity Dual-Threshold Filter ($\rho_{\mathrm{struct}}$)** — filters synthetic candidates jointly by meta-path structural fidelity and semantic JS/KL divergence thresholds to prevent out-of-distribution collapse.
5. **2-Component Beta Mixture Model (BMM) Debiasing + Pseudo-Cluster Class Balance + Anchor Reliability Weighting** — fits a unimodal-constrained EM Beta Mixture Model on cross-view negative similarities every $K_{\mathrm{bmm}}$ epochs to down-weight latent false negatives ($P_{\mathrm{TN}}$), balances long-tail pseudo-clusters ($b_j$), and preserves scale-invariant reconstruction anchor weights ($w_i$). When all switches are disabled (`--modes base`), the model strictly degenerates to the ReMESH backbone.

---

## Repository Structure

```text
ReMESH-CF/
├── code/
│   ├── remesh_cf.py             # Core ReMESH-CF model (Prototypes, Attribution, G_phi, Filter, BMM)
│   ├── run_remesh_cf.py         # Main comparison, ablation, diagnostics & embedding export runner
│   ├── run_ch3_hyperparam.py    # Chapter 3 hyperparameter sensitivity sweep (tau & lambda_rec)
│   ├── exp_utils.py             # Strictly read-only data loader & unified in-memory evaluator
│   ├── plot_figures.py          # Reproducible 300 DPI PNG + vector PDF plotting script
│   ├── module/                  # ReMESH / GTC multi-view backbone modules (GNN, Transformer, HAN)
│   └── self_tools/              # Dataset utilities, LogReg evaluator & default configs
├── baselines/
│   └── run_ashgcl_unified.py    # Unified evaluation harness for ASHGCL (Information Fusion 2025)
├── results/
│   ├── ch3_hyperparam_acm.csv       # ACM hyperparameter sensitivity sweep (9 configs x 2 seeds)
│   ├── ch4_remesh_cf_acm.csv        # ACM 6 modes x 3 seeds (3407, 42, 2025)
│   ├── ch4_remesh_cf_freebase.csv   # FreeBase 6 modes x 3 seeds (3407, 42, 2025)
│   ├── ch4_remesh_cf_dblp.csv       # DBLP 6 modes x 3 seeds (3407, 42, 2025)
│   └── baseline_ashgcl.csv          # ASHGCL (2025) reproduction on ACM & DBLP (3 seeds)
├── environment.yml              # Conda environment specification
├── .gitignore                   # Excludes large raw datasets, checkpoints, and binaries
└── LICENSE                      # MIT License
```

> **Note on datasets & weights**: Raw graph binaries (`*.bin`, `*.pt`, `*.npz`) and trained model checkpoints are excluded from Git via `.gitignore`. Place standard public heterogeneous graph benchmarks (**ACM**, **FreeBase**, **DBLP**) under `data/{acm,freebase,dblp}` and `data/cache-opensource/{acm,freebase,dblp}` following the standard HeCo / MEOW / GTC directory layout.

---

## Environment Setup

```bash
conda env create -f environment.yml
conda activate remesh_cf
```

Tested on single-GPU 16 GB CUDA hardware (`Python 3.9`, `PyTorch 1.12.0+cu116`, `DGL 1.1.2+cu116`, `scikit-learn 1.1.1`, `SciPy 1.8.1`, `NumPy 1.23.0`).

For reproducing the 2025 external baseline **ASHGCL** (`https://github.com/HaobingLiu/ASHGCL`), use a separate `Python 3.10 + PyTorch 2.x CUDA` environment to avoid ABI conflicts with DGL 1.1.2.

---

## Reproducible Commands

All experiments evaluate learned target-node embeddings under the same unified protocol: official per-class `20 / 40 / 60` train/val/test splits (`1,000` validation and `1,000` test nodes), **10 independent `LogReg` runs** (`Adam, lr=0.01`, validation-accuracy early stopping), and **10 `KMeans(n_init=10)` runs** across random seeds **`3407, 42, 2025`**.

```bash
cd code

# 1. ACM: ReMESH vs. ReMESH-CF & 4 Ablations (6 modes x 3 seeds)
python run_remesh_cf.py \
  --dataset acm --modes base full wo_cf wo_bmm wo_balance wo_filter \
  --seeds 3407 42 2025 --save_embeds --track_val_curve --overwrite_csv

# 2. FreeBase: ReMESH vs. ReMESH-CF & 4 Ablations (6 modes x 3 seeds)
python run_remesh_cf.py \
  --dataset freebase --modes base full wo_cf wo_bmm wo_balance wo_filter \
  --seeds 3407 42 2025 --nb_epochs 100 --t_warm 30 --patience 25 \
  --delta_flip 0.003 --track_val_curve --overwrite_csv

# 3. DBLP: ReMESH vs. ReMESH-CF & 4 Ablations (6 modes x 3 seeds)
python run_remesh_cf.py \
  --dataset dblp --modes base full wo_cf wo_bmm wo_balance wo_filter \
  --seeds 3407 42 2025 --nb_epochs 150 --t_warm 60 --patience 35 \
  --lr 0.0015 --tau 0.7 --eps_cf 0.35 --delta_flip 0.05 --mu_cf 0.3 --mu_pos 0.2 \
  --save_embeds --track_val_curve --overwrite_csv

# 4. ACM Hyperparameter Sensitivity Sweep (tau & lambda_rec)
python run_ch3_hyperparam.py \
  --nb_epochs 150 --patience 35 --seeds 3407 42 \
  --tau_list 0.1 0.3 0.5 0.7 0.8 1.0 --alpha_list 0.1 0.5 1.0 2.0 \
  --log_dir ../logs/ch3_hyperparam --out_csv ../results/ch3_hyperparam_acm.csv

# 5. Regenerate All Publication-Grade Figures (300 DPI PNG + Vector PDF)
python plot_figures.py
```

---

## Verified Benchmark Summary (3-Seed Mean ± Std, %)

All numbers below are computed directly from the CSV files in `results/`:

### Main Comparison & BMM False-Negative Debiasing

| Dataset | Model | Ma-F1@20 | Mi-F1@20 | AUC@20 | NMI | ARI | High-Sim FN-Rate | BMM FN-Rate | Peak VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACM** | ReMESH (Base) | 84.88 ± 3.46 | 84.15 ± 3.77 | 94.81 ± 2.00 | 48.14 ± 6.61 | 44.39 ± 10.00 | 73.26% | 38.19% (unif) | 1,841 |
| **ACM** | **ReMESH-CF (Full)** | 83.56 ± 3.98 | 82.97 ± 4.09 | 93.88 ± 2.82 | **52.82 ± 1.71** | **49.03 ± 1.95** | 75.01% | **22.27%** | 2,926 |
| **ACM** | ASHGCL (2025, 3-view) | 90.67 ± 0.83 | 90.44 ± 0.88 | 97.48 ± 0.21 | 68.52 ± 1.99 | 70.74 ± 3.66 | — | — | 1,613 |
| **FreeBase** | ReMESH (Base) | 50.07 ± 0.45 | 61.37 ± 0.65 | 71.58 ± 0.48 | 16.74 ± 0.56 | 17.07 ± 1.50 | 48.54% | 36.14% (unif) | 2,549 |
| **FreeBase** | **ReMESH-CF (Full)** | **50.91 ± 1.50** | **61.80 ± 0.96** | **72.05 ± 0.83** | **17.16 ± 0.85** | **18.15 ± 1.14** | 48.46% | **30.46%** | 3,199 |
| **DBLP** | ReMESH (Base) | 86.99 ± 3.87 | 87.60 ± 3.79 | 97.11 ± 0.77 | 63.93 ± 9.11 | 68.94 ± 9.71 | 79.01% | 26.01% (unif) | 1,483 |
| **DBLP** | ReMESH-CF (w/o CF) | **87.76 ± 3.50** | **88.35 ± 3.44** | 97.30 ± 0.91 | **64.84 ± 9.06** | **69.64 ± 9.83** | 81.88% | **3.13%** | 1,548 |
| **DBLP** | **ReMESH-CF (Full)** | 87.65 ± 3.68 | 88.21 ± 3.57 | **97.37 ± 1.00** | 58.12 ± 10.55 | 59.81 ± 13.39 | 81.46% | **3.24%** | 1,573 |
| **DBLP** | ASHGCL (2025, 3-view) | 92.79 ± 0.12 | 93.26 ± 0.09 | 98.84 ± 0.03 | 76.80 ± 0.12 | 81.95 ± 0.01 | — | — | 2,371 |

> Note: On ACM and DBLP, ReMESH/ReMESH-CF runs under the lightweight 150-epoch `batch_size=2048` protocol (`~45–90 s/run`), whereas ASHGCL uses its official full-batch early-stopping budget (`~299` epochs on ACM, `~1,176` epochs on DBLP, `~195–617 s/run`) plus an explicit attribute-similarity view. All figures are reported strictly as measured.

---

## License

This project is released under the [MIT License](LICENSE).
