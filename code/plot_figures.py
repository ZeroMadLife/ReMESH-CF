# -*- coding: utf-8 -*-
"""
Publication-grade 300 DPI PNG + vector PDF plotting script for Chapter 3 & Chapter 4.
Strictly reads ONLY real experimental logs/CSVs/NPZs produced on GPU.
Supports ACM, FreeBase, and DBLP datasets plus 2025-2026 baseline comparisons.
Never hardcodes or fabricates any experimental number.
"""
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from scipy.stats import beta as beta_dist
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(SCRIPT_DIR, "ch4_remesh_cf_acm.csv")):
    BASE_DIR = SCRIPT_DIR
    THESIS_DIR = os.path.dirname(BASE_DIR)
    FIG_DIR = os.path.join(THESIS_DIR, "figures_exp")
else:
    REPO_ROOT = os.path.dirname(SCRIPT_DIR)
    BASE_DIR = os.path.join(REPO_ROOT, "results")
    FIG_DIR = os.path.join(REPO_ROOT, "figures")
RAW_CH3 = os.path.join(BASE_DIR, "raw_logs", "ch3_hyperparam")
RAW_CH4 = os.path.join(BASE_DIR, "raw_logs", "ch4_remesh_cf")
os.makedirs(FIG_DIR, exist_ok=True)


def configure_style():
    # Pick best available CJK font on macOS
    available = {f.name for f in fm.fontManager.ttflist}
    cjk_font = None
    for cand in ["Songti SC", "PingFang HK", "Heiti TC", "STHeiti", "Arial Unicode MS"]:
        if cand in available:
            cjk_font = cand
            break

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ([cjk_font] if cjk_font else []) + ["DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.linewidth": 0.9,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.35,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })
    print(f"[Style] Configured CJK font: {cjk_font}")


# Paul Tol / Okabe-Ito colorblind-safe publication palette
COLORS = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "grey": "#666666",
    "navy": "#332288",
}


def save_fig(fig, stem: str):
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[Saved] {png_path} & {pdf_path}")


def read_csv_rows(path: str):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ==============================================================================
# Figure 3: Chapter 3 Real Hyperparameter Sensitivity on ACM
# ==============================================================================
def plot_fig3_hyperparam():
    csv_path = os.path.join(BASE_DIR, "ch3_hyperparam_acm.csv")
    rows = read_csv_rows(csv_path)
    if not rows:
        print("[Skip] ch3_hyperparam_acm.csv not found")
        return

    # Group by tau (where alpha == 0.5) and by alpha (where tau == 0.7)
    tau_groups = defaultdict(list)
    alpha_groups = defaultdict(list)
    for r in rows:
        tau_v = float(r["tau"])
        alpha_v = float(r["alpha"])
        if abs(alpha_v - 0.5) < 1e-9:
            tau_groups[tau_v].append(r)
        if abs(tau_v - 0.7) < 1e-9:
            alpha_groups[alpha_v].append(r)

    taus = sorted(tau_groups.keys())
    alphas = sorted(alpha_groups.keys())

    def stats(groups, keys, col):
        means = [float(np.mean([float(x[col]) for x in groups[k]])) for k in keys]
        stds = [float(np.std([float(x[col]) for x in groups[k]])) for k in keys]
        return np.array(means), np.array(stds)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    series_spec = [
        ("ma_20", "Ma-F1 (20)", COLORS["blue"], "o", "-"),
        ("ma_40", "Ma-F1 (40)", COLORS["sky"], "s", "--"),
        ("ma_60", "Ma-F1 (60)", COLORS["navy"], "^", "-."),
        ("nmi", "聚类 NMI", COLORS["vermilion"], "D", "-"),
        ("ari", "聚类 ARI", COLORS["green"], "v", ":"),
    ]

    for ax, keys, groups, xlabel, title in [
        (axes[0], taus, tau_groups, r"对比温度系数 $\tau$（固定 $\lambda_{\mathrm{rec}}=0.5$）", r"(a) 对比温度 $\tau$ 敏感性分析（ACM）"),
        (axes[1], alphas, alpha_groups, r"重建损失权重 $\lambda_{\mathrm{rec}}$（固定 $\tau=0.7$）", r"(b) 重建损失权重 $\lambda_{\mathrm{rec}}$ 敏感性分析（ACM）"),
    ]:
        x_idx = np.arange(len(keys))
        for col, lbl, color, marker, ls in series_spec:
            m, s = stats(groups, keys, col)
            ax.plot(x_idx, m, label=lbl, color=color, marker=marker, linestyle=ls, linewidth=1.9, markersize=6)
            ax.fill_between(x_idx, m - s, m + s, color=color, alpha=0.12)
        ax.set_xticks(x_idx)
        ax.set_xticklabels([str(k) for k in keys])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("指标得分 (%)")
        ax.set_title(title, pad=8)
        ax.set_ylim(25, 98)
        ax.grid(True, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig3_hyperparam_sensitivity_acm")


# ==============================================================================
# Figure 4-A: Chapter 4 Ablation Comparison (ACM + FreeBase + DBLP)
# ==============================================================================
def plot_fig4_ablation():
    datasets = []
    for ds, title in [
        ("acm", "(a) ACM 数据集消融对比"),
        ("freebase", "(b) FreeBase 数据集消融对比"),
        ("dblp", "(c) DBLP 数据集消融对比"),
    ]:
        rows = read_csv_rows(os.path.join(BASE_DIR, f"ch4_remesh_cf_{ds}.csv"))
        if rows:
            datasets.append((ds, title, rows))
    if not datasets:
        print("[Skip] No Ch4 CSVs found")
        return

    mode_order = ["base", "wo_filter", "wo_cf", "wo_bmm", "wo_balance", "full"]
    mode_labels = ["ReMESH\n(Base)", "w/o\nFilter", "w/o\nCF", "w/o\nBMM", "w/o\nBalance", "ReMESH-CF\n(Full)"]
    metric_specs = [
        ("ma_20", "Ma-F1@20", COLORS["blue"]),
        ("mi_20", "Mi-F1@20", COLORS["sky"]),
        ("auc_20", "AUC@20", COLORS["navy"]),
        ("nmi", "NMI", COLORS["vermilion"]),
        ("ari", "ARI", COLORS["green"]),
    ]

    fig_w = 5.6 * len(datasets) if len(datasets) >= 3 else 6.5 * len(datasets)
    fig, axes = plt.subplots(1, len(datasets), figsize=(fig_w, 4.7))
    if len(datasets) == 1:
        axes = [axes]

    for ax, (ds, title, rows) in zip(axes, datasets):
        by_mode = defaultdict(list)
        for r in rows:
            by_mode[r["mode"]].append(r)

        present_modes = [m for m in mode_order if m in by_mode]
        present_labels = [mode_labels[mode_order.index(m)] for m in present_modes]
        x = np.arange(len(present_modes))
        width = 0.155

        for j, (col, mlbl, color) in enumerate(metric_specs):
            means = [float(np.mean([float(r[col]) for r in by_mode[m]])) for m in present_modes]
            stds = [float(np.std([float(r[col]) for r in by_mode[m]])) for m in present_modes]
            offset = (j - (len(metric_specs) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset, means, width=width * 0.92, yerr=stds,
                label=mlbl, color=color, edgecolor="white", linewidth=0.5,
                capsize=2.0, error_kw={"elinewidth": 0.85, "ecolor": "#333333"}, alpha=0.92
            )
            if "full" in present_modes:
                fidx = present_modes.index("full")
                bars[fidx].set_edgecolor("#111111")
                bars[fidx].set_linewidth(1.0)

        ax.set_xticks(x)
        ax.set_xticklabels(present_labels, fontsize=8.8)
        ax.set_ylabel("指标得分 (%)")
        ax.set_title(title, pad=8)
        ax.set_ylim(0, 112 if ds in ("acm", "dblp") else 88)
        ax.grid(True, axis="y", linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig4_ablation_comparison")


# ==============================================================================
# Figure 4-B: Training Loss & Validation Ma-F1 Convergence Curves (ACM + FreeBase + DBLP)
# ==============================================================================
def plot_fig4_convergence():
    avail_ds = []
    for ds, ds_name in [("acm", "ACM"), ("freebase", "FreeBase"), ("dblp", "DBLP")]:
        p_base = os.path.join(RAW_CH4, f"ch4_{ds}_base_seed3407.json")
        p_full = os.path.join(RAW_CH4, f"ch4_{ds}_full_seed3407.json")
        if os.path.exists(p_base) and os.path.exists(p_full):
            avail_ds.append((ds, ds_name, json.load(open(p_base)), json.load(open(p_full))))
    if not avail_ds:
        print("[Skip] No Ch4 seed3407 convergence logs found")
        return

    n_rows = len(avail_ds)
    fig, axes = plt.subplots(n_rows, 2, figsize=(11.0, 3.55 * n_rows))
    if n_rows == 1:
        axes = np.array([axes])

    tags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    for row_i, (ds, ds_name, d_base, d_full) in enumerate(avail_ds):
        ax_l = axes[row_i, 0]
        ax_v = axes[row_i, 1]
        t_warm = d_full["cf_hparams"]["t_warm"]

        l_base = d_base["curves"]["total_loss"]
        l_full = d_full["curves"]["total_loss"]
        ax_l.plot(np.arange(1, len(l_base) + 1), l_base, label="ReMESH (Base)", color=COLORS["blue"], linewidth=1.8, linestyle="--")
        ax_l.plot(np.arange(1, len(l_full) + 1), l_full, label="ReMESH-CF (Full)", color=COLORS["vermilion"], linewidth=2.0)
        ax_l.axvline(t_warm, color=COLORS["grey"], linestyle=":", linewidth=1.2, label=f"热身结束 $T_{{\\mathrm{{warm}}}}={t_warm}$")
        ax_l.set_xlabel("训练轮次 (Epoch)")
        ax_l.set_ylabel("总训练损失")
        ax_l.set_title(f"{tags[row_i*2]} {ds_name} 总损失收敛曲线")
        ax_l.grid(True, linestyle="--")
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)
        ax_l.legend(frameon=False, loc="upper right")

        ve_b = d_base["curves"]["val_epochs"]
        vf_b = d_base["curves"]["val_ma20_f1"]
        ve_f = d_full["curves"]["val_epochs"]
        vf_f = d_full["curves"]["val_ma20_f1"]
        ax_v.plot(ve_b, vf_b, label="ReMESH (Base)", color=COLORS["blue"], marker="o", markersize=4.5, linewidth=1.8, linestyle="--")
        ax_v.plot(ve_f, vf_f, label="ReMESH-CF (Full)", color=COLORS["vermilion"], marker="s", markersize=4.5, linewidth=2.0)
        ax_v.axvline(t_warm, color=COLORS["grey"], linestyle=":", linewidth=1.2, label=f"$T_{{\\mathrm{{warm}}}}={t_warm}$")
        ax_v.set_xlabel("训练轮次 (Epoch)")
        ax_v.set_ylabel("验证集 Ma-F1@20 (%)")
        ax_v.set_title(f"{tags[row_i*2+1]} {ds_name} 验证集 Ma-F1 演化曲线")
        ax_v.grid(True, linestyle="--")
        ax_v.spines["top"].set_visible(False)
        ax_v.spines["right"].set_visible(False)
        ax_v.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig4_convergence_curve")


# ==============================================================================
# Figure 4-C: Real t-SNE Visualization on ACM and DBLP
# ==============================================================================
def _plot_tsne_dataset(ds: str, ds_label: str, class_names, class_colors, out_stem: str):
    p_base = os.path.join(BASE_DIR, f"emb_{ds}_base_seed3407.npz")
    p_full = os.path.join(BASE_DIR, f"emb_{ds}_full_seed3407.npz")
    if not (os.path.exists(p_base) and os.path.exists(p_full)):
        print(f"[Skip] {ds_label} embeddings not found")
        return

    eb = np.load(p_base)
    ef = np.load(p_full)
    test_idx = eb["test_idx"]
    X_base = eb["emb"][test_idx]
    X_full = ef["emb"][test_idx]
    y_test = eb["labels"][test_idx]

    sil_base = silhouette_score(X_base, y_test)
    sil_full = silhouette_score(X_full, y_test)

    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42)
    Z_base = tsne.fit_transform(X_base)
    tsne2 = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42)
    Z_full = tsne2.fit_transform(X_full)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))
    for ax, Z, title in [
        (axes[0], Z_base, f"(a) ReMESH (Base) — {ds_label} 测试集\nSilhouette = {sil_base:.4f}"),
        (axes[1], Z_full, f"(b) ReMESH-CF (Full) — {ds_label} 测试集\nSilhouette = {sil_full:.4f}"),
    ]:
        for c in range(len(class_names)):
            mask = (y_test == c)
            ax.scatter(
                Z[mask, 0], Z[mask, 1],
                s=14, alpha=0.78, color=class_colors[c],
                label=class_names[c], edgecolors="none"
            )
        ax.set_title(title, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CCCCCC")
            sp.set_linewidth(0.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(class_names), frameon=False, markerscale=1.8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, out_stem)


def plot_fig4_tsne():
    _plot_tsne_dataset(
        "acm", "ACM",
        ["类别 0 (Database)", "类别 1 (Wireless)", "类别 2 (Data Mining)"],
        [COLORS["blue"], COLORS["vermilion"], COLORS["green"]],
        "fig4_tsne_acm",
    )
    _plot_tsne_dataset(
        "dblp", "DBLP",
        ["类别 0 (Database)", "类别 1 (Data Mining)", "类别 2 (AI/ML)", "类别 3 (IR)"],
        [COLORS["blue"], COLORS["vermilion"], COLORS["green"], COLORS["orange"]],
        "fig4_tsne_dblp",
    )


# ==============================================================================
# Figure 4-D: Efficiency & GPU Peak Memory Comparison (ACM + FreeBase + DBLP)
# ==============================================================================
def plot_fig4_efficiency():
    datasets = []
    for ds, name in [("acm", "ACM"), ("freebase", "FreeBase"), ("dblp", "DBLP")]:
        rows = read_csv_rows(os.path.join(BASE_DIR, f"ch4_remesh_cf_{ds}.csv"))
        if rows:
            datasets.append((ds, name, rows))
    if not datasets:
        return

    modes = ["base", "wo_cf", "wo_bmm", "wo_balance", "wo_filter", "full"]
    mlbls = ["ReMESH\n(Base)", "w/o\nCF", "w/o\nBMM", "w/o\nBalance", "w/o\nFilter", "ReMESH-CF\n(Full)"]
    ds_colors = [COLORS["blue"], COLORS["vermilion"], COLORS["green"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    x = np.arange(len(modes))
    n_ds = len(datasets)
    width = 0.26 if n_ds == 3 else (0.35 if n_ds == 2 else 0.5)

    for idx_ds, (ds, name, rows) in enumerate(datasets):
        by_mode = defaultdict(list)
        for r in rows:
            by_mode[r["mode"]].append(r)
        t_means = [float(np.mean([float(r["avg_epoch_time_s"]) for r in by_mode[m]])) for m in modes]
        t_stds = [float(np.std([float(r["avg_epoch_time_s"]) for r in by_mode[m]])) for m in modes]
        mem_means = [float(np.mean([float(r["peak_mem_mb"]) for r in by_mode[m]])) for m in modes]

        offset = (idx_ds - (n_ds - 1) / 2.0) * width
        b1 = axes[0].bar(x + offset, t_means, width=width * 0.9, yerr=t_stds, label=name, color=ds_colors[idx_ds], capsize=2.0, alpha=0.9)
        b2 = axes[1].bar(x + offset, mem_means, width=width * 0.9, label=name, color=ds_colors[idx_ds], alpha=0.9)

        for bar, val, sd in zip(b1, t_means, t_stds):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + sd + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0)
        for bar, val in zip(b2, mem_means):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 45, f"{val:.0f}", ha="center", va="bottom", fontsize=7.0)

    for ax, ylabel, title in [
        (axes[0], "单轮平均训练耗时 (s/epoch)", "(a) 单卡 GPU 单轮训练耗时对比"),
        (axes[1], "GPU 峰值显存占用 (MB)", "(b) 单卡 GPU 峰值显存对比"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(mlbls)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.grid(True, axis="y", linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=n_ds, loc="upper left")

    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.22)
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.18)
    fig.tight_layout()
    save_fig(fig, "fig4_efficiency_memory")


# ==============================================================================
# Figure 4-E: Real BMM Fit & False-Negative Debiasing Diagnostics (3 Datasets)
# ==============================================================================
def plot_fig4_bmm_diagnostics():
    p_acm = os.path.join(RAW_CH4, "ch4_acm_full_seed3407.json")
    p_dblp = os.path.join(RAW_CH4, "ch4_dblp_full_seed3407.json")
    if not os.path.exists(p_acm):
        return
    d_acm = json.load(open(p_acm))
    has_dblp = os.path.exists(p_dblp)
    d_dblp = json.load(open(p_dblp)) if has_dblp else None

    if has_dblp:
        fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.3))
        bmm_panels = [
            (axes[0], d_acm, "(a) ACM 负样本相似度分布与 BMM 拟合"),
            (axes[1], d_dblp, "(b) DBLP 负样本相似度分布与 BMM 拟合"),
        ]
        ax_fn = axes[2]
        fn_title = "(c) 三数据集高权负例假负率对比"
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
        bmm_panels = [(axes[0], d_acm, "(a) ACM 负样本相似度分布与 BMM 拟合")]
        ax_fn = axes[1]
        fn_title = "(b) 不同采样/加权策略的高权负例假负率对比"

    bins = np.linspace(0.0, 1.0, 36)
    xs = np.linspace(0.01, 0.99, 250)
    for ax0, d_obj, title in bmm_panels:
        samples = d_obj.get("bmm_samples")
        bmm = d_obj["diagnostics"]["bmm_params"]
        if not samples or not bmm.get("fitted"):
            continue
        u_tn = np.array(samples["u_tn"])
        u_fn = np.array(samples["u_fn"])
        ax0.hist(u_tn, bins=bins, density=True, alpha=0.45, color=COLORS["blue"], label="真实真负例 (TN)")
        ax0.hist(u_fn, bins=bins, density=True, alpha=0.45, color=COLORS["vermilion"], label="真实假负例 (FN)")
        pdf0 = bmm["pi0"] * beta_dist.pdf(xs, bmm["a0"], bmm["b0"])
        pdf1 = bmm["pi1"] * beta_dist.pdf(xs, bmm["a1"], bmm["b1"])
        ax0.plot(xs, pdf0, color=COLORS["navy"], linewidth=2.0, label=f"BMM TN ($\\mu_0$={bmm['mean0_tn']:.2f})")
        ax0.plot(xs, pdf1, color="#A50F15", linewidth=2.0, linestyle="--", label=f"BMM FN ($\\mu_1$={bmm['mean1_fn']:.2f})")
        ax0.set_xlabel(r"跨视图归一化负样本相似度 $u_{ij}$")
        ax0.set_ylabel("概率密度")
        ax0.set_title(title)
        ax0.grid(True, linestyle="--")
        ax0.spines["top"].set_visible(False)
        ax0.spines["right"].set_visible(False)
        ax0.legend(frameon=False, fontsize=8.0, loc="upper left")

    ds_items = []
    for ds, name in [("acm", "ACM"), ("freebase", "FreeBase"), ("dblp", "DBLP")]:
        rows = read_csv_rows(os.path.join(BASE_DIR, f"ch4_remesh_cf_{ds}.csv"))
        full_rows = [r for r in rows if r["mode"] == "full"]
        if full_rows:
            ds_items.append((
                name,
                float(np.mean([float(r["fn_rate_uniform_pct"]) for r in full_rows])),
                float(np.mean([float(r["fn_rate_top20_rawsim_pct"]) for r in full_rows])),
                float(np.mean([float(r["fn_rate_top20_bmm_pct"]) for r in full_rows])),
            ))

    if ds_items:
        x = np.arange(len(ds_items))
        w = 0.25
        u_vals = [it[1] for it in ds_items]
        r_vals = [it[2] for it in ds_items]
        b_vals = [it[3] for it in ds_items]
        b1 = ax_fn.bar(x - w, u_vals, width=w * 0.92, label="均匀随机负采样 (Uniform)", color=COLORS["grey"], alpha=0.88)
        b2 = ax_fn.bar(x,     r_vals, width=w * 0.92, label="高相似截断 (Raw-Sim Top-20%)", color=COLORS["vermilion"], alpha=0.88)
        b3 = ax_fn.bar(x + w, b_vals, width=w * 0.92, label="BMM 去偏加权 (BMM Top-20%)", color=COLORS["green"], alpha=0.92)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax_fn.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax_fn.set_xticks(x)
        ax_fn.set_xticklabels([it[0] for it in ds_items])
        ax_fn.set_ylabel("高权重负样本假负率 FN-Rate (%)")
        ax_fn.set_title(fn_title)
        ax_fn.set_ylim(0, max(r_vals + u_vals) * 1.28)
        ax_fn.grid(True, axis="y", linestyle="--")
        ax_fn.spines["top"].set_visible(False)
        ax_fn.spines["right"].set_visible(False)
        ax_fn.legend(frameon=False, fontsize=7.8, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig4_bmm_diagnostics")


# ==============================================================================
# Figure 4-F: 2025 Open-Source Baseline (ASHGCL) vs ReMESH / ReMESH-CF Comparison
# ==============================================================================
def plot_fig4_baseline_ashgcl():
    ash_rows = read_csv_rows(os.path.join(BASE_DIR, "baseline_ashgcl.csv"))
    if not ash_rows:
        print("[Skip] baseline_ashgcl.csv not found")
        return

    datasets = []
    for ds, ds_name in [("acm", "ACM"), ("dblp", "DBLP")]:
        c_rows = read_csv_rows(os.path.join(BASE_DIR, f"ch4_remesh_cf_{ds}.csv"))
        a_rows = [r for r in ash_rows if r["dataset"] == ds]
        if c_rows and a_rows:
            datasets.append((ds, ds_name, c_rows, a_rows))
    if not datasets:
        return

    metrics = [("ma_20", "Ma-F1@20"), ("ma_40", "Ma-F1@40"), ("ma_60", "Ma-F1@60"), ("nmi", "聚类 NMI"), ("ari", "聚类 ARI")]
    model_specs = [
        ("ASHGCL (2025)", COLORS["orange"]),
        ("ReMESH (Base)", COLORS["blue"]),
        ("ReMESH-CF (w/o CF)", COLORS["sky"]),
        ("ReMESH-CF (Full)", COLORS["vermilion"]),
    ]

    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.4))
    if len(datasets) == 1:
        axes = [axes]

    for ax, (ds, ds_name, c_rows, a_rows) in zip(axes, datasets):
        groups = {
            "ASHGCL (2025)": a_rows,
            "ReMESH (Base)": [r for r in c_rows if r["mode"] == "base"],
            "ReMESH-CF (w/o CF)": [r for r in c_rows if r["mode"] == "wo_cf"],
            "ReMESH-CF (Full)": [r for r in c_rows if r["mode"] == "full"],
        }
        x = np.arange(len(metrics))
        w = 0.19
        for j, (mname, color) in enumerate(model_specs):
            rows_m = groups[mname]
            means = [float(np.mean([float(r[col]) for r in rows_m])) for col, _ in metrics]
            stds = [float(np.std([float(r[col]) for r in rows_m])) for col, _ in metrics]
            offset = (j - (len(model_specs) - 1) / 2.0) * w
            bars = ax.bar(
                x + offset, means, width=w * 0.92, yerr=stds,
                label=mname, color=color, capsize=2.2,
                error_kw={"elinewidth": 0.85, "ecolor": "#333333"}, alpha=0.92,
            )
            if mname == "ReMESH-CF (Full)":
                for b in bars:
                    b.set_edgecolor("#111111")
                    b.set_linewidth(0.9)

        ax.set_xticks(x)
        ax.set_xticklabels([ml for _, ml in metrics])
        ax.set_ylabel("指标得分 (%)")
        ax.set_title(f"({'a' if ds=='acm' else 'b'}) {ds_name} 同协议对照（3 种子均值±标准差）", pad=8)
        ax.set_ylim(0, 112)
        ax.grid(True, axis="y", linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig4_baseline_ashgcl_comparison")


def main():
    configure_style()
    plot_fig3_hyperparam()
    plot_fig4_ablation()
    plot_fig4_convergence()
    plot_fig4_tsne()
    plot_fig4_efficiency()
    plot_fig4_bmm_diagnostics()
    plot_fig4_baseline_ashgcl()
    print("[Done] All available figures generated in:", FIG_DIR)


if __name__ == "__main__":
    main()
