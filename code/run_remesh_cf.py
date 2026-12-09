# -*- coding: utf-8 -*-
"""
Experiment B: Chapter 4 ReMESH-CF main comparison, ablation, convergence, diagnostics & embedding export.
Supports datasets: acm, freebase, dblp
Supports modes: base (ReMESH), full (ReMESH-CF), wo_cf, wo_cf_pos, wo_bmm, wo_balance, wo_filter
"""
import argparse
import copy
import csv
import datetime
import json
import os
import sys
import time

cur_dir = os.path.abspath(os.path.dirname(__file__))
if cur_dir not in sys.path:
    sys.path.insert(0, cur_dir)

import dgl
import numpy as np
import torch

from module.gtc import GTC
from exp_utils import load_data_readonly, evaluate_embeddings, quick_val_macro_f1, set_all_seeds
from remesh_cf import ReMESHCF


DATASET_DEFAULTS = {
    "acm": dict(
        hidden_dim=128, lr=5e-4, tau=0.5, lam=0.4, alpha=0.5, beta=0.1, eta=3.0,
        mask_rate=0.1, feat_drop=0.2, t_hops=2, t_pe_dim=40, t_n_layers=6, t_n_heads=6,
        t_dropout=0.1, t_attn_drop=0.1, gnn_layers=2, batch_size=2048,
        encoder="GCN", decoder="GCN", remask_rate=0.5, nb_epochs=150, patience=35, t_warm=45,
    ),
    "freebase": dict(
        hidden_dim=64, lr=2.5e-3, tau=0.5, lam=0.7, alpha=1.0, beta=1.0, eta=3.0,
        mask_rate=0.1, feat_drop=0.6, t_hops=8, t_pe_dim=20, t_n_layers=1, t_n_heads=2,
        t_dropout=0.1, t_attn_drop=0.7, gnn_layers=4, batch_size=1024,
        encoder="GAT", decoder="GAT", remask_rate=0.1, nb_epochs=110, patience=30, t_warm=35,
    ),
    "dblp": dict(
        hidden_dim=64, lr=4e-4, tau=0.9, lam=0.1, alpha=1.0, beta=1.0, eta=3.0,
        mask_rate=0.05, feat_drop=0.4, t_hops=1, t_pe_dim=45, t_n_layers=5, t_n_heads=3,
        t_dropout=0.1, t_attn_drop=0.1, gnn_layers=3, batch_size=2048,
        encoder="GCN", decoder="GCN", remask_rate=0.5, nb_epochs=120, patience=25, t_warm=35,
    ),
}

MODE_FLAGS = {
    "base":       dict(use_cf=False, use_cf_pos=False, use_filter=False, use_bmm=False, use_balance=False, use_proto=False, use_anchor_weight=False),
    "full":       dict(use_cf=True,  use_cf_pos=True,  use_filter=True,  use_bmm=True,  use_balance=True,  use_proto=True,  use_anchor_weight=True),
    "wo_cf":      dict(use_cf=False, use_cf_pos=False, use_filter=False, use_bmm=True,  use_balance=True,  use_proto=True,  use_anchor_weight=True),
    "wo_cf_pos":  dict(use_cf=True,  use_cf_pos=False, use_filter=True,  use_bmm=True,  use_balance=True,  use_proto=True,  use_anchor_weight=True),
    "wo_bmm":     dict(use_cf=True,  use_cf_pos=True,  use_filter=True,  use_bmm=False, use_balance=True,  use_proto=True,  use_anchor_weight=True),
    "wo_balance": dict(use_cf=True,  use_cf_pos=True,  use_filter=True,  use_bmm=True,  use_balance=False, use_proto=True,  use_anchor_weight=True),
    "wo_filter":  dict(use_cf=True,  use_cf_pos=True,  use_filter=False, use_bmm=True,  use_balance=True,  use_proto=True,  use_anchor_weight=True),
}


def run_one(dataset: str, mode: str, seed: int, cfg: dict, args, cached_data: dict, device: torch.device):
    set_all_seeds(seed)
    dgl_graph_gpu = cached_data["dgl_graph_gpu"]
    h_dict_gpu = cached_data["h_dict_gpu"]
    mhf_gpu = cached_data["mhf_gpu"]
    pos_dense_gpu = cached_data["pos_dense_gpu"]
    gs_gpu = cached_data["gs_gpu"]
    category = cached_data["category"]
    train_idx_list = cached_data["train_idx_list"]
    val_idx_list = cached_data["val_idx_list"]
    test_idx_list = cached_data["test_idx_list"]
    labels = cached_data["labels"]
    P = cached_data["P"]
    num_classes = cached_data["num_classes"]
    pos = cached_data["pos"]
    feats_dim_list = cached_data["feats_dim_list"]
    num_nodes = mhf_gpu.shape[0]

    backbone = GTC(
        hidden_dim=cfg["hidden_dim"],
        feats_dim_list=feats_dim_list,
        feat_drop=cfg["feat_drop"],
        P=P,
        tau=cfg["tau"],
        lam=cfg["lam"],
        t_hops=cfg["t_hops"],
        t_n_class=num_classes,
        t_input_dim=h_dict_gpu[category].shape[1],
        t_pe_dim=cfg["t_pe_dim"],
        t_n_layers=cfg["t_n_layers"],
        t_num_heads=cfg["t_n_heads"],
        t_dropout_rate=cfg["t_dropout"],
        t_attention_dropout_rate=cfg["t_attn_drop"],
        rel_names=dgl_graph_gpu.etypes,
        category=category,
        gnn_branch_layer_num=cfg["gnn_layers"],
        gs=gs_gpu,
        encoder=cfg["encoder"],
        decoder=cfg["decoder"],
        han_num_heads=1,
        enc_num_layer=1,
        dec_num_layer=1,
        remask_rate=cfg["remask_rate"],
        alpha=cfg["alpha"],
        beta=cfg["beta"],
        eta=cfg["eta"],
        use_hard_neg=False,
        mask_rate=cfg["mask_rate"],
        mask_mode="node",
    )

    flags = MODE_FLAGS[mode]
    model = ReMESHCF(
        backbone=backbone,
        num_classes=num_classes,
        **flags,
        eps_cf=args.eps_cf,
        n_candidates=args.n_candidates,
        delta_flip=args.delta_flip,
        rho_min=args.rho_min,
        rho_max=args.rho_max,
        rho_pos=args.rho_pos,
        delta_pos=args.delta_pos,
        kappa_bal=args.kappa_bal,
        mu_h=args.mu_h,
        mu_cf=args.mu_cf,
        mu_pos=args.mu_pos,
        lam_proto=args.lam_proto,
    ).to(device)

    optimizer = torch.optim.Adam(model.backbone_and_proto_parameters(), lr=cfg["lr"], weight_decay=0.0)
    gen_optimizer = torch.optim.Adam(model.generator_parameters(), lr=max(cfg["lr"] * 3.0, 5e-4), weight_decay=0.0)

    nb_epochs = args.nb_epochs if args.nb_epochs > 0 else cfg["nb_epochs"]
    patience = args.patience if args.patience > 0 else cfg["patience"]
    t_warm = args.t_warm if args.t_warm >= 0 else cfg["t_warm"]
    k_bmm = args.k_bmm
    batch_size = cfg["batch_size"]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_loss = 1e9
    best_epoch = 0
    best_state = None
    cnt_wait = 0

    loss_curve = []
    ctr_curve = []
    gen_curve = []
    cf_gen_curve = []
    val_curve_epochs = []
    val_curve_f1 = []
    pass_rates, flip_rates, rho_means = [], [], []

    t0 = time.time()
    for epoch in range(nb_epochs):
        # Unsupervised KMeans initialization of semantic prototypes at end of warmup
        if epoch == t_warm and flags["use_proto"] and mode != "base":
            model.eval()
            with torch.no_grad():
                emb_warm = model.get_embeds(mhf_gpu.permute(1, 0, 2, 3))
                emb_norm = torch.nn.functional.normalize(emb_warm, p=2, dim=-1).cpu().numpy()
                from sklearn.cluster import KMeans
                km = KMeans(n_clusters=model.num_prototypes, random_state=seed, n_init=10).fit(emb_norm)
                centers = torch.from_numpy(km.cluster_centers_.astype(np.float32)).to(device)
                model.proto_head.prototypes.data.copy_(centers)
            best_loss = 1e9
            cnt_wait = 0

        model.train()
        in_warmup = (epoch < t_warm)
        need_bmm_fit = flags["use_bmm"] and (not in_warmup) and ((epoch - t_warm) % k_bmm == 0)

        ep_total = 0.0
        ep_ctr = 0.0
        ep_gen = 0.0
        ep_cf_gen = 0.0
        n_batches = 0
        neg_sim_buf = []

        perm = torch.randperm(num_nodes, device=device)
        for start in range(0, num_nodes, batch_size):
            batch_idx = perm[start : start + batch_size]
            if batch_idx.numel() < 16:
                continue
            pos_batch = pos_dense_gpu[batch_idx][:, batch_idx]
            mhf_batch = mhf_gpu[batch_idx].permute(1, 0, 2, 3)

            info, neg_sims = model.train_step(
                dgl_graph_gpu=dgl_graph_gpu,
                h_dict_gpu=h_dict_gpu,
                gs_gpu=gs_gpu,
                batch_idx=batch_idx,
                multi_hop_features=mhf_batch,
                pos_batch=pos_batch,
                category=category,
                optimizer=optimizer,
                gen_optimizer=gen_optimizer,
                in_warmup=in_warmup,
                collect_neg_sims=need_bmm_fit,
                update_gen=(n_batches % 2 == 0),
            )
            ep_total += info["total"]
            ep_ctr += info["ctr"]
            ep_gen += info["gen"]
            ep_cf_gen += info["cf_gen"]
            n_batches += 1
            if flags["use_cf"] and (not in_warmup):
                pass_rates.append(info["neg_pass_rate"])
                flip_rates.append(info["flip_rate"])
                rho_means.append(info["mean_rho_neg"])
            if neg_sims is not None and neg_sims.size > 0:
                neg_sim_buf.append(neg_sims)

        if need_bmm_fit and len(neg_sim_buf) > 0:
            all_u = np.concatenate(neg_sim_buf)
            if all_u.size > 4096:
                rng_bmm = np.random.RandomState(seed + epoch)
                all_u = rng_bmm.choice(all_u, size=4096, replace=False)
            model.bmm.fit(all_u)

        loss_curve.append(round(ep_total, 5))
        ctr_curve.append(round(ep_ctr, 5))
        gen_curve.append(round(ep_gen, 5))
        cf_gen_curve.append(round(ep_cf_gen / max(1, n_batches), 5))

        if args.track_val_curve and seed == args.seeds[0] and mode in ("base", "full") and (epoch % 10 == 0 or epoch == nb_epochs - 1):
            model.eval()
            with torch.no_grad():
                emb_cur = model.get_embeds(mhf_gpu.permute(1, 0, 2, 3))
            vf1 = quick_val_macro_f1(emb_cur, labels, train_idx_list[0], val_idx_list[0], num_classes, device)
            val_curve_epochs.append(epoch)
            val_curve_f1.append(round(vf1 * 100.0, 3))

        if epoch >= t_warm or mode == "base":
            if ep_total < best_loss:
                best_loss = ep_total
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                cnt_wait = 0
            else:
                cnt_wait += 1
                if cnt_wait >= patience:
                    break
        else:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    train_time = time.time() - t0
    peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        emb = model.get_embeds(mhf_gpu.permute(1, 0, 2, 3))

    eval_t0 = time.time()
    metrics = evaluate_embeddings(
        emb=emb,
        labels=labels,
        train_idx_list=train_idx_list,
        val_idx_list=val_idx_list,
        test_idx_list=test_idx_list,
        num_classes=num_classes,
        device=device,
        eva_lr=0.01,
        eva_wd=0.0,
        patience=patience,
        n_runs=10,
    )
    eval_time = time.time() - eval_t0

    diag = model.compute_posthoc_diagnostics(emb, labels, pos)
    diag["cf_neg_pass_rate_pct"] = round(float(np.mean(pass_rates)) * 100.0, 2) if pass_rates else 0.0
    diag["cf_neg_flip_rate_pct"] = round(float(np.mean(flip_rates)) * 100.0, 2) if flip_rates else 0.0
    diag["cf_mean_rho_neg"] = round(float(np.mean(rho_means)), 4) if rho_means else 0.0

    emb_path = None
    if args.save_embeds and seed == args.seeds[0] and mode in ("base", "full"):
        os.makedirs(args.results_dir, exist_ok=True)
        emb_path = os.path.join(args.results_dir, f"emb_{dataset}_{mode}_seed{seed}.npz")
        np.savez_compressed(
            emb_path,
            emb=emb.cpu().numpy(),
            labels=torch.argmax(labels, dim=-1).cpu().numpy(),
            test_idx=test_idx_list[0].cpu().numpy(),
        )

    record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "command": " ".join(sys.argv),
        "dataset": dataset,
        "mode": mode,
        "seed": seed,
        "flags": flags,
        "backbone_cfg": cfg,
        "cf_hparams": {
            "t_warm": t_warm, "k_bmm": k_bmm, "eps_cf": args.eps_cf, "n_candidates": args.n_candidates,
            "delta_flip": args.delta_flip, "rho_min": args.rho_min, "rho_max": args.rho_max,
            "rho_pos": args.rho_pos, "delta_pos": args.delta_pos, "kappa_bal": args.kappa_bal,
            "mu_h": args.mu_h, "mu_cf": args.mu_cf, "mu_pos": args.mu_pos, "lam_proto": args.lam_proto,
        },
        "epochs_run": len(loss_curve),
        "best_epoch": best_epoch,
        "best_loss": round(best_loss, 5),
        "train_time_s": round(train_time, 3),
        "eval_time_s": round(eval_time, 3),
        "avg_epoch_time_s": round(train_time / max(1, len(loss_curve)), 4),
        "peak_mem_mb": round(peak_mem_mb, 2),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "dgl_version": dgl.__version__,
        "metrics": metrics,
        "diagnostics": {k: v for k, v in diag.items() if not k.endswith("_sample")},
        "bmm_samples": {"u_tn": diag["u_tn_sample"], "u_fn": diag["u_fn_sample"]} if (seed == args.seeds[0] and mode in ("base", "full")) else None,
        "curves": {
            "total_loss": loss_curve,
            "ctr_loss": ctr_curve,
            "gen_loss": gen_curve,
            "cf_gen_loss": cf_gen_curve,
            "val_epochs": val_curve_epochs,
            "val_ma20_f1": val_curve_f1,
        },
        "emb_path": emb_path,
    }

    os.makedirs(args.log_dir, exist_ok=True)
    log_path = os.path.join(args.log_dir, f"ch4_{dataset}_{mode}_seed{seed}.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    print(
        f"[Ch4 {dataset.upper()} | {mode:10s} | s={seed}] ep={len(loss_curve):3d}(b={best_epoch:3d}) "
        f"t={train_time:5.1f}s mem={peak_mem_mb:6.1f}MB | "
        f"Ma20={metrics['ma_20']*100:.2f} Mi20={metrics['mi_20']*100:.2f} AUC20={metrics['auc_20']*100:.2f} "
        f"NMI={metrics['nmi']*100:.2f} ARI={metrics['ari']*100:.2f} | "
        f"pass={diag['cf_neg_pass_rate_pct']:.1f}% flip={diag['cf_neg_flip_rate_pct']:.1f}% "
        f"FN_bmm={diag['fn_rate_top20_bmm_pct']:.1f}%",
        flush=True,
    )
    return record


def append_csv(csv_path: str, r: dict):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = [
        "dataset", "mode", "seed", "epochs_run", "best_epoch", "train_time_s", "avg_epoch_time_s", "peak_mem_mb",
        "ma_20", "mi_20", "auc_20", "ma_40", "mi_40", "auc_40", "ma_60", "mi_60", "auc_60",
        "ma_20_best10", "mi_20_best10", "nmi", "ari",
        "cf_neg_pass_rate_pct", "cf_neg_flip_rate_pct", "tn_fn_weight_ratio",
        "fn_rate_uniform_pct", "fn_rate_top20_rawsim_pct", "fn_rate_top20_bmm_pct",
    ]
    write_header = not os.path.exists(csv_path)
    m = r["metrics"]
    d = r["diagnostics"]
    row = {
        "dataset": r["dataset"],
        "mode": r["mode"],
        "seed": r["seed"],
        "epochs_run": r["epochs_run"],
        "best_epoch": r["best_epoch"],
        "train_time_s": r["train_time_s"],
        "avg_epoch_time_s": r["avg_epoch_time_s"],
        "peak_mem_mb": r["peak_mem_mb"],
        "ma_20": round(m["ma_20"] * 100, 4),
        "mi_20": round(m["mi_20"] * 100, 4),
        "auc_20": round(m["auc_20"] * 100, 4),
        "ma_40": round(m["ma_40"] * 100, 4),
        "mi_40": round(m["mi_40"] * 100, 4),
        "auc_40": round(m["auc_40"] * 100, 4),
        "ma_60": round(m["ma_60"] * 100, 4),
        "mi_60": round(m["mi_60"] * 100, 4),
        "auc_60": round(m["auc_60"] * 100, 4),
        "ma_20_best10": round(m["ma_20_best10"] * 100, 4),
        "mi_20_best10": round(m["mi_20_best10"] * 100, 4),
        "nmi": round(m["nmi"] * 100, 4),
        "ari": round(m["ari"] * 100, 4),
        "cf_neg_pass_rate_pct": d["cf_neg_pass_rate_pct"],
        "cf_neg_flip_rate_pct": d["cf_neg_flip_rate_pct"],
        "tn_fn_weight_ratio": d["tn_fn_weight_ratio"],
        "fn_rate_uniform_pct": d["fn_rate_uniform_pct"],
        "fn_rate_top20_rawsim_pct": d["fn_rate_top20_rawsim_pct"],
        "fn_rate_top20_bmm_pct": d["fn_rate_top20_bmm_pct"],
    }
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["acm", "freebase", "dblp"])
    parser.add_argument("--modes", type=str, nargs="+", default=["base", "full", "wo_cf", "wo_bmm", "wo_balance", "wo_filter"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[3407, 42, 2025])
    parser.add_argument("--nb_epochs", type=int, default=-1)
    parser.add_argument("--patience", type=int, default=-1)
    parser.add_argument("--t_warm", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=-1.0)
    parser.add_argument("--tau", type=float, default=-1.0)
    parser.add_argument("--batch_size", type=int, default=-1)
    parser.add_argument("--k_bmm", type=int, default=5)
    parser.add_argument("--eps_cf", type=float, default=1.00)
    parser.add_argument("--n_candidates", type=int, default=2)
    parser.add_argument("--delta_flip", type=float, default=0.008)
    parser.add_argument("--rho_min", type=float, default=0.35)
    parser.add_argument("--rho_max", type=float, default=0.99)
    parser.add_argument("--rho_pos", type=float, default=0.55)
    parser.add_argument("--delta_pos", type=float, default=0.20)
    parser.add_argument("--kappa_bal", type=float, default=0.25)
    parser.add_argument("--mu_h", type=float, default=0.30)
    parser.add_argument("--mu_cf", type=float, default=15.0)
    parser.add_argument("--mu_pos", type=float, default=1.5)
    parser.add_argument("--lam_proto", type=float, default=0.02)
    parser.add_argument("--log_dir", type=str, default="../logs/ch4_remesh_cf")
    parser.add_argument("--results_dir", type=str, default="../results")
    parser.add_argument("--save_embeds", action="store_true")
    parser.add_argument("--track_val_curve", action="store_true")
    parser.add_argument("--overwrite_csv", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = copy.deepcopy(DATASET_DEFAULTS[args.dataset])
    if args.lr > 0:
        cfg["lr"] = args.lr
    if args.tau > 0:
        cfg["tau"] = args.tau
    if args.batch_size > 0:
        cfg["batch_size"] = args.batch_size
    print(f"=== ReMESH-CF Runner | dataset={args.dataset} | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===", flush=True)

    dgl_graph, category, all_node_idx, train_idx_list, val_idx_list, test_idx_list, h_dict, labels, P, num_classes, pos, gs = load_data_readonly(
        args.dataset, t_hops=cfg["t_hops"], data_dir="../data/"
    )

    mhf_gpu = dgl_graph.nodes[category].data["multi_hop_feature"].to(device)
    dgl_graph_gpu = dgl_graph.to(device)
    h_dict_gpu = {k: v.to(device) for k, v in h_dict.items()}
    gs_gpu = [g.to(device) for g in gs]
    pos_dense_gpu = (pos.to_dense() if pos.is_sparse else pos).to(device)

    cached_data = {
        "dgl_graph_gpu": dgl_graph_gpu,
        "h_dict_gpu": h_dict_gpu,
        "mhf_gpu": mhf_gpu,
        "pos_dense_gpu": pos_dense_gpu,
        "gs_gpu": gs_gpu,
        "category": category,
        "train_idx_list": train_idx_list,
        "val_idx_list": val_idx_list,
        "test_idx_list": test_idx_list,
        "labels": labels,
        "P": P,
        "num_classes": num_classes,
        "pos": pos,
        "feats_dim_list": [h_dict[k].shape[-1] for k in h_dict.keys()],
    }

    csv_path = os.path.join(args.results_dir, f"ch4_remesh_cf_{args.dataset}.csv")
    if args.overwrite_csv and os.path.exists(csv_path):
        os.remove(csv_path)

    for mode in args.modes:
        for seed in args.seeds:
            rec = run_one(args.dataset, mode, seed, cfg, args, cached_data, device)
            append_csv(csv_path, rec)


if __name__ == "__main__":
    main()
