# -*- coding: utf-8 -*-
"""
Experiment A: Chapter 3 real hyperparameter sensitivity sweep for ReMESH (--no_location_aware) on ACM.
Sweeps:
  1) Contrastive temperature tau in {0.1, 0.3, 0.5, 0.7, 0.8, 1.0} (with lambda_rec=alpha=0.5)
  2) Generative/reconstruction loss weight alpha in {0.1, 0.5, 1.0, 2.0} (with tau=0.7)
All results are logged raw (JSON per run + CSV summary) with full timestamps, hardware info, and CLI args.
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
import torch.nn.functional as F

from module.gtc import GTC, sce_loss
from exp_utils import load_data_readonly, evaluate_embeddings, set_all_seeds


def forward_remesh_batch(model: GTC, dgl_graph_gpu, h_dict_gpu, gs_gpu, mhf_batch, pos_batch, category: str, batch_idx: torch.Tensor):
    """Exact GTC forward pass using full-graph GNN+HAN on GPU and mini-batch target nodes."""
    h_all = {}
    for i, node_key in enumerate(h_dict_gpu.keys()):
        h_all[node_key] = F.elu(model.feat_drop(model.fc_list[i](h_dict_gpu[node_key])))

    # Node-level masking before Transformer (exact GTC logic)
    masked_mhf = []
    mask_indices_list = []
    if model.mask_rate > 0:
        for mp_feat in mhf_batch:
            num_nodes = mp_feat.shape[0]
            num_mask = int(num_nodes * model.mask_rate)
            if num_mask > 0:
                perm = torch.randperm(num_nodes, device=mp_feat.device)
                mask_nodes = perm[:num_mask]
                mp_m = mp_feat.clone()
                mp_m[mask_nodes] = 0.0
                masked_mhf.append(mp_m)
                mask_indices_list.append(mask_nodes)
            else:
                masked_mhf.append(mp_feat)
                mask_indices_list.append(None)
    else:
        masked_mhf = list(mhf_batch)
        mask_indices_list = [None] * len(mhf_batch)

    z_mp_list = []
    z_mp_raw_list = []
    for i in range(len(masked_mhf)):
        z_raw = model.transformer_list[i](masked_mhf[i])
        z_mp_list.append(model.att_embeddings_proj(z_raw))
        z_mp_raw_list.append(z_raw)
    z_transformer = model.sematic_attention(z_mp_list)

    z_gnn_all = model.gnn_branch(g=dgl_graph_gpu, feat=h_all, mini_batch_flag=False)
    z_gnn = z_gnn_all[batch_idx]

    h2_list = model.han_layer(gs_gpu, h_all[category])
    z_han_all = model.semantic_attention(torch.stack(h2_list, dim=1))
    z_han = z_han_all[batch_idx]

    loss_co = (
        model.contrast(z_transformer, z_gnn, pos_batch)
        + model.contrast(z_transformer, z_han, pos_batch)
        + model.contrast(z_gnn, z_han, pos_batch)
    )

    loss_gen = torch.tensor(0.0, device=z_transformer.device)
    if len(mask_indices_list) > 0 and mask_indices_list[0] is not None:
        m_idx = mask_indices_list[0]
        if len(m_idx) > 0:
            x_recon = model.decoder(z_transformer)
            x_orig = h_dict_gpu[category][batch_idx]
            loss_gen = F.mse_loss(x_recon[m_idx], x_orig[m_idx])

    loss_intra = torch.tensor(0.0, device=z_transformer.device)
    if len(z_mp_raw_list) == 2:
        loss_intra = sce_loss(z_mp_raw_list[0], z_mp_raw_list[1], eta=model.eta)
    elif len(z_mp_raw_list) >= 3:
        loss_intra = (
            sce_loss(z_mp_raw_list[0], z_mp_raw_list[1], eta=model.eta)
            + sce_loss(z_mp_raw_list[0], z_mp_raw_list[2], eta=model.eta)
            + sce_loss(z_mp_raw_list[1], z_mp_raw_list[2], eta=model.eta)
        )

    return loss_co + model.alpha * loss_gen + model.beta * loss_intra


def run_single_remesh_acm(
    tau: float,
    alpha: float,
    seed: int,
    nb_epochs: int,
    patience: int,
    device: torch.device,
    cached_data: dict,
    log_dir: str,
):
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
    feats_dim_list = cached_data["feats_dim_list"]
    num_nodes = mhf_gpu.shape[0]

    # Exact ACM defaults from params.py (--no_location_aware)
    hidden_dim = 128
    feat_drop = 0.2
    lam = 0.4
    beta = 0.1
    eta = 3.0
    mask_rate = 0.1
    lr = 3e-4
    batch_size = 2048

    model = GTC(
        hidden_dim=hidden_dim,
        feats_dim_list=feats_dim_list,
        feat_drop=feat_drop,
        P=P,
        tau=tau,
        lam=lam,
        t_hops=2,
        t_n_class=num_classes,
        t_input_dim=h_dict_gpu[category].shape[1],
        t_pe_dim=40,
        t_n_layers=6,
        t_num_heads=6,
        t_dropout_rate=0.1,
        t_attention_dropout_rate=0.1,
        rel_names=dgl_graph_gpu.etypes,
        category=category,
        gnn_branch_layer_num=2,
        gs=gs_gpu,
        encoder="GCN",
        decoder="GCN",
        han_num_heads=1,
        enc_num_layer=1,
        dec_num_layer=1,
        remask_rate=0.5,
        alpha=alpha,
        beta=beta,
        eta=eta,
        use_hard_neg=False,
        mask_rate=mask_rate,
        mask_mode="node",
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_loss = 1e9
    best_epoch = 0
    best_state = None
    cnt_wait = 0
    loss_history = []

    t0 = time.time()
    for epoch in range(nb_epochs):
        model.train()
        loss_epoch = 0.0
        perm = torch.randperm(num_nodes, device=device)
        for start in range(0, num_nodes, batch_size):
            batch_idx = perm[start : start + batch_size]
            if batch_idx.numel() < 16:
                continue
            pos_batch = pos_dense_gpu[batch_idx][:, batch_idx]
            mhf_batch = mhf_gpu[batch_idx].permute(1, 0, 2, 3)

            loss = forward_remesh_batch(
                model, dgl_graph_gpu, h_dict_gpu, gs_gpu, mhf_batch, pos_batch, category, batch_idx
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_epoch += float(loss.item())

        loss_history.append(loss_epoch)
        if loss_epoch < best_loss:
            best_loss = loss_epoch
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            cnt_wait = 0
        else:
            cnt_wait += 1
            if cnt_wait >= patience:
                break

    train_time = time.time() - t0
    peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        emb = model.get_embeds(multi_hop_features=mhf_gpu.permute(1, 0, 2, 3))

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

    record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "command": " ".join(sys.argv),
        "experiment": "ch3_hyperparam_acm",
        "dataset": "acm",
        "no_location_aware": True,
        "tau": tau,
        "alpha": alpha,
        "lam": lam,
        "beta": beta,
        "seed": seed,
        "nb_epochs_max": nb_epochs,
        "epochs_run": len(loss_history),
        "best_epoch": best_epoch,
        "best_loss": round(best_loss, 5),
        "train_time_s": round(train_time, 3),
        "eval_time_s": round(eval_time, 3),
        "avg_epoch_time_s": round(train_time / max(1, len(loss_history)), 4),
        "peak_mem_mb": round(peak_mem_mb, 2),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "dgl_version": dgl.__version__,
        "metrics": metrics,
        "loss_curve": [round(x, 5) for x in loss_history],
    }

    os.makedirs(log_dir, exist_ok=True)
    fname = f"ch3_acm_tau{tau}_alpha{alpha}_seed{seed}.json"
    with open(os.path.join(log_dir, fname), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    print(
        f"[Ch3 ACM] tau={tau:<4} alpha={alpha:<4} seed={seed} | ep={len(loss_history):3d}(b={best_epoch:3d}) "
        f"| t={train_time:5.1f}s mem={peak_mem_mb:6.1f}MB | "
        f"Ma20={metrics['ma_20']*100:.2f} Mi20={metrics['mi_20']*100:.2f} "
        f"Ma40={metrics['ma_40']*100:.2f} Ma60={metrics['ma_60']*100:.2f} "
        f"NMI={metrics['nmi']*100:.2f} ARI={metrics['ari']*100:.2f}",
        flush=True,
    )
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb_epochs", type=int, default=350)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3407, 42, 2025])
    parser.add_argument("--tau_list", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.8, 1.0])
    parser.add_argument("--alpha_list", type=float, nargs="+", default=[0.1, 0.5, 1.0, 2.0])
    parser.add_argument("--log_dir", type=str, default="../logs/ch3_hyperparam")
    parser.add_argument("--out_csv", type=str, default="../results/ch3_hyperparam_acm.csv")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    dgl_graph, category, all_node_idx, train_idx_list, val_idx_list, test_idx_list, h_dict, labels, P, num_classes, pos, gs = load_data_readonly(
        "acm", t_hops=2, data_dir="../data/"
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
        "feats_dim_list": [h_dict[k].shape[-1] for k in h_dict.keys()],
    }

    configs = []
    if args.smoke:
        configs = [("tau_sweep", 0.7, 0.5)]
        seeds = [3407]
    else:
        for tau in args.tau_list:
            configs.append(("tau_sweep", tau, 0.5))
        for alpha in args.alpha_list:
            if abs(alpha - 0.5) < 1e-9:
                continue
            configs.append(("alpha_sweep", 0.7, alpha))
        seeds = args.seeds

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fieldnames = [
        "sweep_group", "tau", "alpha", "seed", "epochs_run", "best_epoch", "train_time_s", "peak_mem_mb",
        "ma_20", "mi_20", "auc_20", "ma_40", "mi_40", "auc_40", "ma_60", "mi_60", "auc_60",
        "ma_20_best10", "mi_20_best10", "nmi", "ari",
    ]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sweep_group, tau, alpha in configs:
            for seed in seeds:
                r = run_single_remesh_acm(
                    tau=tau,
                    alpha=alpha,
                    seed=seed,
                    nb_epochs=args.nb_epochs,
                    patience=args.patience,
                    device=device,
                    cached_data=cached_data,
                    log_dir=args.log_dir,
                )
                m = r["metrics"]
                writer.writerow({
                    "sweep_group": sweep_group,
                    "tau": r["tau"],
                    "alpha": r["alpha"],
                    "seed": r["seed"],
                    "epochs_run": r["epochs_run"],
                    "best_epoch": r["best_epoch"],
                    "train_time_s": r["train_time_s"],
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
                })
                f.flush()
    print(f"Saved Ch3 hyperparam CSV to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
