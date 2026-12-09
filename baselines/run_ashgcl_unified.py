# -*- coding: utf-8 -*-
"""
Unified reproducible runner for ASHGCL (Jiang et al., Information Fusion 2025).
Runs official ASHGCL model & hyperparameters on ACM and DBLP across seeds [3407, 42, 2025],
records training time & peak GPU memory, and evaluates embeddings under:
  1. Unified thesis protocol (10-run LogReg lr=0.01 patience=30, 10-run KMeans n_init=10)
  2. ASHGCL native protocol (20-run LogReg with dataset eva_lr, 200 iters)
Strictly no modification to ASHGCL core architecture or datasets.
"""
import argparse
import copy
import csv
import datetime
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")

CUR_DIR = os.path.abspath(os.path.dirname(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import softmax
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    roc_auc_score,
)

from utils.load_data import load_data, generate_similarity_matrix
from utils.logreg import LogReg
from module import ASHGCL


OFFICIAL_CFG = {
    "acm": dict(
        dataset="acm", ratio=[20, 40, 60], hidden_dim=64, nb_epochs=1500,
        eva_lr=0.05, eva_wd=0.0, patience=7, lr=0.0008, l2_coef=0.0,
        tau=0.7, feat_drop=0.3, attn_drop=0.5, sample_rate=[7, 1], lam=0.5,
        fsthreshold=0.3, weights=[0.55, 0.1, 0.35, 0.4, 0.3, 0.3], fslayers=3,
        type_num=[4019, 7167, 60], nei_num=2,
    ),
    "dblp": dict(
        dataset="dblp", ratio=[20, 40, 60], hidden_dim=64, nb_epochs=3000,
        eva_lr=0.01, eva_wd=0.0, patience=40, lr=0.0008, l2_coef=0.0,
        tau=0.9, feat_drop=0.4, attn_drop=0.35, sample_rate=[6], lam=0.5,
        fsthreshold=0.065, weights=[0.3, 0.5, 0.2, 0.5, 0.3, 0.2], fslayers=2,
        type_num=[4057, 14328, 7723, 20], nei_num=1,
    ),
}


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def evaluate_unified(embeds, label, idx_train, idx_val, idx_test, nb_classes, device, ratios=(20, 40, 60), n_runs=10, eva_lr=0.01, patience=30):
    """Exact same evaluation protocol as ReMESH-CF exp_utils.evaluate_embeddings."""
    emb_det = embeds.detach().to(device)
    hidden_dim = emb_det.shape[1]
    y_all = torch.argmax(label.to(device), dim=-1)
    xent = nn.CrossEntropyLoss()

    metrics = {}
    emb_np = emb_det.cpu().numpy()
    true_labels = y_all.cpu().numpy()
    nmi_list, ari_list = [], []
    for km_seed in range(10):
        km = KMeans(n_clusters=nb_classes, random_state=42 + km_seed, n_init=10)
        y_pred = km.fit_predict(emb_np)
        nmi_list.append(float(normalized_mutual_info_score(true_labels, y_pred, average_method="arithmetic")))
        ari_list.append(float(adjusted_rand_score(true_labels, y_pred)))
    metrics["nmi"] = float(np.mean(nmi_list))
    metrics["nmi_std"] = float(np.std(nmi_list))
    metrics["ari"] = float(np.mean(ari_list))
    metrics["ari_std"] = float(np.std(ari_list))

    for idx_s, r in enumerate(ratios):
        tr_idx = idx_train[idx_s].to(device)
        va_idx = idx_val[idx_s].to(device)
        te_idx = idx_test[idx_s].to(device)

        x_tr, y_tr = emb_det[tr_idx], y_all[tr_idx]
        x_va, y_va = emb_det[va_idx], y_all[va_idx]
        x_te, y_te = emb_det[te_idx], y_all[te_idx]
        y_te_np = y_te.cpu().numpy()

        macro_f1s, micro_f1s, aucs = [], [], []
        for _ in range(n_runs):
            log = LogReg(hidden_dim, nb_classes).to(device)
            opt = torch.optim.Adam(log.parameters(), lr=eva_lr, weight_decay=0.0)
            best_val_acc = -1.0
            best_state = None
            wait = 0
            for _ep in range(500):
                log.train()
                opt.zero_grad()
                loss = xent(log(x_tr), y_tr)
                loss.backward()
                opt.step()

                log.eval()
                with torch.no_grad():
                    val_acc = float((torch.argmax(log(x_va), dim=1) == y_va).float().mean().item())
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = copy.deepcopy(log.state_dict())
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        break
            log.load_state_dict(best_state)
            log.eval()
            with torch.no_grad():
                te_logits = log(x_te)
                te_preds = torch.argmax(te_logits, dim=1).cpu().numpy()
                te_proba = softmax(te_logits, dim=1).cpu().numpy()
            macro_f1s.append(float(f1_score(y_te_np, te_preds, average="macro")))
            micro_f1s.append(float(f1_score(y_te_np, te_preds, average="micro")))
            aucs.append(float(roc_auc_score(y_te_np, te_proba, multi_class="ovr")))

        metrics[f"ma_{r}"] = float(np.mean(macro_f1s))
        metrics[f"mi_{r}"] = float(np.mean(micro_f1s))
        metrics[f"auc_{r}"] = float(np.mean(aucs))
    return metrics


def evaluate_native(embeds, label, idx_train, idx_val, idx_test, nb_classes, device, eva_lr, eva_wd, ratios=(20, 40, 60)):
    """ASHGCL official evaluation protocol (20 runs x 200 iters, dataset eva_lr)."""
    emb_det = embeds.detach().to(device)
    hid = emb_det.shape[1]
    y_all = torch.argmax(label.to(device), dim=-1)
    xent = nn.CrossEntropyLoss()
    res = {}
    for idx_s, r in enumerate(ratios):
        x_tr, y_tr = emb_det[idx_train[idx_s]], y_all[idx_train[idx_s]]
        x_va, y_va = emb_det[idx_val[idx_s]], y_all[idx_val[idx_s]]
        x_te, y_te = emb_det[idx_test[idx_s]], y_all[idx_test[idx_s]]
        y_va_np = y_va.cpu().numpy()
        y_te_np = y_te.cpu().numpy()

        ma_list, mi_list, auc_list = [], [], []
        for _ in range(20):
            log = LogReg(hid, nb_classes).to(device)
            opt = torch.optim.Adam(log.parameters(), lr=eva_lr, weight_decay=eva_wd)
            val_ma, val_mi, te_ma, te_mi, logits_list = [], [], [], [], []
            for _it in range(200):
                log.train()
                opt.zero_grad()
                loss = xent(log(x_tr), y_tr)
                loss.backward()
                opt.step()

                log.eval()
                with torch.no_grad():
                    vp = torch.argmax(log(x_va), dim=1).cpu().numpy()
                    tl = log(x_te)
                    tp = torch.argmax(tl, dim=1).cpu().numpy()
                val_ma.append(f1_score(y_va_np, vp, average="macro"))
                val_mi.append(f1_score(y_va_np, vp, average="micro"))
                te_ma.append(f1_score(y_te_np, tp, average="macro"))
                te_mi.append(f1_score(y_te_np, tp, average="micro"))
                logits_list.append(tl)

            idx_ma = int(np.argmax(val_ma))
            idx_mi = int(np.argmax(val_mi))
            ma_list.append(float(te_ma[idx_ma]))
            mi_list.append(float(te_mi[idx_mi]))
            proba = softmax(logits_list[idx_mi], dim=1).cpu().numpy()
            auc_list.append(float(roc_auc_score(y_te_np, proba, multi_class="ovr")))

        res[f"native_ma_{r}"] = float(np.mean(ma_list))
        res[f"native_mi_{r}"] = float(np.mean(mi_list))
        res[f"native_auc_{r}"] = float(np.mean(auc_list))
    return res


def run_dataset_seed(dataset: str, seed: int, device: torch.device, log_dir: str):
    cfg = OFFICIAL_CFG[dataset]
    set_all_seeds(seed)

    nei_index, feats, mps, pos, label, idx_train, idx_val, idx_test = load_data(
        cfg["dataset"], cfg["ratio"], cfg["type_num"]
    )
    similarity_matrix = generate_similarity_matrix(feats[0], cfg["fsthreshold"])
    nb_classes = label.shape[-1]
    feats_dim_list = [f.shape[1] for f in feats]
    P = int(len(mps))

    model = ASHGCL(
        cfg["hidden_dim"], feats_dim_list, cfg["feat_drop"], cfg["attn_drop"],
        P, cfg["sample_rate"], cfg["nei_num"], cfg["tau"], cfg["lam"], cfg["fslayers"], cfg["dataset"]
    ).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["l2_coef"])

    feats = [f.to(device) for f in feats]
    mps = [m.to(device) for m in mps]
    pos = pos.to(device)
    label = label.to(device)
    idx_train = [i.to(device) for i in idx_train]
    idx_val = [i.to(device) for i in idx_val]
    idx_test = [i.to(device) for i in idx_test]
    similarity_matrix = similarity_matrix.to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_loss = 1e9
    best_epoch = 0
    best_state = None
    cnt_wait = 0
    loss_curve = []

    t0 = time.time()
    for epoch in range(cfg["nb_epochs"]):
        model.train()
        optimiser.zero_grad()
        loss = model(feats, pos, mps, nei_index, similarity_matrix, cfg["weights"], cfg["fslayers"])
        loss_val = float(loss.detach().cpu().item())
        loss_curve.append(round(loss_val, 5))

        if loss_val < best_loss:
            best_loss = loss_val
            best_epoch = epoch
            cnt_wait = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            cnt_wait += 1

        if cnt_wait == cfg["patience"]:
            break
        loss.backward()
        optimiser.step()

    train_time = time.time() - t0
    peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        embeds = model.get_embeds(feats, mps)

    eval_t0 = time.time()
    u_metrics = evaluate_unified(embeds, label, idx_train, idx_val, idx_test, nb_classes, device)
    n_metrics = evaluate_native(embeds, label, idx_train, idx_val, idx_test, nb_classes, device, cfg["eva_lr"], cfg["eva_wd"])
    eval_time = time.time() - eval_t0

    rec = {
        "timestamp": datetime.datetime.now().isoformat(),
        "model": "ASHGCL (Information Fusion 2025)",
        "repo": "https://github.com/HaobingLiu/ASHGCL",
        "dataset": dataset,
        "seed": seed,
        "config": cfg,
        "epochs_run": len(loss_curve),
        "best_epoch": best_epoch,
        "best_loss": round(best_loss, 5),
        "train_time_s": round(train_time, 3),
        "eval_time_s": round(eval_time, 3),
        "avg_epoch_time_s": round(train_time / max(1, len(loss_curve)), 4),
        "peak_mem_mb": round(peak_mem_mb, 2),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "metrics_unified": u_metrics,
        "metrics_native": n_metrics,
        "loss_curve_tail20": loss_curve[-20:],
    }
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"ashgcl_{dataset}_seed{seed}.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)

    print(
        f"[ASHGCL | {dataset.upper():4s} | s={seed}] ep={len(loss_curve):4d}(b={best_epoch:4d}) "
        f"t={train_time:5.1f}s mem={peak_mem_mb:6.1f}MB | "
        f"Unified: Ma20={u_metrics['ma_20']*100:.2f} Mi20={u_metrics['mi_20']*100:.2f} AUC20={u_metrics['auc_20']*100:.2f} "
        f"NMI={u_metrics['nmi']*100:.2f} ARI={u_metrics['ari']*100:.2f} | "
        f"Native: Ma20={n_metrics['native_ma_20']*100:.2f}",
        flush=True,
    )
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["acm", "dblp"], choices=["acm", "dblp"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[3407, 42, 2025])
    parser.add_argument("--log_dir", type=str, default="../logs")
    parser.add_argument("--out_csv", type=str, default="../results/baseline_ashgcl.csv")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== ASHGCL Unified Runner | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) | torch={torch.__version__} ===", flush=True)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fieldnames = [
        "model", "dataset", "seed", "epochs_run", "best_epoch", "train_time_s", "avg_epoch_time_s", "peak_mem_mb",
        "ma_20", "mi_20", "auc_20", "ma_40", "mi_40", "auc_40", "ma_60", "mi_60", "auc_60",
        "nmi", "ari",
        "native_ma_20", "native_mi_20", "native_auc_20",
        "native_ma_40", "native_mi_40", "native_auc_40",
        "native_ma_60", "native_mi_60", "native_auc_60",
    ]
    rows = []
    for ds in args.datasets:
        for seed in args.seeds:
            r = run_dataset_seed(ds, seed, device, args.log_dir)
            um = r["metrics_unified"]
            nm = r["metrics_native"]
            rows.append({
                "model": "ASHGCL",
                "dataset": ds,
                "seed": seed,
                "epochs_run": r["epochs_run"],
                "best_epoch": r["best_epoch"],
                "train_time_s": r["train_time_s"],
                "avg_epoch_time_s": r["avg_epoch_time_s"],
                "peak_mem_mb": r["peak_mem_mb"],
                "ma_20": round(um["ma_20"] * 100, 4),
                "mi_20": round(um["mi_20"] * 100, 4),
                "auc_20": round(um["auc_20"] * 100, 4),
                "ma_40": round(um["ma_40"] * 100, 4),
                "mi_40": round(um["mi_40"] * 100, 4),
                "auc_40": round(um["auc_40"] * 100, 4),
                "ma_60": round(um["ma_60"] * 100, 4),
                "mi_60": round(um["mi_60"] * 100, 4),
                "auc_60": round(um["auc_60"] * 100, 4),
                "nmi": round(um["nmi"] * 100, 4),
                "ari": round(um["ari"] * 100, 4),
                "native_ma_20": round(nm["native_ma_20"] * 100, 4),
                "native_mi_20": round(nm["native_mi_20"] * 100, 4),
                "native_auc_20": round(nm["native_auc_20"] * 100, 4),
                "native_ma_40": round(nm["native_ma_40"] * 100, 4),
                "native_mi_40": round(nm["native_mi_40"] * 100, 4),
                "native_auc_40": round(nm["native_auc_40"] * 100, 4),
                "native_ma_60": round(nm["native_ma_60"] * 100, 4),
                "native_mi_60": round(nm["native_mi_60"] * 100, 4),
                "native_auc_60": round(nm["native_auc_60"] * 100, 4),
            })

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"[Done] Saved {len(rows)} rows to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
