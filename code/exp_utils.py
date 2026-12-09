# -*- coding: utf-8 -*-
"""
Read-only data loader and fast in-memory evaluator for ReMESH / ReMESH-CF experiments.
Strictly NEVER writes to ../data/ (protecting the original GTC data directory).
"""
import copy
import os
import random
import warnings

import dgl
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from torch.nn.functional import softmax
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    roc_auc_score,
)

from self_tools.logreg import LogReg

warnings.filterwarnings("ignore")


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def load_data_readonly(data_name: str, t_hops: int, data_dir: str = "../data/", cache_sub_dir: str = "cache-opensource"):
    """
    Strictly read-only version of data_tools.load_data for acm, dblp, freebase.
    Never saves anything into data_dir or cache_dir.
    """
    cache_dir = os.path.join(data_dir, cache_sub_dir, data_name)
    raw_dir = os.path.join(data_dir, data_name)
    ratio = [20, 40, 60]

    train_idx_list = [torch.LongTensor(np.load(os.path.join(raw_dir, f"train_{r}.npy"))) for r in ratio]
    val_idx_list = [torch.LongTensor(np.load(os.path.join(raw_dir, f"val_{r}.npy"))) for r in ratio]
    test_idx_list = [torch.LongTensor(np.load(os.path.join(raw_dir, f"test_{r}.npy"))) for r in ratio]

    if data_name == "acm":
        het_graph = dgl.load_graphs(os.path.join(raw_dir, "graph.bin"))[0][0]
        h_dict = het_graph.ndata["h"]
        category = "paper"
        meta_path_num = 2
        all_node_idx = torch.arange(0, het_graph.num_nodes(category), dtype=het_graph.idtype)
        multi_hop_features = torch.load(os.path.join(cache_dir, f"multi_hop_features_0_{t_hops}.pt"))
        het_graph.nodes[category].data["multi_hop_feature"] = multi_hop_features
        labels = torch.load(os.path.join(cache_dir, "labels.pt"))
        het_graph.nodes[category].data["label"] = labels
        num_classes = labels.shape[1]
        pos = torch.load(os.path.join(cache_dir, "pos.pt"))
        # Build metapath graphs gs in memory (DGL 1.1.2 compatible; avoids DGL 0.9 gs.pt pickle error)
        num_nodes = het_graph.num_nodes(category)
        gs = []
        for mp_file in ("pap.npz", "psp.npz"):
            mp_path = os.path.join(raw_dir, mp_file)
            if os.path.exists(mp_path):
                mat = sp.load_npz(mp_path).tocoo()
                g_mp = dgl.graph(
                    (torch.from_numpy(mat.row.astype(np.int64)), torch.from_numpy(mat.col.astype(np.int64))),
                    num_nodes=num_nodes,
                )
                g_mp = dgl.add_self_loop(dgl.remove_self_loop(g_mp))
                gs.append(g_mp)
        return het_graph, category, all_node_idx, train_idx_list, val_idx_list, test_idx_list, h_dict, labels, meta_path_num, num_classes, pos, gs

    elif data_name == "dblp":
        category = "author"
        meta_path_num = 3
        het_graph = dgl.load_graphs(os.path.join(cache_dir, "het_graph.bin"))[0][0]
        all_node_idx = torch.arange(0, het_graph.num_nodes(category), dtype=het_graph.idtype)
        h_dict = {"author": torch.load(os.path.join(cache_dir, "h_dict_author.pt")).to_dense()}
        het_graph.nodes[category].data["feature"] = h_dict[category]
        multi_hop_features = torch.load(os.path.join(cache_dir, f"multi_hop_features_0_{t_hops}.pt"))
        het_graph.nodes[category].data["multi_hop_feature"] = multi_hop_features
        labels = torch.load(os.path.join(cache_dir, "labels.pt"))
        num_classes = labels.shape[1]
        pos = torch.load(os.path.join(cache_dir, "pos.pt"))
        gs = []
        num_nodes = het_graph.num_nodes(category)
        for etype in het_graph.etypes:
            src, dst = het_graph.edges(etype=etype)
            g_mp = dgl.graph((src.long(), dst.long()), num_nodes=num_nodes)
            g_mp = dgl.add_self_loop(dgl.remove_self_loop(g_mp))
            gs.append(g_mp)
        return het_graph, category, all_node_idx, train_idx_list, val_idx_list, test_idx_list, h_dict, labels, meta_path_num, num_classes, pos, gs

    elif data_name == "freebase":
        category = "movie"
        meta_path_num = 3
        pos = sparse_mx_to_torch_sparse_tensor(sp.load_npz(os.path.join(raw_dir, "pos.npz")))
        het_graph = dgl.load_graphs(os.path.join(cache_dir, "het_graph.bin"))[0][0]
        all_node_idx = torch.arange(0, het_graph.num_nodes(category), dtype=het_graph.idtype)
        h_dict = {"movie": torch.load(os.path.join(cache_dir, "h_dict_movie.pt")).to_dense()}
        het_graph.nodes[category].data["feature"] = h_dict[category]
        multi_hop_features = torch.load(os.path.join(cache_dir, f"multi_hop_features_0_{t_hops}.pt"))
        het_graph.nodes[category].data["multi_hop_feature"] = multi_hop_features
        labels = torch.load(os.path.join(cache_dir, "labels.pt"))
        num_classes = labels.shape[1]
        gs = []
        num_nodes = het_graph.num_nodes(category)
        for etype in het_graph.etypes:
            src, dst = het_graph.edges(etype=etype)
            g_mp = dgl.graph((src.long(), dst.long()), num_nodes=num_nodes)
            g_mp = dgl.add_self_loop(dgl.remove_self_loop(g_mp))
            gs.append(g_mp)
        return het_graph, category, all_node_idx, train_idx_list, val_idx_list, test_idx_list, h_dict, labels, meta_path_num, num_classes, pos, gs

    else:
        raise ValueError(f"Unsupported dataset: {data_name}")


def evaluate_embeddings(
    emb: torch.Tensor,
    labels: torch.Tensor,
    train_idx_list,
    val_idx_list,
    test_idx_list,
    num_classes: int,
    device: torch.device,
    eva_lr: float = 0.01,
    eva_wd: float = 0.0,
    patience: int = 30,
    n_runs: int = 10,
    ratios=(20, 40, 60),
    compute_clustering: bool = True,
):
    """
    Fast, strictly in-memory evaluation matching original GTC evaluate_for_train protocol:
      - Full-batch LogReg on GPU (identical gradients to batch_size=500 since train sets have <=240 nodes!)
      - 10 independent LogReg runs per split (20/40/60)
      - Records both mean across 10 runs AND best-of-10 (matching original GTC line 285)
      - 10 KMeans clustering runs (computed once per embedding, not redundantly 3x)
    """
    emb_det = emb.detach().to(device)
    hidden_dim = emb_det.shape[1]
    labels_dev = labels.to(device)
    y_all = torch.argmax(labels_dev, dim=-1)
    xent = nn.CrossEntropyLoss()

    metrics = {}

    if compute_clustering:
        emb_np = emb_det.cpu().numpy()
        true_labels = y_all.cpu().numpy()
        nmi_list, ari_list = [], []
        for km_seed in range(10):
            km = KMeans(n_clusters=num_classes, random_state=42 + km_seed, n_init=10)
            y_pred = km.fit_predict(emb_np)
            nmi_list.append(float(normalized_mutual_info_score(true_labels, y_pred, average_method="arithmetic")))
            ari_list.append(float(adjusted_rand_score(true_labels, y_pred)))
        metrics["nmi"] = float(np.mean(nmi_list))
        metrics["nmi_std"] = float(np.std(nmi_list))
        metrics["ari"] = float(np.mean(ari_list))
        metrics["ari_std"] = float(np.std(ari_list))

    for idx_s, r in enumerate(ratios):
        tr_idx = train_idx_list[idx_s].to(device)
        va_idx = val_idx_list[idx_s].to(device)
        te_idx = test_idx_list[idx_s].to(device)

        x_tr, y_tr = emb_det[tr_idx], y_all[tr_idx]
        x_va, y_va = emb_det[va_idx], y_all[va_idx]
        x_te, y_te = emb_det[te_idx], y_all[te_idx]
        y_te_np = y_te.cpu().numpy()

        macro_f1s, micro_f1s, aucs = [], [], []
        for _ in range(n_runs):
            log = LogReg(hidden_dim, num_classes).to(device)
            opt = torch.optim.Adam(log.parameters(), lr=eva_lr, weight_decay=eva_wd)
            best_val_acc = -1.0
            best_state = None
            wait = 0
            for _ep in range(500):
                log.train()
                opt.zero_grad()
                logits = log(x_tr)
                loss = xent(logits, y_tr)
                loss.backward()
                opt.step()

                log.eval()
                with torch.no_grad():
                    val_preds = torch.argmax(log(x_va), dim=1)
                    val_acc = float((val_preds == y_va).float().mean().item())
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
            if num_classes <= 2:
                aucs.append(float(roc_auc_score(y_te_np, te_proba[:, 1])))
            else:
                aucs.append(float(roc_auc_score(y_te_np, te_proba, multi_class="ovr")))

        best_i = int(np.argmax(macro_f1s))
        metrics[f"ma_{r}"] = float(np.mean(macro_f1s))
        metrics[f"mi_{r}"] = float(np.mean(micro_f1s))
        metrics[f"auc_{r}"] = float(np.mean(aucs))
        metrics[f"ma_{r}_best10"] = float(macro_f1s[best_i])
        metrics[f"mi_{r}_best10"] = float(micro_f1s[best_i])
        metrics[f"auc_{r}_best10"] = float(aucs[best_i])

    return metrics


def quick_val_macro_f1(emb: torch.Tensor, labels: torch.Tensor, train_idx, val_idx, num_classes: int, device: torch.device):
    """Fast 1-run LogReg validation Macro-F1 for tracking convergence curves."""
    emb_det = emb.detach().to(device)
    y_all = torch.argmax(labels.to(device), dim=-1)
    x_tr, y_tr = emb_det[train_idx.to(device)], y_all[train_idx.to(device)]
    x_va, y_va = emb_det[val_idx.to(device)], y_all[val_idx.to(device)]
    log = LogReg(emb_det.shape[1], num_classes).to(device)
    opt = torch.optim.Adam(log.parameters(), lr=0.01, weight_decay=0.0)
    xent = nn.CrossEntropyLoss()
    best_f1 = 0.0
    for _ in range(150):
        log.train()
        opt.zero_grad()
        loss = xent(log(x_tr), y_tr)
        loss.backward()
        opt.step()
    log.eval()
    with torch.no_grad():
        preds = torch.argmax(log(x_va), dim=1).cpu().numpy()
    best_f1 = float(f1_score(y_va.cpu().numpy(), preds, average="macro"))
    return best_f1
