"""
Location-aware sampling strategy from GC-HGNN
Uses MetaPath2Vec to generate location-aware positive samples
"""
import torch
import scipy.sparse as sp
import numpy as np
from sklearn.preprocessing import normalize
from collections import defaultdict


def dgl_to_pyg_edge_index_dict(dgl_graph, category):
    """
    Convert DGL heterogeneous graph to PyG edge_index_dict format for MetaPath2Vec
    :param dgl_graph: DGL heterogeneous graph
    :param category: target node type
    :return: edge_index_dict, processed_metapaths
    """
    edge_index_dict = {}
    processed_metapaths = []
    
    # Extract edges for each metapath
    # For each metapath graph in gs, we need to convert it to PyG format
    # Since GTC uses metapath adjacency matrices, we'll create edge_index from them
    
    # Get all edge types
    canonical_etypes = dgl_graph.canonical_etypes
    
    # Create edge_index_dict for PyG MetaPath2Vec
    for srctype, etype, dsttype in canonical_etypes:
        # Get edge indices
        src, dst = dgl_graph.edges(etype=etype)
        
        # Create PyG format edge_index
        edge_index_dict[(srctype, etype, dsttype)] = torch.stack([src, dst])
        
        # Add reverse edge
        edge_index_dict[(dsttype, etype + '_rev', srctype)] = torch.stack([dst, src])
        
        # Add to metapaths
        processed_metapaths.append((srctype, etype, dsttype))
        processed_metapaths.append((dsttype, etype + '_rev', srctype))
    
    return edge_index_dict, processed_metapaths


def get_location_aware_pos(target_emb, La_pos_num=1):
    """
    Generate location-aware positive samples based on MetaPath2Vec embeddings
    :param target_emb: Node embeddings from MetaPath2Vec (N, emb_dim)
    :param La_pos_num: Number of top-K similar nodes to select as positive samples
    :return: La_pos sparse matrix (N, N)
    """
    f = target_emb
    f_norm = torch.norm(f, dim=-1, keepdim=True)
    
    # Calculate cosine similarity matrix
    sim = torch.mm(f, f.t()) / (torch.mm(f_norm, f_norm.t()) + 1e-8)
    sim = torch.exp(sim)  # Apply exp for better separation
    
    # Select top-K similar nodes as positive samples
    top_k_values, top_k_indices = torch.topk(sim, La_pos_num, dim=1)
    
    # Create positive sample matrix
    La_pos = torch.zeros_like(sim)
    La_pos.scatter_(1, top_k_indices, 1)
    
    # Convert to sparse matrix
    La_pos_sparse = sp.coo_matrix(La_pos.cpu().numpy())
    
    return La_pos_sparse


def get_semantic_aware_pos(meta_path_adjs, Sa_pos_num=5):
    """
    Generate semantic-aware positive samples based on metapath adjacency matrices
    :param meta_path_adjs: Dictionary of metapath adjacency matrices
    :param Sa_pos_num: Number of top-K neighbors to select
    :return: Sa_pos sparse matrix (N, N)
    """
    # Normalize and combine metapath adjacency matrices
    combined_adj = None
    for mp_name, adj in meta_path_adjs.items():
        if isinstance(adj, torch.Tensor):
            adj_np = adj.cpu().numpy()
        else:
            adj_np = adj.to_dense().cpu().numpy() if adj.is_sparse else adj.cpu().numpy()
        
        # Normalize
        adj_norm = normalize(adj_np, axis=1, norm='l1')
        
        if combined_adj is None:
            combined_adj = adj_norm
        else:
            combined_adj += adj_norm
    
    # Select top-K neighbors
    combined_adj_tensor = torch.FloatTensor(combined_adj)
    top_k_values, top_k_indices = torch.topk(combined_adj_tensor, Sa_pos_num, dim=1)
    
    # Create positive sample matrix
    Sa_pos = torch.zeros_like(combined_adj_tensor)
    Sa_pos.scatter_(1, top_k_indices, 1)
    
    # Convert to sparse matrix
    Sa_pos_sparse = sp.coo_matrix(Sa_pos.cpu().numpy())
    
    return Sa_pos_sparse


# Import existing functions from data_tools
from .data_tools import sparse_mx_to_torch_sparse_tensor, preprocess_features
from tqdm import tqdm


def metapath2vec_train(args, model, epoch, device):
    """
    Train MetaPath2Vec model
    Adapted from GC-HGNN
    """
    for e in tqdm(range(epoch), desc="Metapath2vec Training"):
        loader = model.loader(batch_size=args.pre_batch_size, shuffle=True)
        optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=args.pre_lr)
        model.to(device)
        model.train()

        total_loss = 0
        for i, (pos_rw, neg_rw) in enumerate(loader):
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
    return model
