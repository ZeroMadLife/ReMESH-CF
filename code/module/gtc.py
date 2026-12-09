import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import numpy as np

from .contrast import Contrast
from .hard_contrast import HardContrast
from .transformer_model import TransformerModel
from .gnn_encoder import GNN_encoder
from .autocoder import Autoencoder


def sce_loss(x, y, eta=3):
    """
    SCE (Scaled Cosine Error) loss for intra-view contrast
    L_intra = (1 - sim(H_i^Phi1, H_i^Phi2))^eta
    """
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    loss = (1 - (x * y).sum(dim=-1)).pow_(eta)
    loss = loss.mean()
    return loss


def apply_mask(x, mask_rate=0.2, mask_mode='node'):
    """
    Apply masking to input features
    mask_mode: 'node' (mask entire node features) or 'feature' (mask individual features)
    Returns: masked features, mask indices
    """
    if mask_rate <= 0:
        return x, None
    
    num_nodes = x.shape[0]
    num_mask = int(num_nodes * mask_rate)
    
    if mask_mode == 'node':
        # Mask entire nodes
        perm = torch.randperm(num_nodes, device=x.device)
        mask_nodes = perm[:num_mask]
        keep_nodes = perm[num_mask:]
        
        x_masked = x.clone()
        x_masked[mask_nodes] = 0.0
        
        return x_masked, mask_nodes
    else:
        # Mask individual features (random feature masking)
        mask = torch.rand_like(x) > mask_rate
        x_masked = x * mask.float()
        return x_masked, mask


class GTC(nn.Module):

    def __init__(self, hidden_dim, feats_dim_list, feat_drop, P, tau, lam, t_hops, t_n_class, t_input_dim, t_pe_dim,
                 t_n_layers, t_num_heads, t_dropout_rate, t_attention_dropout_rate, rel_names, category=None,
                 gnn_branch_layer_num=2, gs=None, encoder='GCN', decoder='GAT', han_num_heads=1, 
                 enc_num_layer=1, dec_num_layer=1, mask_rate=0.3, remask_rate=0.5, num_remasking=1,
                 alpha=1.0, beta=1.0, eta=3, use_hard_neg=False, mask_mode='node'):

        """
        The GTC model class~
        :param hidden_dim: the dimension of the hidden layers
        :param feats_dim_list: the feature list of the input nodes,sometimes for many type nodes
        :param feat_drop: the drop ratio of ,can be 0
        :param attn_drop:
        :param P: meta paths
        :param sample_rate: /
        :param nei_num: /
        :param tau:
        :param lam:
        :param device:
        :param t_hops:
        :param t_n_class:
        :param t_input_dim:
        :param t_pe_dim:
        :param t_n_layers:
        :param t_num_heads:
        :param t_ffn_dim:
        :param t_dropout_rate:
        :param t_attention_dropout_rate:
        :param rel_names:
        :param category:
        """

        super(GTC, self).__init__()
        self.hidden_dim = hidden_dim
        self.category = category
        self.rel_names = rel_names
        self.gnn_branch_layer_num = gnn_branch_layer_num
        self.t_hops = t_hops
        self.feats_dim_list = feats_dim_list
        self.t_n_class = t_n_class
        self.t_input_dim = t_input_dim
        self.t_pe_dim = t_pe_dim
        self.t_n_layers = t_n_layers
        self.t_num_heads = t_num_heads
        self.t_dropout_rate = t_dropout_rate
        self.t_attention_dropout_rate = t_attention_dropout_rate
        self.feat_drop_rate = feat_drop
        self.tau = tau
        self.lam = lam
        self.alpha = alpha  # Weight for generative loss
        self.beta = beta     # Weight for intra-view loss
        self.eta = eta       # Scaling factor for SCE loss
        self.use_hard_neg = use_hard_neg
        self.mask_rate = mask_rate
        self.mask_mode = mask_mode

        self.category = category
        self.rel_names = rel_names
        self.fc_list = nn.ModuleList([nn.Linear(feats_dim, self.hidden_dim, bias=True)
                                      for feats_dim in feats_dim_list])
        for fc in self.fc_list:
            nn.init.xavier_normal_(fc.weight, gain=1.414)
        if feat_drop > 0:
            self.feat_drop = nn.Dropout(feat_drop)
        else:
            self.feat_drop = lambda x: x
        # hops view encoder
        # transformer blocks for different metapaths
        self.transformer_list = nn.ModuleList([TransformerModel(hops=t_hops,
                                                                n_class=t_n_class,
                                                                input_dim=t_input_dim,
                                                                pe_dim=t_pe_dim,
                                                                n_layers=t_num_heads,
                                                                num_heads=t_n_layers,
                                                                hidden_dim=self.hidden_dim,
                                                                ffn_dim=self.hidden_dim,
                                                                dropout_rate=t_dropout_rate,
                                                                attention_dropout_rate=t_attention_dropout_rate)
                                               for i in range(P)])

        self.att_embeddings_proj = nn.Linear(int(self.hidden_dim / 2), self.hidden_dim)
        nn.init.xavier_normal_(self.att_embeddings_proj.weight, gain=1.414)

        self.sematic_attention = Attention(hidden_dim=self.hidden_dim, attn_drop=t_attention_dropout_rate)
        # graph schema view encoder
        self.gnn_branch = GNN_encoder(in_feats=self.hidden_dim, hid_feats=self.hidden_dim * 2,
                                      out_feats=self.hidden_dim,
                                      rel_names=self.rel_names, layer_nums=gnn_branch_layer_num,
                                      category=self.category)

        # contrast task
        self.contrast = Contrast(self.hidden_dim, tau, lam)
        
        # Hard contrast for improved co-contrastive loss
        if use_hard_neg:
            self.hard_contrast = HardContrast(self.hidden_dim, tau=min(tau, 0.4), lam=lam)
        else:
            self.hard_contrast = None
        
        # Decoder for generative reconstruction
        # Decoder: MLP to reconstruct original features from transformer output
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ELU(),
            nn.Dropout(feat_drop),
            nn.Linear(hidden_dim * 2, t_input_dim)
        )
        
        # HANLayer for third view (metapath-based aggregation)
        self.gs = gs  # metapath graphs list
        if gs is not None:
            self.han_layer = HANLayer(
                num_meta_paths=P, 
                in_size=hidden_dim, 
                out_size=hidden_dim, 
                encoder=encoder, 
                decoder=decoder, 
                num_heads=han_num_heads,
                feat_drop=feat_drop, 
                attn_drop=t_attention_dropout_rate, 
                enc_num_layer=enc_num_layer, 
                dec_num_layer=dec_num_layer, 
                mask_rate=mask_rate,
                remask_rate=remask_rate, 
                num_remasking=num_remasking
            )
            # meta-path fusion for third view
            self.semantic_attention = SemanticAttention(in_size=hidden_dim, hidden_size=hidden_dim)

    def forward(self, g, feats, multi_hop_features, pos, mini_batch_flag=False, gs=None, key=None, output_nodes=None, 
                original_features=None, hard_neg=None):  # p a s

        h_all = {}
        for i, node_key in enumerate(feats.keys()):
            h_all[node_key] = F.elu(self.feat_drop(self.fc_list[i](feats[node_key])))

        # Store original features for reconstruction loss (before masking)
        if original_features is None:
            # Use feats[key] as original features for reconstruction
            if key is not None and key in feats:
                original_features = feats[key]
            else:
                original_features = None
        
        # Apply mask to features before Transformer (masking at Hop2Token stage)
        # For now, we'll mask at the node level (mask entire nodes' features)
        masked_multi_hop_features = []
        mask_indices_list = []
        
        if self.mask_rate > 0:
            for mp_feat in multi_hop_features:
                # mp_feat shape: (num_nodes, num_hops, feature_dim)
                num_nodes = mp_feat.shape[0]
                num_mask = int(num_nodes * self.mask_rate)
                
                if num_mask > 0:
                    # Node-level masking: mask entire nodes
                    perm = torch.randperm(num_nodes, device=mp_feat.device)
                    mask_nodes = perm[:num_mask]
                    
                    mp_feat_masked = mp_feat.clone()
                    mp_feat_masked[mask_nodes] = 0.0
                    
                    masked_multi_hop_features.append(mp_feat_masked)
                    mask_indices_list.append(mask_nodes)
                else:
                    masked_multi_hop_features.append(mp_feat)
                    mask_indices_list.append(None)
        else:
            # No masking
            masked_multi_hop_features = multi_hop_features
            mask_indices_list = [None] * len(multi_hop_features)

        # Transformer encoding with masked features
        z_mp_list = []
        z_mp_list_raw = []  # Store raw transformer outputs for intra-loss
        for i in range(len(masked_multi_hop_features)):
            z_mp_raw = self.transformer_list[i](masked_multi_hop_features[i])
            z_mp_proj = self.att_embeddings_proj(z_mp_raw)
            z_mp_list.append(z_mp_proj)
            z_mp_list_raw.append(z_mp_raw)  # Store for intra-loss calculation

        z_transformer = self.sematic_attention(z_mp_list)

        z_gnn = self.gnn_branch(g=g, feat=h_all, mini_batch_flag=mini_batch_flag)

        # Calculate third view h2 using HANLayer
        # Initialize loss variables to ensure they're always defined
        loss_co_contrast = None
        loss_generative = torch.tensor(0.0, device=z_transformer.device)
        loss_intra = torch.tensor(0.0, device=z_transformer.device)
        
        if hasattr(self, 'han_layer') and hasattr(self, 'semantic_attention'):
            # Use gs from parameter if provided, otherwise use self.gs
            metapath_gs = gs if gs is not None else self.gs
            if metapath_gs is not None and key is not None:
                # Ensure metapath_gs is a list (not int or None)
                if not isinstance(metapath_gs, list):
                    # If it's not a list, skip third view calculation
                    metapath_gs = None
                
                if metapath_gs is not None and len(metapath_gs) > 0:
                    # Get the feature for the specific node type
                    h_key = h_all[key] if key in h_all else h_all[self.category]
                    
                    # For mini-batch training, ensure node count matches
                    if mini_batch_flag:
                        # node_subgraph returns nodes in the order of the input node list
                        # So the subgraph nodes should match the order of h_key
                        # Verify the node count matches
                        if len(h_key) != metapath_gs[0].num_nodes():
                            raise ValueError(f"Feature count ({len(h_key)}) doesn't match subgraph node count ({metapath_gs[0].num_nodes()})")
                    
                    # Compute metapath-based embeddings
                    h2_list = self.han_layer(metapath_gs, h_key)
                    
                    # Stack and fuse metapath embeddings
                    semantic_h = torch.stack(h2_list, dim=1)
                    z_han_all = self.semantic_attention(semantic_h)
                    
                    # For mini-batch training, extract only output_nodes subset
                    if mini_batch_flag and output_nodes is not None:
                        # output_nodes are the original node IDs in the full graph
                        # We need to find their indices in the subgraph
                        if len(metapath_gs) > 0 and dgl.NID in metapath_gs[0].ndata:
                            # Get the mapping from subgraph node index to original node ID
                            subgraph_nids = metapath_gs[0].ndata[dgl.NID]
                            # Create mapping from original node ID to subgraph index
                            nid_to_idx = {int(nid.item()): idx for idx, nid in enumerate(subgraph_nids)}
                            # Get indices of output_nodes in the subgraph
                            if isinstance(output_nodes, torch.Tensor):
                                output_nodes_list = output_nodes.cpu().numpy().tolist()
                            else:
                                output_nodes_list = list(output_nodes)
                            output_indices = [nid_to_idx[int(nid)] for nid in output_nodes_list if int(nid) in nid_to_idx]
                            output_indices = torch.tensor(output_indices, device=z_han_all.device, dtype=torch.long)
                            # Extract only output_nodes embeddings
                            z_han = z_han_all[output_indices]
                        else:
                            # Fallback: assume output_nodes are the last len(output_nodes) nodes
                            # This is not ideal but should work if node_subgraph preserves order
                            num_output = len(output_nodes) if isinstance(output_nodes, torch.Tensor) else len(list(output_nodes))
                            z_han = z_han_all[-num_output:]
                    else:
                        z_han = z_han_all
                    
                    # ========== Loss 1: Improved Hard Negative Co-Contrastive Loss ==========
                    # L_Co-Contrast^Hard
                    if self.hard_contrast is not None and self.use_hard_neg:
                        # Use hard contrast for sv <-> hv
                        loss_co_contrast = self.hard_contrast(z_gnn, z_transformer, pos, hard_neg)
                        # Also compute for transformer <-> han and gnn <-> han
                        loss_co_contrast += self.hard_contrast(z_transformer, z_han, pos, hard_neg)
                        loss_co_contrast += self.hard_contrast(z_gnn, z_han, pos, hard_neg)
                    else:
                        # Fallback to standard contrast
                        loss_co_contrast = self.contrast(z_transformer, z_gnn, pos)
                        loss_co_contrast += self.contrast(z_transformer, z_han, pos)
                        loss_co_contrast += self.contrast(z_gnn, z_han, pos)
                    
                    # ========== Loss 2: Generative Regularization Loss ==========
                    # L_Generative: Reconstruct original features from transformer output
                    loss_generative = torch.tensor(0.0, device=z_transformer.device)
                    if len(mask_indices_list) > 0 and mask_indices_list[0] is not None:
                        mask_idx = mask_indices_list[0]
                        if mask_idx is not None and len(mask_idx) > 0 and mask_idx.max() < len(z_transformer):
                            # Decode transformer output to reconstruct features
                            # z_transformer shape: (num_nodes, hidden_dim)
                            x_recon = self.decoder(z_transformer)  # (num_nodes, t_input_dim)
                            
                            # Get original features for masked nodes only
                            # Use the category node's original features
                            if key is not None and key in feats:
                                x_orig = feats[key]  # Original node features
                            elif original_features is not None:
                                # Fallback: use provided original_features
                                if isinstance(original_features, torch.Tensor):
                                    x_orig = original_features
                                else:
                                    x_orig = original_features[0] if len(original_features) > 0 else None
                            else:
                                x_orig = None
                            
                            if x_orig is not None:
                                # Ensure dimensions match
                                if x_recon.shape[1] != x_orig.shape[1]:
                                    # Project to match dimensions
                                    if x_recon.shape[1] > x_orig.shape[1]:
                                        x_recon = x_recon[:, :x_orig.shape[1]]
                                    else:
                                        x_orig = x_orig[:, :x_recon.shape[1]]
                                
                                # Calculate MSE loss only on masked nodes
                                if mask_idx.max() < len(x_recon) and mask_idx.max() < len(x_orig):
                                    x_recon_masked = x_recon[mask_idx]
                                    x_orig_masked = x_orig[mask_idx]
                                    loss_generative = F.mse_loss(x_recon_masked, x_orig_masked)
                    
                    # ========== Loss 3: Intra-View Hierarchical Contrast Loss ==========
                    # L_Intra: Consistency between different metapath transformer outputs
                    loss_intra = torch.tensor(0.0, device=z_transformer.device)
                    if len(z_mp_list_raw) >= 2:
                        # Calculate SCE loss between different metapath outputs
                        if len(z_mp_list_raw) == 2:
                            loss_intra = sce_loss(z_mp_list_raw[0], z_mp_list_raw[1], eta=self.eta)
                        elif len(z_mp_list_raw) >= 3:
                            loss1 = sce_loss(z_mp_list_raw[0], z_mp_list_raw[1], eta=self.eta)
                            loss2 = sce_loss(z_mp_list_raw[0], z_mp_list_raw[2], eta=self.eta)
                            loss3 = sce_loss(z_mp_list_raw[1], z_mp_list_raw[2], eta=self.eta)
                            loss_intra = loss1 + loss2 + loss3
                            # loss_intra = loss1 + loss2
                    
                    # ========== Total Loss ==========
                    # L_Total = L_Co-Contrast^Hard + alpha * L_Generative + beta * L_Intra
                    loss = loss_co_contrast + self.alpha * loss_generative + self.beta * loss_intra
                else:
                    # metapath_gs is None or empty list, fallback to two-view contrastive learning
                    loss_co_contrast = self.contrast(z_transformer, z_gnn, pos)
                    loss = loss_co_contrast + self.alpha * loss_generative + self.beta * loss_intra
            else:
                # metapath_gs is None or key is None, fallback to two-view contrastive learning
                loss_co_contrast = self.contrast(z_transformer, z_gnn, pos)
                loss = loss_co_contrast + self.alpha * loss_generative + self.beta * loss_intra
        else:
            # No han_layer, fallback to two-view contrastive learning
            loss_co_contrast = self.contrast(z_transformer, z_gnn, pos)
            loss = loss_co_contrast + self.alpha * loss_generative + self.beta * loss_intra
        
        return loss

    def get_gnn_embeds(self, g, feat, mini_batch_flag):
        h_all = {}
        for i, node_key in enumerate(feat.keys()):
            h_all[node_key] = F.elu(self.feat_drop(self.fc_list[i](feat[node_key])))
        z_gnn = self.gnn_branch(g=g, feat=h_all, mini_batch_flag=mini_batch_flag)
        return z_gnn

    def get_embeds(self, multi_hop_features):
        z_mp_list = []
        for i in range(len(multi_hop_features)):
            z_mp_list.append(self.att_embeddings_proj(self.transformer_list[i](multi_hop_features[i])))
        z_mp = self.sematic_attention(z_mp_list)
        return z_mp.detach()
    
    def get_han_embeds(self, feats, gs, key):
        """
        Get embeddings from HANLayer (third view)
        :param feats: node features dictionary
        :param gs: metapath graphs list
        :param key: node type key for features
        :return: h2 embeddings
        """
        if not hasattr(self, 'han_layer') or not hasattr(self, 'semantic_attention'):
            raise ValueError("HANLayer is not initialized. Please provide gs parameter when initializing GTC model.")
        
        h_all = {}
        for i, node_key in enumerate(feats.keys()):
            h_all[node_key] = F.elu(self.feat_drop(self.fc_list[i](feats[node_key])))
        
        h_key = h_all[key] if key in h_all else h_all[self.category]
        h2_list = self.han_layer(gs, h_key)
        semantic_h = torch.stack(h2_list, dim=1)
        z_han = self.semantic_attention(semantic_h)
        return z_han.detach()
    
    def get_all_embeds(self, g, feats, multi_hop_features, mini_batch_flag=False, gs=None, key=None):
        """
        Get embeddings from all three views
        :return: z_transformer, z_gnn, z_han
        """
        z_transformer = self.get_embeds(multi_hop_features)
        z_gnn = self.get_gnn_embeds(g, feats, mini_batch_flag)
        
        if gs is not None and key is not None:
            z_han = self.get_han_embeds(feats, gs, key)
            return z_transformer, z_gnn, z_han
        else:
            return z_transformer, z_gnn, None


class Attention(nn.Module):
    def __init__(self, hidden_dim, attn_drop):
        super(Attention, self).__init__()
        self.fc = nn.Linear(hidden_dim, hidden_dim, bias=True)
        nn.init.xavier_normal_(self.fc.weight, gain=1.414)

        self.tanh = nn.Tanh()
        self.att = nn.Parameter(torch.empty(size=(1, hidden_dim)), requires_grad=True)
        nn.init.xavier_normal_(self.att.data, gain=1.414)

        self.softmax = nn.Softmax()
        if attn_drop:
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            self.attn_drop = lambda x: x

    def forward(self, embeds):
        beta = []
        attn_curr = self.attn_drop(self.att)
        for embed in embeds:
            sp = self.tanh(self.fc(embed)).mean(dim=0)
            beta.append(attn_curr.matmul(sp.t()))
        beta = torch.cat(beta, dim=-1).view(-1)
        beta = self.softmax(beta)
        # print("mp ", beta.data.cpu().numpy())  # semantic attention
        z_mp = 0
        for i in range(len(embeds)):
            z_mp += embeds[i] * beta[i]
        return z_mp


# Semantic attention in the metapath-based aggregation (the same as that in the HAN)
class SemanticAttention(nn.Module):
    def __init__(self, in_size, hidden_size):
        super(SemanticAttention, self).__init__()

        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False),
        )

    def forward(self, z):
        w = self.project(z).mean(0)  # (M, 1)
        beta = torch.softmax(w, dim=0)  # (M, 1)
        beta = beta.expand((z.shape[0],) + beta.shape)  # (N, M, 1)

        return (beta * z).sum(1)  # (N, D * K)


# Metapath-based aggregation (the same as the HANLayer)
class HANLayer(nn.Module):
    def __init__(
        self, num_meta_paths, in_size, out_size, encoder, decoder, num_heads, feat_drop,
            attn_drop, enc_num_layer, dec_num_layer, mask_rate, remask_rate, num_remasking
    ):
        super(HANLayer, self).__init__()

        # One GAT layer for each meta path based adjacency matrix
        self.layers = nn.ModuleList()
        for i in range(num_meta_paths):
            self.layers.append(
                Autoencoder(in_dim=in_size, hidden_dim=out_size, encoder=encoder,decoder=decoder,
                            feat_drop=feat_drop, attn_drop=attn_drop, enc_num_layer=enc_num_layer,
                            dec_num_layer=dec_num_layer, num_heads=num_heads, mask_rate=mask_rate,
                            remask_rate=remask_rate, num_remasking=num_remasking)
            )

    def forward(self, gs, h):
        semantic_embeddings = []
        for i, g in enumerate(gs):
            semantic_embeddings.append(self.layers[i](g, h).flatten(1))
        return semantic_embeddings  # (N, D * K)
