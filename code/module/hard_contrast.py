import torch
import torch.nn as nn
import torch.nn.functional as F


class HardContrast(nn.Module):
    """
    Improved hard negative sample co-contrastive loss
    L_Co-Contrast^Hard with location-aware sampling
    """
    def __init__(self, hidden_dim, tau=0.3, lam=0.5):
        super(HardContrast, self).__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.tau = tau  # Temperature, suggested 0.2-0.4
        self.lam = lam
        for model in self.proj:
            if isinstance(model, nn.Linear):
                nn.init.xavier_normal_(model.weight, gain=1.414)

    def sim(self, z1, z2):
        """Cosine similarity"""
        z1_norm = torch.norm(z1, dim=-1, keepdim=True)
        z2_norm = torch.norm(z2, dim=-1, keepdim=True)
        dot_numerator = torch.mm(z1, z2.t())
        dot_denominator = torch.mm(z1_norm, z2_norm.t())
        sim_matrix = torch.exp(dot_numerator / (dot_denominator + 1e-8) / self.tau)
        return sim_matrix

    def forward(self, z_sv, z_hv, pos, hard_neg=None):
        """
        Hard negative co-contrastive loss
        :param z_sv: Graph Schema View embeddings (N, hidden_dim)
        :param z_hv: Hops View embeddings (N, hidden_dim)
        :param pos: Positive sample matrix (sparse tensor or list [La_pos, Sa_pos])
        :param hard_neg: Hard negative samples indices (optional)
        :return: loss value
        """
        z_proj_sv = self.proj(z_sv)
        z_proj_hv = self.proj(z_hv)
        
        # Similarity matrix
        sim_matrix = self.sim(z_proj_sv, z_proj_hv)
        
        # Handle pos: can be a single tensor or a list [La_pos, Sa_pos]
        if isinstance(pos, list):
            # Combine location-aware and semantic-aware positive samples
            if len(pos) >= 2:
                pos_dense = (pos[0].to_dense() + pos[1].to_dense()).clamp(0, 1)
            else:
                pos_dense = pos[0].to_dense() if pos[0].is_sparse else pos[0]
        else:
            pos_dense = pos.to_dense() if pos.is_sparse else pos
        
        # Calculate loss sv -> hv
        loss_sv2hv = self._calculate_loss(sim_matrix, pos_dense, hard_neg)
        
        # Calculate loss hv -> sv (transpose)
        sim_matrix_t = sim_matrix.t()
        loss_hv2sv = self._calculate_loss(sim_matrix_t, pos_dense.t(), hard_neg)
        
        # Average bidirectional loss
        return self.lam * loss_sv2hv + (1 - self.lam) * loss_hv2sv

    def _calculate_loss(self, sim_matrix, pos_dense, hard_neg=None):
        """
        Calculate contrastive loss with hard negatives
        L = -log(sum(exp(sim(u, Z_p^hv)/tau)) / (sum(exp(sim(u, Z_p^hv)/tau)) + sum(exp(sim(u, Z_n^hard)/tau)) + sum(exp(sim(u, Z_k^rand)/tau))))
        """
        batch_size = sim_matrix.size(0)
        losses = []
        
        for i in range(batch_size):
            # Positive samples
            pos_mask = pos_dense[i] > 0
            pos_scores = sim_matrix[i][pos_mask]
            
            if len(pos_scores) == 0:
                # If no positive samples, skip this node
                continue
            
            # Hard negative samples (if provided)
            hard_neg_scores_sum = torch.tensor(0.0, device=sim_matrix.device)
            if hard_neg is not None and isinstance(hard_neg, dict) and i in hard_neg:
                hard_neg_indices = hard_neg[i]
                if isinstance(hard_neg_indices, torch.Tensor) and len(hard_neg_indices) > 0:
                    # Ensure indices are valid
                    valid_indices = hard_neg_indices[hard_neg_indices < sim_matrix.size(1)]
                    if len(valid_indices) > 0:
                        hard_neg_scores_sum = sim_matrix[i][valid_indices].sum()
            
            # Random negative samples (all other nodes except positives and hard negatives)
            neg_mask = ~pos_mask
            if hard_neg is not None and isinstance(hard_neg, dict) and i in hard_neg:
                hard_neg_indices = hard_neg[i]
                if isinstance(hard_neg_indices, torch.Tensor):
                    valid_indices = hard_neg_indices[hard_neg_indices < len(neg_mask)]
                    neg_mask[valid_indices] = False
            
            rand_neg_scores = sim_matrix[i][neg_mask]
            rand_neg_scores_sum = rand_neg_scores.sum() if len(rand_neg_scores) > 0 else torch.tensor(0.0, device=sim_matrix.device)
            
            # Calculate numerator (positive scores)
            numerator = pos_scores.sum()
            
            # Calculate denominator (positive + hard negative + random negative)
            denominator = numerator + hard_neg_scores_sum + rand_neg_scores_sum
            
            # Avoid division by zero
            if denominator > 1e-8:
                loss = -torch.log(numerator / (denominator + 1e-8))
                losses.append(loss)
        
        if len(losses) == 0:
            return torch.tensor(0.0, device=sim_matrix.device, requires_grad=True)
        
        return torch.stack(losses).mean()
