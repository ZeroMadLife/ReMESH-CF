# -*- coding: utf-8 -*-
"""
ReMESH-CF: Structure-aware Counterfactual and Distribution-Adaptive ReMESH (Chapter 4).

Implements:
  1. Unsupervised Semantic Prototype Head q_psi & online clustering consistency loss L_proto (Eq. 4-1)
  2. Dual-path Key Hop-Token Attribution: cross-hop attention + semantic entropy gradient (Eq. 4-2 to 4-4)
  3. Lightweight Minimal-Perturbation Counterfactual Generator G_phi for CF-Neg & CF-Pos (Eq. 4-5 to 4-9)
  4. Meta-path Structural Similarity Dual-Threshold Filter rho_struct (Eq. 4-10 to 4-12)
  5. 2-Component Beta Mixture Model (BMM) EM fitting for P_TN / P_FN + Pseudo-cluster Class Balance b_j
     + Anchor Reliability w_i dual-level weighted InfoNCE loss (Eq. 4-13 to 4-22)

Strict Degeneration Guarantee:
  When use_cf=False, use_bmm=False, use_balance=False, use_proto=False, use_anchor_weight=False,
  the training objective reduces strictly to the Chapter 3 ReMESH (GTC) backbone.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl

from module.gtc import GTC, sce_loss


def _log_beta_pdf(u: torch.Tensor, a: float, b: float) -> torch.Tensor:
    """Numerically stable log Beta(u | a, b) PDF in PyTorch (scalar lgamma on CPU to avoid NVRTC sm_89 JIT)."""
    a_f = float(a)
    b_f = float(b)
    log_norm = math.lgamma(a_f) + math.lgamma(b_f) - math.lgamma(a_f + b_f)
    return (a_f - 1.0) * torch.log(u) + (b_f - 1.0) * torch.log(1.0 - u) - log_norm


class BetaMixtureModel2:
    """
    Two-component Beta Mixture Model (BMM) fitted via method-of-moments EM (Eq. 4-14, 4-15).
    Component 0: lower-mean True Negatives (TN)
    Component 1: higher-mean False Negatives (FN)
    """
    def __init__(self, max_iters: int = 10, eps: float = 1e-4):
        self.max_iters = max_iters
        self.eps = eps
        self.pi0 = 0.7
        self.pi1 = 0.3
        self.a0, self.b0 = 2.0, 5.0
        self.a1, self.b1 = 5.0, 2.0
        self.fitted = False

    def fit(self, u_samples: np.ndarray):
        u = np.asarray(u_samples, dtype=np.float64).ravel()
        u = np.clip(u, self.eps, 1.0 - self.eps)
        if u.size < 32:
            return

        # Quantile-based initialization to ensure stable separation
        med = np.median(u)
        low = u[u <= med]
        high = u[u > med]
        if low.size < 8 or high.size < 8:
            return

        def mom_ab(vals):
            m = float(np.clip(np.mean(vals), 0.05, 0.95))
            v = float(np.var(vals))
            max_v = m * (1.0 - m) - 1e-4
            v = float(np.clip(v, 1e-4, max(2e-4, max_v)))
            t = max(m * (1.0 - m) / v - 1.0, 5.0)
            t = min(t, 40.0)
            a = float(np.clip(m * t, 0.8, 35.0))
            b = float(np.clip((1.0 - m) * t, 0.8, 35.0))
            return a, b

        a0, b0 = mom_ab(low)
        a1, b1 = mom_ab(high)
        pi0, pi1 = 0.7, 0.3

        log_u = np.log(u)
        log_1mu = np.log(1.0 - u)

        from scipy.special import gammaln

        for _ in range(self.max_iters):
            lb0 = (a0 - 1.0) * log_u + (b0 - 1.0) * log_1mu - (gammaln(a0) + gammaln(b0) - gammaln(a0 + b0))
            lb1 = (a1 - 1.0) * log_u + (b1 - 1.0) * log_1mu - (gammaln(a1) + gammaln(b1) - gammaln(a1 + b1))
            l0 = np.log(max(pi0, 1e-6)) + lb0
            l1 = np.log(max(pi1, 1e-6)) + lb1
            m_max = np.maximum(l0, l1)
            e0 = np.exp(l0 - m_max)
            e1 = np.exp(l1 - m_max)
            denom = e0 + e1 + 1e-12
            r0 = e0 / denom
            r1 = e1 / denom

            w0 = float(np.sum(r0)) + 1e-8
            w1 = float(np.sum(r1)) + 1e-8
            pi0 = float(np.clip(w0 / (w0 + w1), 0.20, 0.85))
            pi1 = 1.0 - pi0

            for idx, (r, w) in enumerate([(r0, w0), (r1, w1)]):
                mean_k = float(np.clip(np.sum(r * u) / w, 0.08, 0.92))
                var_k = float(np.sum(r * (u - mean_k) ** 2) / w)
                max_v = mean_k * (1.0 - mean_k) - 1e-4
                var_k = float(np.clip(var_k, 1e-4, max(2e-4, max_v)))
                t_k = float(np.clip(mean_k * (1.0 - mean_k) / var_k - 1.0, 5.0, 40.0))
                ak = float(np.clip(mean_k * t_k, 0.8, 35.0))
                bk = float(np.clip((1.0 - mean_k) * t_k, 0.8, 35.0))
                if idx == 0:
                    a0, b0 = ak, bk
                else:
                    a1, b1 = ak, bk

        # Enforce mean0 < mean1 so component 0 is strictly True Negative
        if a0 / (a0 + b0) > a1 / (a1 + b1):
            a0, a1 = a1, a0
            b0, b1 = b1, b0
            pi0, pi1 = pi1, pi0

        self.pi0, self.pi1 = pi0, pi1
        self.a0, self.b0 = a0, b0
        self.a1, self.b1 = a1, b1
        self.fitted = True

    def posterior_tn(self, u: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return torch.ones_like(u)
        u_c = torch.clamp(u, self.eps, 1.0 - self.eps)
        l0 = math.log(max(self.pi0, 1e-6)) + _log_beta_pdf(u_c, self.a0, self.b0)
        l1 = math.log(max(self.pi1, 1e-6)) + _log_beta_pdf(u_c, self.a1, self.b1)
        # sigmoid(l0 - l1) == exp(l0) / (exp(l0) + exp(l1))
        return torch.sigmoid(l0 - l1)

    def to_dict(self) -> dict:
        return {
            "fitted": self.fitted,
            "pi0": round(self.pi0, 4),
            "pi1": round(self.pi1, 4),
            "a0": round(self.a0, 4),
            "b0": round(self.b0, 4),
            "a1": round(self.a1, 4),
            "b1": round(self.b1, 4),
            "mean0_tn": round(self.a0 / (self.a0 + self.b0), 4),
            "mean1_fn": round(self.a1 / (self.a1 + self.b1), 4),
        }


class SemanticPrototypeHead(nn.Module):
    """Unsupervised semantic prototype projection head q_psi (Eq. 4-1)."""
    def __init__(self, hidden_dim: int, num_prototypes: int, tau_p: float = 0.2):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.tau_p = tau_p
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, hidden_dim))
        nn.init.xavier_normal_(self.prototypes, gain=1.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_norm = F.normalize(z, p=2, dim=-1)
        c_norm = F.normalize(self.prototypes, p=2, dim=-1)
        logits = torch.matmul(z_norm, c_norm.t()) / self.tau_p
        return F.softmax(logits, dim=-1)

    def clustering_loss(self, probs: torch.Tensor) -> torch.Tensor:
        """Entropy minimization + batch uniform marginal regularization to prevent collapse."""
        ent_ind = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
        q_bar = probs.mean(dim=0)
        ent_bar = -(q_bar * torch.log(q_bar + 1e-8)).sum()
        max_ent = math.log(float(self.num_prototypes))
        return ent_ind + 1.5 * (max_ent - ent_bar)


class CFPerturbationGenerator(nn.Module):
    """
    Lightweight 2-layer MLP Counterfactual Perturbation Generator G_phi (Eq. 4-5).
    Outputs hop-level soft gate m_{i,p}^{(k)} and L2-bounded perturbations Delta^-, Delta^+.
    """
    def __init__(self, hidden_dim: int, eps_cf: float = 0.3):
        super().__init__()
        self.eps_cf = eps_cf
        self.mlp_m = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.mlp_delta_neg = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.mlp_delta_pos = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t_hops_h: torch.Tensor, z_seq_p: torch.Tensor, omega_p: torch.Tensor, jitter_scale: float = 0.0):
        """
        t_hops_h: (B, L_p, d)
        z_seq_p:  (B, d)
        omega_p:  (B, L_p)
        Returns: m (B, L_p, 1), delta_neg (B, L_p, d), delta_pos (B, L_p, d)
        """
        B, L_p, d = t_hops_h.shape
        z_exp = z_seq_p.unsqueeze(1).expand(B, L_p, d)
        w_exp = omega_p.unsqueeze(-1)
        gate_in = torch.cat([t_hops_h, z_exp, w_exp], dim=-1)
        m = torch.sigmoid(self.mlp_m(gate_in))

        raw_neg = self.mlp_delta_neg(t_hops_h)
        raw_pos = self.mlp_delta_pos(t_hops_h)
        if jitter_scale > 0.0:
            raw_neg = raw_neg + jitter_scale * torch.randn_like(raw_neg)
            raw_pos = raw_pos + jitter_scale * torch.randn_like(raw_pos)

        # Scale perturbation relative to average token norm for dataset invariance
        token_scale = t_hops_h.detach().norm(p=2, dim=-1, keepdim=True).mean().clamp(min=0.5, max=5.0)
        budget = self.eps_cf * token_scale
        delta_neg = budget * raw_neg / (raw_neg.norm(p=2, dim=-1, keepdim=True) + 1e-6)
        delta_pos = budget * raw_pos / (raw_pos.norm(p=2, dim=-1, keepdim=True) + 1e-6)
        return m, delta_neg, delta_pos


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Symmetric Jensen-Shannon divergence D_JS(p || q) in [0, ln 2]."""
    p_c = torch.clamp(p, 1e-7, 1.0)
    q_c = torch.clamp(q, 1e-7, 1.0)
    m = 0.5 * (p_c + q_c)
    kl_pm = (p_c * (torch.log(p_c) - torch.log(m))).sum(dim=-1)
    kl_qm = (q_c * (torch.log(q_c) - torch.log(m))).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def kl_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL divergence D_KL(p || q)."""
    p_c = torch.clamp(p, 1e-7, 1.0)
    q_c = torch.clamp(q, 1e-7, 1.0)
    return (p_c * (torch.log(p_c) - torch.log(q_c))).sum(dim=-1)


def encode_transformer_from_tokens(tr, token_h: torch.Tensor):
    """
    Runs TransformerModel layers starting from projected token embeddings `token_h` (B, seq_len, hidden_dim).
    Mathematically identical to tr.forward(batched_data) when token_h = tr.att_embeddings_nope(batched_data),
    while also returning last-layer multi-head average attention from hop 0 to hops 1..L_p (Eq. 4-2).
    """
    x = token_h
    attn_0_to_hops = None
    n_layers = len(tr.layers)
    for idx, enc_layer in enumerate(tr.layers):
        if idx < n_layers - 1:
            x = enc_layer(x)
        else:
            # Explicit last layer to capture multi-head attention matrix A^{(L_t, h)}
            y_in = enc_layer.self_attention_norm(x)
            mha = enc_layer.self_attention
            bsz = y_in.size(0)
            d_k = mha.att_size
            q = mha.linear_q(y_in).view(bsz, -1, mha.num_heads, d_k).transpose(1, 2)
            k = mha.linear_k(y_in).view(bsz, -1, mha.num_heads, d_k).transpose(1, 2).transpose(2, 3)
            v = mha.linear_v(y_in).view(bsz, -1, mha.num_heads, d_k).transpose(1, 2)
            scores = torch.matmul(q * mha.scale, k)
            attn_probs = torch.softmax(scores, dim=3)  # (B, H, seq_len, seq_len)
            attn_0_to_hops = attn_probs[:, :, 0, 1:].mean(dim=1)  # (B, L_p)
            attn_drop = mha.att_dropout(attn_probs)
            ctx = attn_drop.matmul(v).transpose(1, 2).contiguous().view(bsz, -1, mha.num_heads * d_k)
            y = enc_layer.self_attention_dropout(mha.output_layer(ctx))
            x = x + y
            y2 = enc_layer.ffn_dropout(enc_layer.ffn(enc_layer.ffn_norm(x)))
            x = x + y2

    output = tr.final_ln(x)
    target = output[:, 0, :].unsqueeze(1).repeat(1, tr.seq_len - 1, 1)
    node_tensor, neighbor_tensor = torch.split(output, [1, tr.seq_len - 1], dim=1)
    layer_atten = F.softmax(tr.attn_layer(torch.cat((target, neighbor_tensor), dim=2)), dim=1)
    neighbor_agg = torch.sum(neighbor_tensor * layer_atten, dim=1, keepdim=True)
    out = (node_tensor + neighbor_agg).squeeze(1)
    out = torch.relu(tr.out_proj(out))
    return out, attn_0_to_hops


def semantic_attention_with_beta(attn_module, embeds):
    """Exact mirror of gtc.Attention.forward that also returns metapath weights beta (M,)."""
    beta = []
    attn_curr = attn_module.attn_drop(attn_module.att)
    for embed in embeds:
        sp_v = attn_module.tanh(attn_module.fc(embed)).mean(dim=0)
        beta.append(attn_curr.matmul(sp_v.t()))
    beta = torch.cat(beta, dim=-1).view(-1)
    beta = attn_module.softmax(beta)
    z_mp = 0
    for i in range(len(embeds)):
        z_mp = z_mp + embeds[i] * beta[i]
    return z_mp, beta


class ReMESHCF(nn.Module):
    """
    Full ReMESH-CF model wrapping the exact Chapter 3 GTC backbone + Chapter 4 CF & BMM modules.
    """
    def __init__(
        self,
        backbone: GTC,
        num_classes: int,
        # Ablation switches
        use_cf: bool = True,
        use_cf_pos: bool = True,
        use_filter: bool = True,
        use_bmm: bool = True,
        use_balance: bool = True,
        use_proto: bool = True,
        use_anchor_weight: bool = True,
        # ReMESH-CF hyperparameters (Section 4.2 - 4.4)
        num_prototypes: int = 0,
        tau_p: float = 0.25,
        eta_attr: float = 0.5,
        rho_crit: float = 0.5,
        eps_cf: float = 0.35,
        n_candidates: int = 2,
        alpha_prox: float = 0.5,
        alpha_sp: float = 0.1,
        alpha_flip: float = 2.0,
        delta_flip: float = 0.04,
        alpha_div: float = 0.2,
        delta_min: float = 0.02,
        lam_pos_cf: float = 0.5,
        zeta_edit: float = 1.0,
        rho_min: float = 0.35,
        rho_max: float = 0.99,
        rho_pos: float = 0.55,
        delta_pos: float = 0.20,
        kappa_bal: float = 0.5,
        mu_h: float = 0.3,
        mu_cf: float = 0.3,
        mu_pos: float = 0.2,
        lam_proto: float = 0.05,
    ):
        super().__init__()
        self.backbone = backbone
        self.hidden_dim = backbone.hidden_dim
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes if num_prototypes > 0 else num_classes

        # Switches
        self.use_cf = use_cf
        self.use_cf_pos = use_cf_pos and use_cf
        self.use_filter = use_filter
        self.use_bmm = use_bmm
        self.use_balance = use_balance
        self.use_proto = use_proto or use_cf or use_balance
        self.use_anchor_weight = use_anchor_weight

        # Hyperparameters
        self.eta_attr = eta_attr
        self.rho_crit = rho_crit
        self.eps_cf = eps_cf
        self.n_candidates = n_candidates
        self.alpha_prox = alpha_prox
        self.alpha_sp = alpha_sp
        self.alpha_flip = alpha_flip
        self.delta_flip = delta_flip
        self.alpha_div = alpha_div
        self.delta_min = delta_min
        self.lam_pos_cf = lam_pos_cf
        self.zeta_edit = zeta_edit
        self.rho_min = rho_min
        self.rho_max = rho_max
        self.rho_pos = rho_pos
        self.delta_pos = delta_pos
        self.kappa_bal = kappa_bal
        self.mu_h = mu_h
        self.mu_cf = mu_cf
        self.mu_pos = mu_pos
        self.lam_proto = lam_proto

        # Chapter 4 modules
        self.proto_head = SemanticPrototypeHead(self.hidden_dim, self.num_prototypes, tau_p=0.15)
        self.cf_gen = CFPerturbationGenerator(self.hidden_dim, eps_cf=eps_cf)
        self.bmm = BetaMixtureModel2(max_iters=10, eps=1e-4)

        # EMA pseudo-cluster counts n_hat_c (Eq. 4-16)
        self.register_buffer("cluster_counts", torch.ones(self.num_prototypes) * 100.0)

    def backbone_and_proto_parameters(self):
        params = list(self.backbone.parameters())
        if self.use_proto:
            params += list(self.proto_head.parameters())
        return params

    def generator_parameters(self):
        return list(self.cf_gen.parameters())

    def encode_seq_from_token_list(self, token_h_list):
        z_mp_list = []
        z_mp_raw_list = []
        attn_list = []
        for p, token_h in enumerate(token_h_list):
            z_raw, attn_p = encode_transformer_from_tokens(self.backbone.transformer_list[p], token_h)
            z_proj = self.backbone.att_embeddings_proj(z_raw)
            z_mp_list.append(z_proj)
            z_mp_raw_list.append(z_raw)
            attn_list.append(attn_p)
        z_seq, beta = semantic_attention_with_beta(self.backbone.sematic_attention, z_mp_list)
        return z_seq, z_mp_list, z_mp_raw_list, attn_list, beta

    def _compute_weighted_contrast_pair(
        self,
        z_str: torch.Tensor,
        z_seq: torch.Tensor,
        pos_dense: torch.Tensor,
        w_anchor: torch.Tensor,
        b_factor: torch.Tensor,
        z_cf_neg: torch.Tensor = None,
        nu_cf_neg: torch.Tensor = None,
        z_cf_pos: torch.Tensor = None,
        pi_cf_pos: torch.Tensor = None,
        apply_bmm: bool = False,
        apply_balance: bool = False,
    ):
        """
        Vectorized dual-level weighted InfoNCE (Eq. 4-17 to 4-21).
        Uses backbone.contrast.proj and backbone.contrast.tau so degeneration to ReMESH is exact.
        """
        proj = self.backbone.contrast.proj
        tau = self.backbone.contrast.tau
        lam = self.backbone.contrast.lam

        p_str = F.normalize(proj(z_str), p=2, dim=-1)
        p_seq = F.normalize(proj(z_seq), p=2, dim=-1)

        cos_mat = torch.matmul(p_str, p_seq.t())  # (B, B)
        exp_mat = torch.exp(cos_mat / tau)

        pos_mask = (pos_dense > 0).float()
        neg_mask = 1.0 - pos_mask

        # Pair-level weight nu_real (Eq. 4-17) with smooth debiasing floor to prevent bipolar class collapse
        if apply_bmm or apply_balance:
            with torch.no_grad():
                u_mat = torch.clamp(0.5 * (1.0 + cos_mat), 1e-4, 1.0 - 1e-4)
                if apply_bmm and self.bmm.fitted:
                    p_tn_raw = self.bmm.posterior_tn(u_mat)
                    # Smooth false-negative damping (0.75..1.0) preserving inter-class repulsion
                    p_tn = 0.75 + 0.25 * p_tn_raw
                else:
                    p_tn_raw = torch.ones_like(u_mat)
                    p_tn = torch.ones_like(u_mat)
                if apply_balance and b_factor is not None:
                    b_col = b_factor.unsqueeze(0)  # (1, B)
                else:
                    b_col = torch.ones((1, cos_mat.size(1)), device=cos_mat.device)
                hard_mod = (1.0 + self.mu_h * p_tn_raw * u_mat) if apply_bmm else torch.ones_like(u_mat)
                nu_real = p_tn * b_col * hard_mod
                # Normalize average negative weight to 1.0 to preserve temperature/loss scale
                neg_count = neg_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                mean_nu = (nu_real * neg_mask).sum(dim=1, keepdim=True) / neg_count
                nu_real = nu_real / mean_nu.clamp(min=1e-4)
        else:
            nu_real = torch.ones_like(exp_mat)

        # Direction 1: str -> seq (Eq. 4-19)
        pos_sum_1 = (exp_mat * pos_mask).sum(dim=1)
        neg_sum_1 = (exp_mat * neg_mask * nu_real).sum(dim=1)

        cf_pos_sum = torch.zeros_like(pos_sum_1)
        if z_cf_pos is not None and pi_cf_pos is not None:
            # z_cf_pos: (B, N_c, d), pi_cf_pos: (B, N_c)
            B, Nc, d = z_cf_pos.shape
            p_cf_pos = F.normalize(proj(z_cf_pos.reshape(B * Nc, d)), p=2, dim=-1).view(B, Nc, d)
            cos_cf_p = (p_str.unsqueeze(1) * p_cf_pos).sum(dim=-1)  # (B, Nc)
            cf_pos_sum = (torch.exp(cos_cf_p / tau) * pi_cf_pos).sum(dim=1)

        cf_neg_sum = torch.zeros_like(neg_sum_1)
        if z_cf_neg is not None and nu_cf_neg is not None:
            B, Nc, d = z_cf_neg.shape
            p_cf_neg = F.normalize(proj(z_cf_neg.reshape(B * Nc, d)), p=2, dim=-1).view(B, Nc, d)
            cos_cf_n = (p_str.unsqueeze(1) * p_cf_neg).sum(dim=-1)  # (B, Nc)
            cf_neg_sum = (torch.exp(cos_cf_n / tau) * nu_cf_neg).sum(dim=1)

        num_1 = pos_sum_1 + cf_pos_sum
        den_1 = num_1 + neg_sum_1 + cf_neg_sum + 1e-8
        loss_1 = -torch.log((num_1 + 1e-8) / den_1)

        # Direction 2: seq -> str (Eq. 4-20)
        exp_t = exp_mat.t()
        pos_t = pos_mask.t()
        neg_t = neg_mask.t()
        nu_t = nu_real.t()
        pos_sum_2 = (exp_t * pos_t).sum(dim=1)
        neg_sum_2 = (exp_t * neg_t * nu_t).sum(dim=1)
        loss_2 = -torch.log((pos_sum_2 + 1e-8) / (pos_sum_2 + neg_sum_2 + 1e-8))

        per_node = lam * loss_2 + (1.0 - lam) * loss_1  # matches Contrast(z_mp, z_sc): lam*mp2sc + (1-lam)*sc2mp
        return (w_anchor * per_node).mean(), cos_mat.detach()

    def _compute_struct_sim(self, orig_tokens, pert_tokens, eff_masks, beta):
        """Eq. (4-10): meta-path structural similarity rho_struct(i, i_tilde) in (0, 1]."""
        rho_total = 0.0
        for p in range(len(orig_tokens)):
            t_orig = orig_tokens[p][:, 1:, :]  # (B, L_p, d)
            t_pert = pert_tokens[p][:, 1:, :]  # (B, L_p, d)
            cos_k = F.cosine_similarity(t_orig, t_pert, dim=-1)  # (B, L_p)
            sim_p = (0.5 * (1.0 + cos_k)).mean(dim=-1)  # (B,)
            d_edit = eff_masks[p].squeeze(-1).mean(dim=-1)  # (B,)
            rho_total = rho_total + beta[p].detach() * sim_p * torch.exp(-self.zeta_edit * d_edit)
        return rho_total

    def _generate_cf_candidates(self, token_h_det, z_mp_det, omega_list, crit_masks, non_masks, beta_det):
        """
        Generates N_c counterfactual negative and positive candidates from detached hop tokens.
        Returns tensors of shape (B, N_c, d) plus structural similarity & mask info.
        """
        z_neg_list, z_pos_list = [], []
        rho_neg_list, rho_pos_list = [], []
        m_crit_sp_list = []

        for c in range(self.n_candidates):
            jitter = 0.0 if c == 0 else 0.25
            pert_neg_tokens = []
            pert_pos_tokens = []
            eff_mask_neg = []
            eff_mask_pos = []
            sp_sum = 0.0

            for p in range(len(token_h_det)):
                t_all = token_h_det[p]  # (B, L_p+1, d)
                t0 = t_all[:, :1, :]
                t_hops = t_all[:, 1:, :]  # (B, L_p, d)
                L_p = t_hops.size(1)

                m_p, delta_neg_p, delta_pos_p = self.cf_gen(t_hops, z_mp_det[p], omega_list[p], jitter_scale=jitter)
                c_mask = crit_masks[p].unsqueeze(-1).float()  # (B, L_p, 1)
                n_mask = non_masks[p].unsqueeze(-1).float()   # (B, L_p, 1)

                # Eq. (4-6): CF-Neg perturbs ONLY critical tokens, hop 0 frozen
                em_neg = c_mask * m_p
                t_hops_neg = t_hops + em_neg * delta_neg_p
                pert_neg_tokens.append(torch.cat([t0, t_hops_neg], dim=1))
                eff_mask_neg.append(em_neg)
                sp_sum = sp_sum + em_neg.mean()

                # Eq. (4-8): CF-Pos perturbs ONLY non-critical tokens (fallback gentle if L_p==1)
                if L_p > 1:
                    em_pos = n_mask * (1.0 - m_p)
                else:
                    em_pos = 0.25 * (1.0 - m_p)
                t_hops_pos = t_hops + em_pos * delta_pos_p
                pert_pos_tokens.append(torch.cat([t0, t_hops_pos], dim=1))
                eff_mask_pos.append(em_pos)

            z_cf_n, _, _, _, _ = self.encode_seq_from_token_list(pert_neg_tokens)
            z_cf_p, _, _, _, _ = self.encode_seq_from_token_list(pert_pos_tokens)
            rho_n = self._compute_struct_sim(token_h_det, pert_neg_tokens, eff_mask_neg, beta_det)
            rho_p = self._compute_struct_sim(token_h_det, pert_pos_tokens, eff_mask_pos, beta_det)

            z_neg_list.append(z_cf_n)
            z_pos_list.append(z_cf_p)
            rho_neg_list.append(rho_n)
            rho_pos_list.append(rho_p)
            m_crit_sp_list.append(sp_sum / max(1, len(token_h_det)))

        return (
            torch.stack(z_neg_list, dim=1),      # (B, N_c, d)
            torch.stack(z_pos_list, dim=1),      # (B, N_c, d)
            torch.stack(rho_neg_list, dim=1),    # (B, N_c)
            torch.stack(rho_pos_list, dim=1),    # (B, N_c)
            torch.stack(m_crit_sp_list).mean(),  # scalar sparsity
        )

    def train_step(
        self,
        dgl_graph_gpu,
        h_dict_gpu,
        gs_gpu,
        batch_idx,
        multi_hop_features,
        pos_batch,
        category,
        optimizer,
        gen_optimizer,
        in_warmup: bool = False,
        collect_neg_sims: bool = False,
        update_gen: bool = True,
    ):
        """
        Executes one training step (Algorithm 4-1):
          - Full-graph GNN + HAN encoding on GPU, sliced by mini-batch target node indices `batch_idx`.
          - Warmup or base mode: updates backbone (+ proto if enabled) only.
          - Active stage: Substep A updates G_phi (backbone frozen); Substep B filters CF samples,
            applies BMM + class balance + anchor reliability weighting, updates backbone + proto.
        """
        bb = self.backbone
        device = multi_hop_features.device

        # 1. Node-type linear projection + full-graph GNN structural view
        h_all = {}
        for i, node_key in enumerate(h_dict_gpu.keys()):
            h_all[node_key] = F.elu(bb.feat_drop(bb.fc_list[i](h_dict_gpu[node_key])))

        # 2. Node-level masking before Hop2Token Transformer (exact GTC logic)
        masked_mhf = []
        mask_indices_list = []
        if bb.mask_rate > 0:
            for mp_feat in multi_hop_features:
                num_nodes = mp_feat.shape[0]
                num_mask = int(num_nodes * bb.mask_rate)
                if num_mask > 0:
                    perm = torch.randperm(num_nodes, device=device)
                    mask_nodes = perm[:num_mask]
                    mp_m = mp_feat.clone()
                    mp_m[mask_nodes] = 0.0
                    masked_mhf.append(mp_m)
                    mask_indices_list.append(mask_nodes)
                else:
                    masked_mhf.append(mp_feat)
                    mask_indices_list.append(None)
        else:
            masked_mhf = list(multi_hop_features)
            mask_indices_list = [None] * len(multi_hop_features)

        # 3. Hop2Token projection & Transformer encoding (capturing last-layer attention)
        token_h_list = [bb.transformer_list[p].att_embeddings_nope(masked_mhf[p]) for p in range(len(masked_mhf))]
        z_seq, z_mp_list, z_mp_raw_list, attn_list, beta = self.encode_seq_from_token_list(token_h_list)
        z_gnn_all = bb.gnn_branch(g=dgl_graph_gpu, feat=h_all, mini_batch_flag=False)
        z_gnn = z_gnn_all[batch_idx]

        # 4. Third view (HANLayer) — full-graph on GPU, sliced to batch_idx
        z_han = None
        if hasattr(bb, "han_layer") and gs_gpu is not None and len(gs_gpu) > 0:
            h_key = h_all[category]
            h2_list = bb.han_layer(gs_gpu, h_key)
            semantic_h = torch.stack(h2_list, dim=1)
            z_han_all = bb.semantic_attention(semantic_h)
            z_han = z_han_all[batch_idx]

        # 5. Generative reconstruction loss & anchor reliability weights w_i (Eq. 3-28)
        loss_gen = torch.tensor(0.0, device=device)
        w_anchor = torch.ones(z_seq.size(0), device=device)
        x_target = h_dict_gpu[category][batch_idx]
        if x_target is not None:
            x_recon = bb.decoder(z_seq)
            if x_recon.shape[1] != x_target.shape[1]:
                min_d = min(x_recon.shape[1], x_target.shape[1])
                x_recon = x_recon[:, :min_d]
                x_target = x_target[:, :min_d]
            if len(mask_indices_list) > 0 and mask_indices_list[0] is not None:
                m_idx = mask_indices_list[0]
                if len(m_idx) > 0 and m_idx.max() < z_seq.size(0):
                    loss_gen = F.mse_loss(x_recon[m_idx], x_target[m_idx])
            if self.use_anchor_weight and (not in_warmup):
                with torch.no_grad():
                    # Scale-invariant cosine reconstruction error (avoids biasing against high-norm BoW nodes)
                    cos_err = 1.0 - F.cosine_similarity(x_recon.detach(), x_target.detach(), dim=-1)
                    cos_err = cos_err.clamp(min=0.0, max=2.0)
                    scale = cos_err.median().clamp(min=1e-3)
                    w_raw = torch.exp(-0.25 * cos_err / scale)
                    w_anchor = (w_raw / w_raw.mean().clamp(min=1e-5)).clamp(min=0.85, max=1.15)

        # 6. Intra-view hierarchical SCE loss (exact GTC logic)
        loss_intra = torch.tensor(0.0, device=device)
        if len(z_mp_raw_list) == 2:
            loss_intra = sce_loss(z_mp_raw_list[0], z_mp_raw_list[1], eta=bb.eta)
        elif len(z_mp_raw_list) >= 3:
            loss_intra = (
                sce_loss(z_mp_raw_list[0], z_mp_raw_list[1], eta=bb.eta)
                + sce_loss(z_mp_raw_list[0], z_mp_raw_list[2], eta=bb.eta)
                + sce_loss(z_mp_raw_list[1], z_mp_raw_list[2], eta=bb.eta)
            )

        # 7. Unsupervised semantic prototypes & pseudo-cluster class balance (Eq. 4-1, 4-16)
        # Note: proto_head trains on z_seq.detach() so prototype discovery tracks the manifold
        # without distorting early backbone representations; gradients flow through z_seq for attribution.
        loss_proto = torch.tensor(0.0, device=device)
        b_factor = None
        probs_seq = None
        if self.use_proto and (not in_warmup):
            probs_seq = self.proto_head(z_seq)
            probs_for_loss = self.proto_head(z_seq.detach())
            loss_proto = self.proto_head.clustering_loss(probs_for_loss)
            with torch.no_grad():
                pseudo_lbl = probs_for_loss.argmax(dim=-1)
                counts = torch.bincount(pseudo_lbl, minlength=self.num_prototypes).float().to(device)
                self.cluster_counts.mul_(0.9).add_(0.1 * counts)
                if self.use_balance:
                    inv_freq = 1.0 / (self.cluster_counts + 10.0)
                    norm_inv = inv_freq / inv_freq.mean().clamp(min=1e-6)
                    b_factor = torch.pow(norm_inv[pseudo_lbl], self.kappa_bal).clamp(min=0.85, max=1.15)

        # 8. Counterfactual generation (Substep A) & filtering (Eq. 4-2 to 4-12)
        loss_cf_gen_val = 0.0
        z_cf_neg_use = None
        nu_cf_neg_use = None
        z_cf_pos_use = None
        pi_cf_pos_use = None
        cf_stats = {"neg_pass_rate": 0.0, "pos_pass_rate": 0.0, "flip_rate": 0.0, "mean_rho_neg": 0.0}

        if self.use_cf and (not in_warmup) and (probs_seq is not None):
            # Step 8a: Dual-path key token attribution (Eq. 4-2 to 4-4)
            ent_i = -(probs_seq * torch.log(probs_seq + 1e-8)).sum(dim=-1)
            grads_t = torch.autograd.grad(ent_i.sum(), token_h_list, retain_graph=True, allow_unused=True)

            omega_list, crit_masks, non_masks = [], [], []
            for p in range(len(token_h_list)):
                alpha_p = attn_list[p].detach()  # (B, L_p)
                if grads_t[p] is not None:
                    g_p = grads_t[p][:, 1:, :].norm(p=2, dim=-1).detach()
                else:
                    g_p = torch.zeros_like(alpha_p)
                L_p = alpha_p.size(1)
                if L_p > 1:
                    a_norm = F.softmax(alpha_p, dim=-1)
                    g_norm = F.softmax(g_p / (g_p.std(dim=-1, keepdim=True) + 1e-6), dim=-1)
                    omega_p = self.eta_attr * a_norm + (1.0 - self.eta_attr) * g_norm
                else:
                    omega_p = torch.ones_like(alpha_p)
                r_p = max(1, int(math.floor(self.rho_crit * L_p)))
                topk_idx = torch.topk(omega_p, k=r_p, dim=-1).indices
                c_mask = torch.zeros_like(omega_p, dtype=torch.bool)
                c_mask.scatter_(1, topk_idx, True)
                omega_list.append(omega_p)
                crit_masks.append(c_mask)
                non_masks.append(~c_mask)

            # Detach anchor quantities for Substep A
            token_h_det = [t.detach() for t in token_h_list]
            z_mp_det = [z.detach() for z in z_mp_list]
            z_seq_det = z_seq.detach()
            probs_det = probs_seq.detach()
            beta_det = beta.detach()

            # Substep A: Freeze backbone & proto, update generator G_phi (Eq. 4-7, 4-9)
            if update_gen:
                for p_param in self.backbone_and_proto_parameters():
                    p_param.requires_grad_(False)

                z_cf_n_g, z_cf_p_g, _, _, sp_term = self._generate_cf_candidates(
                    token_h_det, z_mp_det, omega_list, crit_masks, non_masks, beta_det
                )
                B_sz, Nc, d_dim = z_cf_n_g.shape
                z_seq_exp = z_seq_det.unsqueeze(1).expand(B_sz, Nc, d_dim)
                probs_exp = probs_det.unsqueeze(1).expand(B_sz, Nc, self.num_prototypes)

                q_cf_n = self.proto_head(z_cf_n_g.reshape(B_sz * Nc, d_dim)).view(B_sz, Nc, self.num_prototypes)
                q_cf_p = self.proto_head(z_cf_p_g.reshape(B_sz * Nc, d_dim)).view(B_sz, Nc, self.num_prototypes)

                prox_loss = ((z_seq_exp - z_cf_n_g) ** 2).mean()
                js_n = js_divergence(probs_exp, q_cf_n)
                flip_loss = F.relu(self.delta_flip - js_n).mean()
                loss_cf_neg = self.alpha_prox * prox_loss + self.alpha_sp * sp_term + self.alpha_flip * flip_loss

                kl_p = kl_divergence(probs_exp, q_cf_p).mean()
                dist_p = ((z_seq_exp - z_cf_p_g) ** 2).mean(dim=-1)
                div_loss = F.relu(self.delta_min - dist_p).mean()
                loss_cf_pos = kl_p + self.alpha_div * div_loss

                loss_G = loss_cf_neg + (self.lam_pos_cf * loss_cf_pos if self.use_cf_pos else 0.0)
                gen_optimizer.zero_grad()
                loss_G.backward()
                torch.nn.utils.clip_grad_norm_(self.generator_parameters(), max_norm=5.0)
                gen_optimizer.step()
                loss_cf_gen_val = float(loss_G.item())

                for p_param in self.backbone_and_proto_parameters():
                    p_param.requires_grad_(True)

            # Substep B preparation: Freeze G_phi, generate & filter CF pools (Eq. 4-10 to 4-12)
            with torch.no_grad():
                z_cf_n_b, z_cf_p_b, rho_n_b, rho_p_b, _ = self._generate_cf_candidates(
                    token_h_det, z_mp_det, omega_list, crit_masks, non_masks, beta_det
                )
                B_sz, Nc, d_dim = z_cf_n_b.shape
                probs_exp = probs_det.unsqueeze(1).expand(B_sz, Nc, self.num_prototypes)
                q_n_b = self.proto_head(z_cf_n_b.reshape(B_sz * Nc, d_dim)).view(B_sz, Nc, self.num_prototypes)
                q_p_b = self.proto_head(z_cf_p_b.reshape(B_sz * Nc, d_dim)).view(B_sz, Nc, self.num_prototypes)
                js_n_b = js_divergence(probs_exp, q_n_b)
                kl_p_b = kl_divergence(probs_exp, q_p_b)

                if self.use_filter:
                    pass_neg = (rho_n_b >= self.rho_min) & (rho_n_b <= self.rho_max) & (js_n_b >= self.delta_flip)
                    pass_pos = (rho_p_b >= self.rho_pos) & (kl_p_b <= self.delta_pos)
                else:
                    pass_neg = torch.ones_like(rho_n_b, dtype=torch.bool)
                    pass_pos = torch.ones_like(rho_p_b, dtype=torch.bool)

                # Eq. (4-18): CF-Neg weight and CF-Pos weight
                nu_cf_neg_use = self.mu_cf * rho_n_b * (1.0 - torch.exp(-js_n_b)) * pass_neg.float()
                z_cf_neg_use = z_cf_n_b
                if self.use_cf_pos:
                    pi_cf_pos_use = self.mu_pos * rho_p_b * pass_pos.float()
                    z_cf_pos_use = z_cf_p_b

                cf_stats["neg_pass_rate"] = float(pass_neg.float().mean().item())
                cf_stats["pos_pass_rate"] = float(pass_pos.float().mean().item())
                cf_stats["flip_rate"] = float((js_n_b >= self.delta_flip).float().mean().item())
                cf_stats["mean_rho_neg"] = float(rho_n_b.mean().item())

        # 9. Compute dual-level weighted contrastive loss across views (Eq. 4-19 to 4-22)
        pos_dense = pos_batch.to_dense() if pos_batch.is_sparse else pos_batch
        apply_bmm = self.use_bmm and (not in_warmup)
        apply_bal = self.use_balance and (not in_warmup)

        loss_ctr_1, cos_gnn_seq = self._compute_weighted_contrast_pair(
            z_str=z_gnn,
            z_seq=z_seq,
            pos_dense=pos_dense,
            w_anchor=w_anchor,
            b_factor=b_factor,
            z_cf_neg=z_cf_neg_use,
            nu_cf_neg=nu_cf_neg_use,
            z_cf_pos=z_cf_pos_use,
            pi_cf_pos=pi_cf_pos_use,
            apply_bmm=apply_bmm,
            apply_balance=apply_bal,
        )
        loss_ctr = loss_ctr_1

        if z_han is not None:
            loss_ctr_2, _ = self._compute_weighted_contrast_pair(
                z_str=z_han,
                z_seq=z_seq,
                pos_dense=pos_dense,
                w_anchor=w_anchor,
                b_factor=b_factor,
                z_cf_neg=z_cf_neg_use,
                nu_cf_neg=nu_cf_neg_use,
                z_cf_pos=z_cf_pos_use,
                pi_cf_pos=pi_cf_pos_use,
                apply_bmm=apply_bmm,
                apply_balance=apply_bal,
            )
            loss_ctr_3, _ = self._compute_weighted_contrast_pair(
                z_str=z_gnn,
                z_seq=z_han,
                pos_dense=pos_dense,
                w_anchor=w_anchor,
                b_factor=b_factor,
                apply_bmm=False,
                apply_balance=apply_bal,
            )
            loss_ctr = loss_ctr + loss_ctr_2 + loss_ctr_3

        # Eq. (4-22): Total backbone loss
        loss_total = (
            loss_ctr
            + bb.alpha * loss_gen
            + bb.beta * loss_intra
            + (self.lam_proto * loss_proto if self.use_proto else 0.0)
        )

        optimizer.zero_grad()
        loss_total.backward()
        optimizer.step()

        neg_sims_out = None
        if collect_neg_sims:
            neg_mask_bool = (pos_dense <= 0)
            u_neg = torch.clamp(0.5 * (1.0 + cos_gnn_seq[neg_mask_bool]), 1e-4, 1.0 - 1e-4)
            neg_sims_out = u_neg.cpu().numpy()

        info = {
            "total": float(loss_total.item()),
            "ctr": float(loss_ctr.item()),
            "gen": float(loss_gen.item()),
            "intra": float(loss_intra.item()),
            "proto": float(loss_proto.item()),
            "cf_gen": loss_cf_gen_val,
            **cf_stats,
        }
        return info, neg_sims_out

    @torch.no_grad()
    def get_embeds(self, multi_hop_features):
        return self.backbone.get_embeds(multi_hop_features)

    @torch.no_grad()
    def compute_posthoc_diagnostics(self, z_seq: torch.Tensor, labels: torch.Tensor, pos_sparse: torch.Tensor):
        """
        Post-hoc diagnostic evaluation (labels used ONLY here, NEVER during training):
          - Computes negative-pair normalized similarities u_ij on a random subset of nodes
          - Evaluates BMM P_TN weights for ground-truth True Negatives vs False Negatives
          - Computes FN-Rate under uniform sampling vs BMM-weighted top-20% negatives
        """
        device = z_seq.device
        N = z_seq.size(0)
        y = torch.argmax(labels.to(device), dim=-1)
        sub_n = min(N, 800)
        rng = np.random.RandomState(42)
        idx = torch.from_numpy(rng.choice(N, size=sub_n, replace=False)).long().to(device)

        z_sub = F.normalize(self.backbone.contrast.proj(z_seq[idx]), p=2, dim=-1)
        y_sub = y[idx]
        cos_mat = torch.matmul(z_sub, z_sub.t())
        u_mat = torch.clamp(0.5 * (1.0 + cos_mat), 1e-4, 1.0 - 1e-4)

        eye_mask = torch.eye(sub_n, dtype=torch.bool, device=device)
        off_diag = ~eye_mask
        same_class = (y_sub.unsqueeze(1) == y_sub.unsqueeze(0)) & off_diag
        diff_class = (y_sub.unsqueeze(1) != y_sub.unsqueeze(0)) & off_diag

        u_fn = u_mat[same_class]
        u_tn = u_mat[diff_class]

        if self.bmm.fitted:
            p_tn_mat = self.bmm.posterior_tn(u_mat)
        else:
            p_tn_mat = torch.ones_like(u_mat)

        # Effective real-negative weight (matching Eq. 4-17: BMM P_TN * hardness)
        w_mat = p_tn_mat * (1.0 + self.mu_h * u_mat) if self.use_bmm else torch.ones_like(u_mat)

        tn_mean_w = float(p_tn_mat[diff_class].mean().item()) if diff_class.any() else 1.0
        fn_mean_w = float(p_tn_mat[same_class].mean().item()) if same_class.any() else 1.0

        # Uniform negative FN rate vs Top-20% highest-weighted negative FN rate (and Top-20% raw-sim hard neg FN rate)
        off_is_fn = same_class[off_diag].float()
        off_u = u_mat[off_diag]
        off_w = w_mat[off_diag]
        k_top = max(1, int(0.2 * off_u.numel()))

        fn_rate_uniform = float(off_is_fn.mean().item())
        top_sim_idx = torch.topk(off_u, k=k_top).indices
        fn_rate_top_sim = float(off_is_fn[top_sim_idx].mean().item())
        top_w_idx = torch.topk(off_w, k=k_top).indices
        fn_rate_top_bmm = float(off_is_fn[top_w_idx].mean().item())

        return {
            "bmm_params": self.bmm.to_dict(),
            "tn_mean_ptn": round(tn_mean_w, 4),
            "fn_mean_ptn": round(fn_mean_w, 4),
            "tn_fn_weight_ratio": round(tn_mean_w / max(fn_mean_w, 1e-6), 4),
            "fn_rate_uniform_pct": round(fn_rate_uniform * 100.0, 2),
            "fn_rate_top20_rawsim_pct": round(fn_rate_top_sim * 100.0, 2),
            "fn_rate_top20_bmm_pct": round(fn_rate_top_bmm * 100.0, 2),
            "u_tn_sample": np.round(u_tn.cpu().numpy()[:4000], 4).tolist(),
            "u_fn_sample": np.round(u_fn.cpu().numpy()[:4000], 4).tolist(),
        }
