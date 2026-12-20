"""Equivariant & Signed-Laplacian MARL Architectures + Centered-Simplex Pairwise Critics.

Implements:
- Actors (strictly decentralized K-hop execution, zero privileged global state):
  1. `mlp` (`IPPO`, `MAPPO`)
  2. `mlp_id` (`MAPPO-ID`: non-equivariant fixed N_train one-hot ID diagnostic)
  3. `gcn` (`GCN-MAPPO`: normalized unsigned Laplacian smoothing)
  4. `gat` (`GAT-MAPPO`: multi-head non-negative softmax graph attention, DGN/InforMARL paradigm)
  5. `res_gat` (`Res-GAT-MAPPO`: softmax GAT with layer-wise + 0-hop residual skip connections)
  6. `ego_minus_nbr` (`EgoMinusNbr-MAPPO`: fixed high-pass repulsive aggregation)
  7. `fagcn` (`FAGCN-MAPPO`: Bo et al. AAAI 2021 tanh gates without critic polarity or RMS signed Laplacian)
  8. `sgl` (`SGL-MARL` [Ours]: Ego-decoupled, Per-Node RMS-Normalized Signed-Laplacian propagation
     with symmetric local edge polarity predictor distilled from the Centered-Simplex Pairwise Critic)
- Critics (CTDE centralized training only):
  1. `CentralValueCritic`: permutation-invariant mean+max graph/set value baseline V(s)
  2. `CenteredSimplexPairwiseCritic`: exact sign-identifiable bilinear coordination critic Q_tot(s, a)
     yielding closed-form O(|A|) counterfactual advantages A^CF_i and strategic edge polarities p_ij(s)
  3. `QMixNet`: monotonic hypernetwork value mixer for `QMIX` baseline
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def per_node_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Strictly 0-hop ego-local RMS normalization across feature channels (dim=-1)."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def unsigned_dirichlet_ratio(h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
    """Normalized unsigned Dirichlet energy Tr(H^T L_u H) / ||H||_F^2 averaged over batch."""
    deg = adj.sum(dim=-1)
    d_inv_sqrt = torch.where(deg > 0, deg.clamp(min=1e-8).pow(-0.5), torch.zeros_like(deg))
    a_norm = d_inv_sqrt.unsqueeze(-1) * adj * d_inv_sqrt.unsqueeze(-2)
    diag = (deg > 0).to(h.dtype)
    # Tr(H^T L_u H) = sum_i diag_i ||h_i||^2 - Tr(H^T A_norm H)
    node_sq = (h.pow(2).sum(dim=-1) * diag).sum(dim=-1)
    ah = torch.bmm(a_norm, h)
    cross = (h * ah).sum(dim=(-1, -2))
    num = (node_sq - cross).clamp(min=0.0)
    den = h.pow(2).sum(dim=(-1, -2)).clamp(min=1e-8)
    return (num / den).mean()


class SymmetricEdgePolarityNet(nn.Module):
    """Strictly symmetric 1-hop local edge polarity predictor p_hat_ij(o_i, o_j) in [-1, 1].

    Uses symmetric pair invariants [o_i + o_j, |o_i - o_j|, o_i * o_j] so p_hat_ij == p_hat_ji
    identically, guaranteeing a real-symmetric Normalized Signed Graph Laplacian.
    """

    def __init__(self, obs_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3 * obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # obs: (B, N, obs_dim), adj: (B, N, N)
        oi = obs.unsqueeze(2).expand(-1, -1, obs.size(1), -1)
        oj = obs.unsqueeze(1).expand(-1, obs.size(1), -1, -1)
        pair_feat = torch.cat([oi + oj, (oi - oj).abs(), oi * oj], dim=-1)
        raw = self.mlp(pair_feat).squeeze(-1)
        return torch.tanh(raw) * adj


class MultiHeadSoftmaxGATLayer(nn.Module):
    """Standard non-negative row-stochastic Softmax Graph Attention layer (DGN / InforMARL)."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.dh = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, N, D = h.shape
        eye = torch.eye(N, device=h.device).unsqueeze(0)
        mask = ((adj + eye) > 0)  # include self-loop for non-negative row-stochastic attention
        q = self.q_proj(h).view(B, N, self.heads, self.dh).transpose(1, 2)  # (B, H, N, dh)
        k = self.k_proj(h).view(B, N, self.heads, self.dh).transpose(1, 2)
        v = self.v_proj(h).view(B, N, self.heads, self.dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)
        scores = scores.masked_fill(~mask.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1)  # strictly >= 0, rows sum to 1!
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class FAGCNLayer(nn.Module):
    """Frequency-Adaptive GCN layer (Bo et al., AAAI 2021) with ungrounded tanh edge gates."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(2 * dim, 1)
        self.lin = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor, h0: torch.Tensor, adj: torch.Tensor, eps_skip: float = 0.2) -> torch.Tensor:
        B, N, D = h.shape
        hi = h.unsqueeze(2).expand(-1, -1, N, -1)
        hj = h.unsqueeze(1).expand(-1, N, -1, -1)
        g = torch.tanh(self.gate(torch.cat([hi, hj], dim=-1)).squeeze(-1)) * adj
        deg = adj.sum(dim=-1).clamp(min=1.0)
        d_inv_sqrt = deg.pow(-0.5)
        norm_g = d_inv_sqrt.unsqueeze(-1) * g * d_inv_sqrt.unsqueeze(-2)
        agg = torch.bmm(norm_g, h)
        return F.gelu(self.lin(eps_skip * h0 + agg))


class DecentralizedGraphActor(nn.Module):
    """Unified decentralized MARL policy supporting all GNN/MLP backbones and SGL-MARL ablations."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        arch: str = "sgl",
        hidden_dim: int = 64,
        num_layers: int = 3,
        xi_dim: int = 4,
        train_num_agents: int = 8,
        use_tie_break: bool = True,
        use_rms_norm: bool = True,
        use_ego_decouple: bool = True,
        polarity_mode: str = "learned",  # learned | oracle | inverted | unsigned | fixed_neg
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.arch = arch
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.xi_dim = xi_dim
        self.train_num_agents = train_num_agents
        self.use_tie_break = use_tie_break
        self.use_rms_norm = use_rms_norm
        self.use_ego_decouple = use_ego_decouple
        self.polarity_mode = polarity_mode

        if arch == "mlp_id":
            in_dim = obs_dim + train_num_agents
        elif arch == "ippo":
            in_dim = obs_dim
        else:
            in_dim = obs_dim + (xi_dim if use_tie_break else 0)

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
        )

        # Dedicated 0-hop ego-unary utility stream (depends purely on deterministic ego obs!)
        self.ego_unary_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        if arch == "sgl":
            self.polarity_net = SymmetricEdgePolarityNet(obs_dim, hidden_dim=48)
            self.sign_d = 48
            self.ctx_d = 24
            self.sign_in = nn.Linear(hidden_dim, self.sign_d)
            self.ctx_in = nn.Linear(obs_dim, self.ctx_d)
            self.rel_linears = nn.ModuleList([nn.Linear(self.sign_d, self.sign_d) for _ in range(num_layers)])
            self.ctx_linears = nn.ModuleList([nn.Linear(self.ctx_d, self.ctx_d) for _ in range(num_layers)])
        elif arch in ("gat", "res_gat"):
            self.gat_layers = nn.ModuleList([MultiHeadSoftmaxGATLayer(hidden_dim, heads=4) for _ in range(num_layers)])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        elif arch in ("gcn", "ego_minus_nbr"):
            self.gcn_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        elif arch == "fagcn":
            self.fagcn_layers = nn.ModuleList([FAGCNLayer(hidden_dim) for _ in range(num_layers)])
        elif arch in ("mlp", "mlp_id", "ippo"):
            self.mlp_layers = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
        else:
            raise ValueError(f"Unknown actor arch: {arch}")

        if arch == "sgl":
            rel_out_dim = self.sign_d + self.ctx_d
            head_in = (hidden_dim + rel_out_dim) if use_ego_decouple else rel_out_dim
        else:
            head_in = hidden_dim
        self.policy_head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def _build_input(self, obs: torch.Tensor, xi: Optional[torch.Tensor]) -> torch.Tensor:
        B, N, _ = obs.shape
        if self.arch == "mlp_id":
            # Fixed N_train one-hot slot IDs: zero-padded when N > N_train (exposing scale transfer failure!)
            ids = torch.zeros(B, N, self.train_num_agents, device=obs.device, dtype=obs.dtype)
            lim = min(N, self.train_num_agents)
            eye = torch.eye(self.train_num_agents, device=obs.device, dtype=obs.dtype)[:lim]
            ids[:, :lim, :] = eye.unsqueeze(0).expand(B, -1, -1)
            return torch.cat([obs, ids], dim=-1)
        if self.arch == "ippo" or not self.use_tie_break:
            return obs
        if xi is None:
            xi = torch.randn(B, N, self.xi_dim, device=obs.device, dtype=obs.dtype)
        return torch.cat([obs, xi], dim=-1)

    def forward(
        self,
        obs: torch.Tensor,
        adj: torch.Tensor,
        xi: Optional[torch.Tensor] = None,
        oracle_polarity: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x_in = self._build_input(obs, xi)
        h0 = self.in_proj(x_in)
        h = h0
        aux: Dict[str, torch.Tensor] = {}

        if self.arch == "sgl":
            p_learned = self.polarity_net(obs, adj)
            if self.polarity_mode == "learned":
                w_s = p_learned
            elif self.polarity_mode == "oracle":
                assert oracle_polarity is not None
                w_s = oracle_polarity * adj
            elif self.polarity_mode == "inverted":
                w_s = -p_learned
            elif self.polarity_mode == "unsigned":
                w_s = adj
            elif self.polarity_mode == "fixed_neg":
                w_s = -adj
            elif self.polarity_mode == "shuffled":
                # Deterministic state-keyed permutation of actual predicted undirected edge weights p_learned
                # across active undirected edges:
                # (1) Preserves exact multiset of active edge magnitudes |p_ij| and positive/negative sign counts;
                # (2) Cached (obs, xi) yields identical permutation during rollout and PPO update (ratio == 1.0).
                B_sz, N_sz, _ = adj.shape
                iu, ju = torch.triu_indices(N_sz, N_sz, offset=1, device=adj.device)
                active_u = adj[:, iu, ju] > 0.5
                p_u = p_learned[:, iu, ju]
                pair_feat = (x_in[:, iu, :] + x_in[:, ju, :]).detach()
                h1 = torch.sin(pair_feat.sum(dim=-1) * 12.9898 + (pair_feat * pair_feat).sum(dim=-1) * 78.233) * 43758.5453
                k1 = h1 - torch.floor(h1)
                h2 = torch.sin(pair_feat.sum(dim=-1) * 39.3467 - (pair_feat * pair_feat).sum(dim=-1) * 11.135) * 24634.6345
                k2 = h2 - torch.floor(h2)
                big = torch.full_like(k1, 2.0)
                src_ord = torch.argsort(torch.where(active_u, k1, big), dim=-1)
                dst_ord = torch.argsort(torch.where(active_u, k2, big), dim=-1)
                shuf_u = torch.zeros_like(p_u)
                shuf_u.scatter_(1, dst_ord, p_u.gather(1, src_ord))
                shuf_u = shuf_u * active_u.to(p_u.dtype)
                w_s = torch.zeros_like(p_learned)
                w_s[:, iu, ju] = shuf_u
                w_s[:, ju, iu] = shuf_u
            else:
                raise ValueError(f"Unknown polarity_mode: {self.polarity_mode}")

            # Normalized Signed Graph Laplacian: L_s = diag(1[d_bar > 0]) - D_bar^{-1/2} W_s D_bar^{-1/2}
            # Dual-stream propagation:
            # 1) Signed Strategic Stream h_s via W_s (preserves polarized & frustrated k-way anti-coordination modes)
            # 2) Magnitude Envelope Context Stream h_c via |W_s| (relays multi-hop environmental cues without odd-hop sign flip)
            d_bar = w_s.abs().sum(dim=-1)  # (B, N)
            has_nbr = (d_bar > 1e-7).to(h.dtype)
            d_inv_sqrt = torch.where(d_bar > 1e-7, d_bar.clamp(min=1e-7).pow(-0.5), torch.zeros_like(d_bar))
            a_tilde_s = d_inv_sqrt.unsqueeze(-1) * w_s * d_inv_sqrt.unsqueeze(-2)
            a_tilde_c = d_inv_sqrt.unsqueeze(-1) * w_s.abs() * d_inv_sqrt.unsqueeze(-2)
            alpha = 0.5

            h_s = torch.tanh(self.sign_in(h))
            # Context stream excludes random tie-breaking noise xi to relay pure environmental state cues!
            h_c = F.gelu(self.ctx_in(obs))
            keep_self = (1.0 - alpha * has_nbr).unsqueeze(-1)

            for s_layer, c_layer in zip(self.rel_linears, self.ctx_linears):
                m_s = keep_self * h_s + alpha * torch.bmm(a_tilde_s, h_s)
                if self.use_rms_norm:
                    m_s = per_node_rmsnorm(m_s)
                h_s = torch.tanh(s_layer(m_s))

                m_c = keep_self * h_c + alpha * torch.bmm(a_tilde_c, h_c)
                h_c = F.gelu(c_layer(m_c))

            h = torch.cat([h_s, h_c], dim=-1)
            aux["pred_polarity"] = p_learned
            aux["effective_w_s"] = w_s
            aux["dirichlet_ratio"] = unsigned_dirichlet_ratio(h_s, adj)
            if self.use_ego_decouple:
                ego_u = self.ego_unary_net(obs)
                feat = torch.cat([ego_u, h], dim=-1)
            else:
                feat = h

        elif self.arch == "gcn":
            eye = torch.eye(obs.size(1), device=obs.device).unsqueeze(0)
            a_hat = ((adj + eye) > 0).to(h.dtype)
            deg = a_hat.sum(dim=-1).clamp(min=1.0)
            d_inv_sqrt = deg.pow(-0.5)
            p_u = d_inv_sqrt.unsqueeze(-1) * a_hat * d_inv_sqrt.unsqueeze(-2)
            for layer in self.gcn_linears:
                h = F.gelu(layer(torch.bmm(p_u, h)))
            aux["dirichlet_ratio"] = unsigned_dirichlet_ratio(h, adj)
            feat = h

        elif self.arch == "gat":
            for gat in self.gat_layers:
                h = F.gelu(gat(h, adj))
            aux["dirichlet_ratio"] = unsigned_dirichlet_ratio(h, adj)
            feat = h

        elif self.arch == "res_gat":
            for gat, ln in zip(self.gat_layers, self.norms):
                h = ln(h + F.gelu(gat(h, adj)))
            h = h + 0.25 * h0
            aux["dirichlet_ratio"] = unsigned_dirichlet_ratio(h, adj)
            feat = h

        elif self.arch == "ego_minus_nbr":
            deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
            for layer in self.gcn_linears:
                nbr_mean = torch.bmm(adj, h) / deg
                h = F.gelu(layer(per_node_rmsnorm(h - nbr_mean)))
            aux["dirichlet_ratio"] = unsigned_dirichlet_ratio(h, adj)
            feat = h

        elif self.arch == "fagcn":
            for flayer in self.fagcn_layers:
                h = flayer(h, h0, adj)
            aux["dirichlet_ratio"] = unsigned_dirichlet_ratio(h, adj)
            feat = h

        else:  # mlp, mlp_id, ippo
            feat = self.mlp_layers(h)
            aux["dirichlet_ratio"] = unsigned_dirichlet_ratio(feat, adj)

        logits = self.policy_head(feat)
        return logits, aux


class CentralValueCritic(nn.Module):
    """Permutation-invariant CTDE centralized state-value critic V(s) (or ego V(o_i) for IPPO)."""

    def __init__(self, state_dim: int, hidden_dim: int = 64, local_only: bool = False):
        super().__init__()
        self.local_only = local_only
        self.node_enc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        in_v = hidden_dim if local_only else 2 * hidden_dim
        self.v_head = nn.Sequential(
            nn.Linear(in_v, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # state: (B, N, state_dim) -> returns (B,) for CTDE or (B, N) for IPPO
        h = self.node_enc(state)
        if self.local_only:
            return self.v_head(h).squeeze(-1)  # (B, N)
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.v_head(pooled).squeeze(-1)  # (B,)


class CenteredSimplexPairwiseCritic(nn.Module):
    """Identifiable Centered-Simplex Pairwise Coordination Critic (Proposition 3).

    Decomposes joint action-value Q_tot(s, a) as:
      Q_tot(s, a) = V_0(s) + (1/N) sum_i u_i(s, a_i)
                    + (1 / max(2|E|, 1)) sum_{(i,j) in E_dir} gamma_w * p_ij(s) * <tilde_phi(a_i), tilde_phi(a_j)>
    where tilde_phi(a) = e_a - (1/|A|) * 1 satisfies ||tilde_phi(a) - tilde_phi(b)||_2^2 = 2 for all a != b.
    Thus:
    1. Discrete co-advantage curvature C_ij(s; a, b) has exact sign(C_ij) == sign(p_ij(s)).
    2. Marginal counterfactual advantage A^CF_i(s, a) = Q_tot(s, a_i, a_{-i}) - E_{a'_i ~ pi_i}[Q_tot(s, a'_i, a_{-i})]
       is computed analytically in O(|A|) without N forward passes!
    """

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.num_actions = num_actions
        self.node_enc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.v0_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.unary_head = nn.Linear(hidden_dim, num_actions)
        self.pair_pol = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.raw_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        state: torch.Tensor,
        adj: torch.Tensor,
        actions: torch.Tensor,
        probs: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # state: (B, N, S), adj: (B, N, N), actions: (B, N), probs: (B, N, A)
        B, N, _ = state.shape
        A = self.num_actions
        h = self.node_enc(state)  # (B, N, D)

        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        v0 = self.v0_head(pooled).squeeze(-1)  # (B,)

        u_all = self.unary_head(h)  # (B, N, A)
        u_all = u_all - u_all.mean(dim=-1, keepdim=True)  # zero-mean unary gauge for identifiability
        act_oh = F.one_hot(actions, A).float()  # (B, N, A)
        u_chosen = (u_all * act_oh).sum(dim=-1).mean(dim=-1)  # (B,)

        hi = h.unsqueeze(2).expand(-1, -1, N, -1)
        hj = h.unsqueeze(1).expand(-1, N, -1, -1)
        p_raw = self.pair_pol(torch.cat([hi + hj, (hi - hj).abs(), hi * hj], dim=-1)).squeeze(-1)
        polarity = torch.tanh(p_raw) * adj  # (B, N, N) symmetric in [-1, 1]
        gamma_w = F.softplus(self.raw_scale) + 0.1
        w_mat = gamma_w * polarity  # (B, N, N)

        phi_chosen = act_oh - (1.0 / A)  # (B, N, A)
        sim = torch.bmm(phi_chosen, phi_chosen.transpose(1, 2))  # (B, N, N)
        dir_edges = adj.sum(dim=(-1, -2)).clamp(min=1.0)  # 2|E|
        pair_val = (w_mat * sim).sum(dim=(-1, -2)) / dir_edges  # (B,)
        q_tot = v0 + u_chosen + pair_val

        out = {"q_tot": q_tot, "v0": v0, "polarity": polarity, "gamma_w": gamma_w}

        if probs is not None:
            # Exact closed-form counterfactual marginal advantage A^CF_i(s, a)!
            # Note each undirected edge (i, j) appears twice in sum_{p,q} w_{pq} <phi_p, phi_q> / (2|E|),
            # so agent i's total pairwise dependence is (2 / dir_edges) * <phi_i, sum_j w_{ij} phi_j>!
            exp_u = (u_all * probs).sum(dim=-1)  # (B, N)
            u_taken_i = (u_all * act_oh).sum(dim=-1)  # (B, N)
            unary_cf = (u_taken_i - exp_u) / N

            exp_phi = probs - (1.0 / A)  # (B, N, A) since sum_a probs_a * (e_a - 1/A) = probs - 1/A!
            nbr_field = torch.bmm(w_mat, phi_chosen)  # (B, N, A)
            pair_cf = 2.0 * ((phi_chosen - exp_phi) * nbr_field).sum(dim=-1) / dir_edges.unsqueeze(-1)
            out["cf_adv"] = unary_cf + pair_cf  # (B, N)
            # Expected state value V(s) under current factorized policy (first-order + mean-field pair)
            exp_sim = torch.bmm(exp_phi, exp_phi.transpose(1, 2)) * (1.0 - torch.eye(N, device=state.device).unsqueeze(0))
            out["v_exp"] = v0 + exp_u.mean(dim=-1) + (w_mat * exp_sim).sum(dim=(-1, -2)) / dir_edges

        return out


class QMixAgentAndMixer(nn.Module):
    """Monotonic Value Decomposition (QMIX, Rashid et al. ICML 2018) baseline."""

    def __init__(self, obs_dim: int, state_dim: int, num_actions: int, hidden_dim: int = 64, embed_dim: int = 32):
        super().__init__()
        self.num_actions = num_actions
        self.embed_dim = embed_dim
        self.q_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_actions),
        )
        # Scale-agnostic permutation-equivariant monotonic hypernetwork so QMIX works for any N!
        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embed_dim))
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embed_dim))
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def q_values(self, obs: torch.Tensor) -> torch.Tensor:
        return self.q_net(obs)  # (B, N, A)

    def mix(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # agent_qs: (B, N), state: (B, N, S)
        B, N = agent_qs.shape
        w1 = torch.abs(self.hyper_w1(state)) / N  # (B, N, E), non-negative for IGM monotonicity!
        s_global = state.mean(dim=1)  # (B, S)
        b1 = self.hyper_b1(s_global)  # (B, E)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1).squeeze(1) + b1)  # (B, E)
        w2 = torch.abs(self.hyper_w2(s_global))  # (B, E)
        b2 = self.hyper_b2(s_global).squeeze(-1)  # (B,)
        return (hidden * w2).sum(dim=-1) + b2
