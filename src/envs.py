"""Batched PyTorch CUDA Multi-Agent Graph Environments for Pure MARL + GNN Research.

All environments enforce strict anti-leakage guarantees:
1. Agent observations carry ZERO agent-index or slot-order information.
2. Target / anchor assignments are randomly permuted across episodes and batch slots.
3. Ground-truth strategic co-advantage curvature `oracle_polarity` in [-1, 1] is computed
   strictly as a read-only diagnostic (and for the `Oracle-Signed` upper-bound ablation),
   never exposed inside agent observations `obs`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import math
import torch
import torch.nn.functional as F


@dataclass
class StepBatch:
    obs: torch.Tensor              # (B, N, obs_dim)
    adj: torch.Tensor              # (B, N, N) binary undirected adjacency (zero diagonal)
    global_state: torch.Tensor     # (B, N, state_dim) per-node full state for CTDE critics
    oracle_polarity: torch.Tensor  # (B, N, N) analytical edge strategic sign in [-1, 1]
    rewards: torch.Tensor          # (B,) team cooperative reward
    done: torch.Tensor             # (B,) bool
    info: Dict[str, torch.Tensor]


class RegimeSweepMG:
    """Parameterized rho-Coupled Multi-Hop Graph Markov Game (Horizon T=20, |A|=3).

    Tests:
    - Continuous sweep of strategic coupling rho in [-1, +1] (+1 = pure coordination / homophily,
      -1 = pure anti-coordination / heterophily, 0 = independent unary).
    - Balanced topologies (`topology='balanced'`: two intra-cooperative clusters linked by
      rho-coupled inter-cluster bridges, or bipartite ring-chord) vs. Frustrated odd-cycle
      topologies (`topology='frustrated'`: triangle-rich chordal ring where every neighborhood
      contains K3 triangles!).
    - Multi-hop information propagation: only a random subset of anchor nodes directly sees the
      latent context cue `c_t in {0, 1, 2}`, requiring multi-hop GNN propagation while respecting
      edge strategic signs.
    - `unary_dominance` flag: tests Peer A/B counterexample where pairwise curvature is negative
      (submodular -0.3) yet ego unary reward (+1.5) strongly favors a single dominant action.
    """

    def __init__(
        self,
        batch_size: int = 256,
        num_agents: int = 12,
        rho: float = -1.0,
        topology: str = "frustrated",
        unary_dominance: bool = False,
        blind_regime: bool = False,
        horizon: int = 20,
        device: str = "cuda",
    ):
        self.B = batch_size
        self.N = num_agents
        self.rho = float(rho)
        self.topology = topology
        self.unary_dominance = unary_dominance
        self.blind_regime = blind_regime
        self.horizon = horizon
        self.device = torch.device(device)
        self.num_actions = 3
        self.obs_dim = 8
        self.state_dim = 11
        self.t = 0

        self.adj = torch.zeros(self.B, self.N, self.N, device=self.device)
        self.edge_sign = torch.zeros(self.B, self.N, self.N, device=self.device)
        self.context = torch.zeros(self.B, dtype=torch.long, device=self.device)
        self.is_anchor = torch.zeros(self.B, self.N, device=self.device)
        self.local_pref = torch.zeros(self.B, self.N, self.num_actions, device=self.device)
        self.prev_act = torch.zeros(self.B, self.N, self.num_actions, device=self.device)
        self.regime_flag = torch.zeros(self.B, 1, device=self.device)
        self._base_adj, self._base_sign = self._init_base_template()

    def _init_base_template(self) -> Tuple[torch.Tensor, torch.Tensor]:
        N, dev = self.N, self.device
        base_adj = torch.zeros(N, N, device=dev)
        base_sign = torch.zeros(N, N, device=dev)

        if self.topology == "balanced":
            half = N // 2
            for i in range(half):
                j = (i + 1) % half
                base_adj[i, j] = base_adj[j, i] = 1.0
                base_sign[i, j] = base_sign[j, i] = 1.0
                i2, j2 = half + i, half + j
                base_adj[i2, j2] = base_adj[j2, i2] = 1.0
                base_sign[i2, j2] = base_sign[j2, i2] = 1.0
                base_adj[i, i2] = base_adj[i2, i] = 1.0
                base_sign[i, i2] = base_sign[i2, i] = self.rho
                k2 = half + ((i + 1) % half)
                base_adj[i, k2] = base_adj[k2, i] = 1.0
                base_sign[i, k2] = base_sign[k2, i] = self.rho
        else:
            for i in range(N):
                for offset in (1, 2):
                    j = (i + offset) % N
                    base_adj[i, j] = base_adj[j, i] = 1.0
                    base_sign[i, j] = base_sign[j, i] = self.rho
        return base_adj, base_sign

    def _build_graphs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, dev = self.B, self.N, self.device
        # Randomly permute node indices independently for EVERY batch environment to destroy slot leakage!
        noise = torch.rand(B, N, device=dev)
        perm = noise.argsort(dim=-1)  # (B, N)
        adj = self._base_adj.unsqueeze(0).expand(B, N, N)
        sign = self._base_sign.unsqueeze(0).expand(B, N, N)
        idx_i = perm.unsqueeze(-1).expand(B, N, N)
        idx_j = perm.unsqueeze(-2).expand(B, N, N)
        adj_p = adj.gather(1, idx_i).gather(2, idx_j)
        sign_p = sign.gather(1, idx_i).gather(2, idx_j)
        return adj_p, sign_p

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.t = 0
        self.adj, self.edge_sign = self._build_graphs()
        self.prev_act.zero_()
        self._sample_step_state()
        return self._get_obs(), self.adj, self._get_state(), self.edge_sign

    def _sample_step_state(self):
        B, N, dev = self.B, self.N, self.device
        self.context = torch.randint(0, self.num_actions, (B,), device=dev)
        # 25% random anchor agents observe the global context cue; others must infer via multi-hop comm
        anchor_mask = (torch.rand(B, N, device=dev) < 0.34).float()
        # Ensure at least 2 anchors per env
        top2 = torch.rand(B, N, device=dev).topk(2, dim=-1).indices
        anchor_mask.scatter_(1, top2, 1.0)
        self.is_anchor = anchor_mask

        ctx_onehot = F.one_hot(self.context, self.num_actions).float()  # (B, 3)
        if self.unary_dominance:
            # Unary utility strongly favors `context` action (+1.6) while pairwise coupling is weakly submodular (-0.3)
            self.local_pref = 1.6 * ctx_onehot.unsqueeze(1).expand(B, N, -1) + 0.05 * torch.randn(B, N, 3, device=dev)
            self.edge_sign = -0.3 * self.adj
            self.regime_flag = torch.ones(B, 1, device=dev)
        else:
            # Mild anchor preference (+0.25) guides global alignment without overriding pairwise strategic coupling (|rho| up to 1.0)
            self.local_pref = 0.25 * ctx_onehot.unsqueeze(1) * self.is_anchor.unsqueeze(-1)
            self.regime_flag = torch.full((B, 1), self.rho, device=dev)

    def _get_obs(self) -> torch.Tensor:
        # Local observation (8D):
        # [0..2]: masked local cue (visible to anchors, 0 for non-anchors unless unary_dominance)
        # [3]: is_anchor indicator
        # [4..6]: agent's own previous action one-hot
        # [7]: observable coupling regime feature (local context sensor: rho + small sensor noise)
        cue = self.local_pref if self.unary_dominance else (
            F.one_hot(self.context, self.num_actions).float().unsqueeze(1) * self.is_anchor.unsqueeze(-1)
        )
        if self.blind_regime:
            reg_sensor = torch.zeros(self.B, self.N, 1, device=self.device)
        else:
            reg_sensor = self.regime_flag.unsqueeze(1).expand(self.B, self.N, 1) + 0.03 * torch.randn(
                self.B, self.N, 1, device=self.device
            )
        return torch.cat([cue, self.is_anchor.unsqueeze(-1), self.prev_act, reg_sensor], dim=-1)

    def _get_state(self) -> torch.Tensor:
        # Full state for CTDE critic (11D): obs (8D) + full unmasked context one-hot (3D)
        ctx_full = F.one_hot(self.context, self.num_actions).float().unsqueeze(1).expand(self.B, self.N, -1)
        return torch.cat([self._get_obs(), ctx_full], dim=-1)

    def step(self, actions: torch.Tensor) -> StepBatch:
        # actions: (B, N) in {0, 1, 2}
        B, N, A = self.B, self.N, self.num_actions
        act_oh = F.one_hot(actions, A).float()  # (B, N, 3)

        # 1. Unary payoff: mean_i local_pref[i, a_i]
        unary_r = (self.local_pref * act_oh).sum(dim=-1).mean(dim=-1)  # (B,)

        # 2. Pairwise strategic payoff using centered simplex inner product:
        # <tilde_phi(a_i), tilde_phi(a_j)> = +2/3 if a_i == a_j else -1/3 (span = 1.0!)
        centered = act_oh - (1.0 / A)  # (B, N, 3)
        sim = torch.bmm(centered, centered.transpose(1, 2))  # (B, N, N), +2/3 match, -1/3 distinct
        num_edges = self.adj.sum(dim=(-1, -2)).clamp(min=1.0)  # directed edge count 2|E|
        pair_r = (self.edge_sign * sim).sum(dim=(-1, -2)) / num_edges * 1.5  # scaled so match=+1*w, distinct=-0.5*w

        rewards = unary_r + pair_r

        # Diagnostics: match rate on positive edges vs differentiation rate on negative edges
        same_mat = (actions.unsqueeze(-1) == actions.unsqueeze(-2)).float()
        pos_mask = (self.edge_sign > 0.05).float()
        neg_mask = (self.edge_sign < -0.05).float()
        pos_coord = ((same_mat * pos_mask).sum(dim=(-1, -2)) / pos_mask.sum(dim=(-1, -2)).clamp(min=1.0))
        neg_anticoord = (((1.0 - same_mat) * neg_mask).sum(dim=(-1, -2)) / neg_mask.sum(dim=(-1, -2)).clamp(min=1.0))
        if self.unary_dominance:
            task_success = (actions == self.context.unsqueeze(-1)).float().mean(dim=-1)
        elif self.rho < -0.05:
            task_success = neg_anticoord if self.topology != "balanced" else 0.5 * (pos_coord + neg_anticoord)
        elif self.rho > 0.05:
            task_success = pos_coord
        else:
            task_success = (actions == self.context.unsqueeze(-1)).float().mean(dim=-1)

        self.prev_act = act_oh
        self.t += 1
        done = torch.full((B,), self.t >= self.horizon, dtype=torch.bool, device=self.device)
        if not done[0]:
            self._sample_step_state()

        oracle_pol = torch.tanh(self.edge_sign * 3.0) * self.adj
        return StepBatch(
            obs=self._get_obs(),
            adj=self.adj,
            global_state=self._get_state(),
            oracle_polarity=oracle_pol,
            rewards=rewards,
            done=done,
            info={"success": task_success, "neg_anticoord": neg_anticoord, "pos_coord": pos_coord},
        )


class DynamicSplitNav:
    """State-Dependent Homophily -> Heterophily 2D Cooperative Physics (Horizon T=35, |A|=5).

    N homogeneous ID-free agents start in a staging group at distance ~2.2 from a cluster of N
    distinct targets near the origin.
    - When far from target zone (dist > r_split = 1.05): **Strategic Homophily (C_ij > 0)** —
      agents experience headwind drag reduced by cohesive formation velocity alignment with neighbors!
    - When inside target zone (dist <= r_split = 1.05): **Strategic Heterophily (C_ij < 0)** —
      exclusive submodular target coverage rewards spreading across distinct targets while penalizing
      inter-agent crowding/collisions!
    Supports zero-shot scale transfer across N in {4, 8, 16, 32, 64}.
    """

    def __init__(
        self,
        batch_size: int = 256,
        num_agents: int = 8,
        horizon: int = 35,
        device: str = "cuda",
    ):
        self.B = batch_size
        self.N = num_agents
        self.horizon = horizon
        self.device = torch.device(device)
        self.num_actions = 5  # 0:stay, 1:+x, 2:-x, 3:+y, 4:-y
        self.obs_dim = 10
        self.state_dim = 12
        self.r_split = 1.05
        # Scale arena size lightly with sqrt(N/8) to preserve local density for zero-shot N=4..64 transfer!
        self.scale = math.sqrt(max(self.N, 4) / 8.0)
        self.r_comm = 1.15
        self.dt = 0.16
        self.t = 0

        dirs = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=self.device
        )
        self.action_dirs = dirs
        self.pos = torch.zeros(self.B, self.N, 2, device=self.device)
        self.vel = torch.zeros(self.B, self.N, 2, device=self.device)
        self.landmarks = torch.zeros(self.B, self.N, 2, device=self.device)

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, dev = self.B, self.N, self.device
        self.t = 0
        # Random approach angle per episode so policies cannot memorize fixed compass directions
        base_theta = torch.rand(B, 1, device=dev) * (2.0 * math.pi)
        center_start = torch.stack([torch.cos(base_theta), torch.sin(base_theta)], dim=-1) * (2.1 * self.scale)
        # Tight initial cluster (nearly symmetric ego positions!)
        self.pos = center_start + 0.18 * self.scale * torch.randn(B, N, 2, device=dev)
        self.vel = torch.zeros(B, N, 2, device=dev)

        # N landmarks arranged on randomized ring/disc around origin (permuted across slots!)
        angles = torch.linspace(0, 2.0 * math.pi * (1.0 - 1.0 / N), N, device=dev).unsqueeze(0) + (
            torch.rand(B, 1, device=dev) * 2.0 * math.pi
        )
        radii = (0.55 * self.scale) * (0.75 + 0.4 * torch.rand(B, N, device=dev))
        lms = torch.stack([radii * torch.cos(angles), radii * torch.sin(angles)], dim=-1)
        perm = torch.rand(B, N, device=dev).argsort(dim=-1)
        self.landmarks = lms.gather(1, perm.unsqueeze(-1).expand(B, N, 2))

        adj, oracle_pol = self._compute_graph()
        return self._get_obs(adj), adj, self._get_state(adj), oracle_pol

    def _compute_graph(self) -> Tuple[torch.Tensor, torch.Tensor]:
        diff = self.pos.unsqueeze(2) - self.pos.unsqueeze(1)  # (B, N, N, 2)
        dist = diff.norm(dim=-1)
        eye = torch.eye(self.N, device=self.device, dtype=torch.bool).unsqueeze(0)
        adj = ((dist <= self.r_comm) & (~eye)).float()
        # Ensure at least k=3 nearest neighbors connected during approach/dispersion
        k_nn = min(3, self.N - 1)
        dist_masked = dist.masked_fill(eye, 1e6)
        knn_idx = dist_masked.topk(k_nn, dim=-1, largest=False).indices
        knn_adj = torch.zeros_like(adj).scatter_(-1, knn_idx, 1.0)
        adj = ((adj + knn_adj + knn_adj.transpose(1, 2)) > 0).float()

        # Analytical strategic polarity transitions smoothly from +1 (far cohesive approach)
        # to -1 (near target zone anti-crowding dispersion)!
        radial_d = self.pos.norm(dim=-1) / self.scale  # (B, N)
        pair_d = 0.5 * (radial_d.unsqueeze(-1) + radial_d.unsqueeze(-2))
        oracle_pol = torch.tanh((pair_d - self.r_split) * 3.5) * adj
        return adj, oracle_pol

    def _get_obs(self, adj: torch.Tensor) -> torch.Tensor:
        # Permutation-invariant ego observation (10D, independent of N!):
        # [0..1]: normalized ego position p_i / scale
        # [2..3]: ego velocity v_i
        # [4..5]: relative vector to nearest landmark
        # [6..7]: relative vector to 2nd-nearest landmark (local target geometry)
        # [8]: normalized distance to target-cluster center (indicates approach vs split zone!)
        # [9]: local neighbor crowding density
        lm_diff = self.landmarks.unsqueeze(1) - self.pos.unsqueeze(2)  # (B, N, N_lm, 2)
        lm_dist = lm_diff.norm(dim=-1)  # (B, N, N_lm)
        k2 = min(2, self.N)
        top2_idx = lm_dist.topk(k2, dim=-1, largest=False).indices  # (B, N, 2)
        nearest_1 = lm_diff.gather(2, top2_idx[:, :, 0:1].unsqueeze(-1).expand(-1, -1, 1, 2)).squeeze(2)
        nearest_2 = lm_diff.gather(2, top2_idx[:, :, -1:].unsqueeze(-1).expand(-1, -1, 1, 2)).squeeze(2)

        center_dist = (self.pos.norm(dim=-1, keepdim=True) / self.scale) - self.r_split
        deg_density = (adj.sum(dim=-1, keepdim=True) / max(self.N - 1, 1))
        return torch.cat(
            [self.pos / self.scale, self.vel, nearest_1 / self.scale, nearest_2 / self.scale, center_dist, deg_density],
            dim=-1,
        )

    def _get_state(self, adj: torch.Tensor) -> torch.Tensor:
        obs = self._get_obs(adj)
        mean_pos = (self.pos.mean(dim=1, keepdim=True).expand_as(self.pos)) / self.scale
        return torch.cat([obs, mean_pos], dim=-1)

    def step(self, actions: torch.Tensor) -> StepBatch:
        prev_radial = self.pos.norm(dim=-1) / self.scale
        thrust = self.action_dirs[actions]  # (B, N, 2)
        self.vel = 0.50 * self.vel + 0.92 * thrust
        self.pos = self.pos + self.dt * self.vel

        adj, oracle_pol = self._compute_graph()
        radial_d = self.pos.norm(dim=-1) / self.scale  # (B, N)

        # Pairwise heading similarity in centered simplex basis (+4/5 match, -1/5 distinct)
        act_oh = F.one_hot(actions, self.num_actions).float()
        phi = act_oh - (1.0 / self.num_actions)
        act_sim = torch.bmm(phi, phi.transpose(1, 2))  # (B, N, N)
        dir_edges = adj.sum(dim=(-1, -2)).clamp(min=1.0)

        # Active movement mask so idling outside r_split never earns formation reward
        moving = (actions > 0).float()
        move_pair = moving.unsqueeze(-1) * moving.unsqueeze(-2)
        pos_pol = oracle_pol.clamp(min=0.0) * move_pair
        neg_pol = oracle_pol.clamp(max=0.0)  # penalize colliding headings/idling inside target zone!
        # Scale negative anti-coordination by 2.4x so distinct headings inside split zone (+0.48) + coverage (+1.6)
        # strongly dominate lingering outside (+0.36)!
        strategic_pair_r = ((0.45 * pos_pol + 2.20 * neg_pol) * act_sim).sum(dim=(-1, -2)) / dir_edges

        inward_prog = ((prev_radial - radial_d) * (prev_radial > 0.65).float()).mean(dim=-1) * 2.2
        dist_pen = -0.35 * (radial_d - 0.55).clamp(min=0.0).mean(dim=-1)

        lm_dist = (self.pos.unsqueeze(2) - self.landmarks.unsqueeze(1)).norm(dim=-1) / self.scale
        min_lm_dist = lm_dist.min(dim=1).values  # (B, N_lm)
        coverage_r = torch.exp(-min_lm_dist.pow(2) / 0.18).mean(dim=-1) * 1.65

        ag_dist = (self.pos.unsqueeze(2) - self.pos.unsqueeze(1)).norm(dim=-1) / self.scale
        eye = torch.eye(self.N, device=self.device, dtype=torch.bool).unsqueeze(0)
        in_split = (radial_d <= self.r_split).float()
        in_split_pair = (in_split.unsqueeze(-1) * in_split.unsqueeze(-2)) * (~eye).float()
        crowd_pen = (torch.exp(-ag_dist.pow(2) / 0.10) * in_split_pair).sum(dim=(-1, -2)) / self.N * 0.45

        rewards = strategic_pair_r + inward_prog + dist_pen + coverage_r - crowd_pen
        in_zone_frac = (radial_d <= self.r_split + 0.15).float().mean(dim=-1)
        diff_act_rate = (((actions.unsqueeze(-1) != actions.unsqueeze(-2)).float() * adj).sum(dim=(-1, -2)) / dir_edges)
        covered_frac = in_zone_frac * (0.50 * (min_lm_dist < 0.36).float().mean(dim=-1) + 0.50 * diff_act_rate)

        self.t += 1
        done = torch.full((self.B,), self.t >= self.horizon, dtype=torch.bool, device=self.device)
        return StepBatch(
            obs=self._get_obs(adj),
            adj=adj,
            global_state=self._get_state(adj),
            oracle_polarity=oracle_pol,
            rewards=rewards,
            done=done,
            info={"success": covered_frac, "coverage": covered_frac, "crowd_pen": crowd_pen},
        )


class FlankingEncirclement:
    """Cooperative Evasive Prey Encirclement on Frustrated Proximity Cliques (Horizon T=35, |A|=5).

    N=6 homogeneous pursuers chase an evasive prey that flees away from the mean pursuer vector!
    - Because the prey flees the pursuer centroid, if all pursuers homogenize and chase from the
      same side (standard unsigned GCN/GAT smoothing!), the prey escapes effortlessly!
    - Capturing the prey requires surrounding it at capture ring R_cap = 0.65 across well-separated
      angular sectors (frustrated multi-way angular repulsion across all nearby pursuer pairs!).
    """

    def __init__(
        self,
        batch_size: int = 256,
        num_agents: int = 6,
        horizon: int = 35,
        device: str = "cuda",
    ):
        self.B = batch_size
        self.N = num_agents
        self.horizon = horizon
        self.device = torch.device(device)
        self.num_actions = 5
        self.obs_dim = 9
        self.state_dim = 11
        self.r_cap = 0.65
        self.dt = 0.16
        self.t = 0
        self.action_dirs = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=self.device
        )
        self.pos = torch.zeros(self.B, self.N, 2, device=self.device)
        self.vel = torch.zeros(self.B, self.N, 2, device=self.device)
        self.prey_pos = torch.zeros(self.B, 1, 2, device=self.device)
        self.prey_vel = torch.zeros(self.B, 1, 2, device=self.device)

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, dev = self.B, self.N, self.device
        self.t = 0
        theta = torch.rand(B, 1, device=dev) * 2.0 * math.pi
        pack_center = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1) * 1.4
        # Pursuers start in a compact pack on ONE side of the prey -> must break symmetry & flank left/right!
        self.pos = pack_center + 0.16 * torch.randn(B, N, 2, device=dev)
        self.vel = torch.zeros(B, N, 2, device=dev)
        self.prey_pos = 0.15 * torch.randn(B, 1, 2, device=dev)
        self.prey_vel = torch.zeros(B, 1, 2, device=dev)
        adj, pol = self._compute_graph()
        return self._get_obs(adj), adj, self._get_state(adj), pol

    def _compute_graph(self) -> Tuple[torch.Tensor, torch.Tensor]:
        diff = self.pos.unsqueeze(2) - self.pos.unsqueeze(1)
        dist = diff.norm(dim=-1)
        eye = torch.eye(self.N, device=self.device, dtype=torch.bool).unsqueeze(0)
        k_nn = min(3, self.N - 1)
        knn_idx = dist.masked_fill(eye, 1e6).topk(k_nn, dim=-1, largest=False).indices
        knn_adj = torch.zeros(self.B, self.N, self.N, device=self.device).scatter_(-1, knn_idx, 1.0)
        adj = (((dist <= 1.45) & (~eye)).float() + knn_adj + knn_adj.transpose(1, 2) > 0).float()

        rel = F.normalize(self.pos - self.prey_pos + 1e-6, dim=-1)
        ang_cos = torch.bmm(rel, rel.transpose(1, 2))
        oracle_pol = -torch.tanh((ang_cos + 0.55) * 2.5) * adj
        return adj, oracle_pol

    def _get_obs(self, adj: torch.Tensor) -> torch.Tensor:
        rel_prey = self.prey_pos - self.pos  # (B, N, 2)
        d_prey = rel_prey.norm(dim=-1, keepdim=True)
        return torch.cat([self.pos, self.vel, rel_prey, self.prey_vel.expand(-1, self.N, -1), d_prey], dim=-1)

    def _get_state(self, adj: torch.Tensor) -> torch.Tensor:
        obs = self._get_obs(adj)
        centroid_rel = (self.pos.mean(dim=1, keepdim=True) - self.prey_pos).expand(-1, self.N, -1)
        return torch.cat([obs, centroid_rel], dim=-1)

    def step(self, actions: torch.Tensor) -> StepBatch:
        # Prey-relative polar action frame (100% ego-observable from rel_prey!):
        # 0: direct-radial-in, 1: wide-flank-CW, 2: wide-flank-CCW, 3: tight-flank-CW, 4: tight-flank-CCW
        to_prey = F.normalize(self.prey_pos - self.pos + 1e-6, dim=-1)
        tang_cw = torch.stack([to_prey[..., 1], -to_prey[..., 0]], dim=-1)
        tang_ccw = -tang_cw
        w_cw = F.normalize(0.32 * to_prey + 0.95 * tang_cw, dim=-1)
        w_ccw = F.normalize(0.32 * to_prey + 0.95 * tang_ccw, dim=-1)
        ob_cw = F.normalize(0.72 * to_prey + 0.69 * tang_cw, dim=-1)
        ob_ccw = F.normalize(0.72 * to_prey + 0.69 * tang_ccw, dim=-1)
        polar_basis = torch.stack([to_prey, w_cw, w_ccw, ob_cw, ob_ccw], dim=2)  # (B, N, 5, 2)
        act_oh = F.one_hot(actions, 5).float()
        thrust = (polar_basis * act_oh.unsqueeze(-1)).sum(dim=2)

        self.vel = 0.45 * self.vel + 0.90 * thrust
        self.pos = self.pos + self.dt * self.vel

        rel_p = self.pos - self.prey_pos
        d_p = rel_p.norm(dim=-1, keepdim=True).clamp(min=0.18)
        u_before = rel_p / d_p
        imbalance_vec = u_before.mean(dim=1, keepdim=True)
        flee_dir = -F.normalize(imbalance_vec + 1e-6, dim=-1)
        escape_speed = 1.15 * (imbalance_vec.norm(dim=-1, keepdim=True)).clamp(min=0.0, max=1.0)
        self.prey_vel = 0.45 * self.prey_vel + escape_speed * flee_dir
        self.prey_pos = (self.prey_pos + self.dt * self.prey_vel).clamp(-2.6, 2.6)

        adj, oracle_pol = self._compute_graph()
        rel_after = self.pos - self.prey_pos
        dist_prey = rel_after.norm(dim=-1)

        ring_r = torch.exp(-(dist_prey - self.r_cap).pow(2) / 0.25).mean(dim=-1) * 1.0
        u_vec = F.normalize(rel_after + 1e-6, dim=-1)
        encircle_balance = 1.0 - u_vec.mean(dim=1).norm(dim=-1)

        phi = act_oh - 0.2
        maneuver_sim = torch.bmm(phi, phi.transpose(1, 2))
        dir_edges = adj.sum(dim=(-1, -2)).clamp(min=1.0)
        flank_anticoord_r = -(maneuver_sim * adj).sum(dim=(-1, -2)) / dir_edges * 1.15

        captured = ((encircle_balance > 0.64) & (dist_prey.mean(dim=-1) < 1.05)).float()
        diff_maneuver = 1.0 - (((actions.unsqueeze(-1) == actions.unsqueeze(-2)).float() * adj).sum(dim=(-1, -2)) / dir_edges)
        encircle_score = 0.50 * encircle_balance + 0.50 * diff_maneuver
        rewards = ring_r + 1.15 * encircle_balance + flank_anticoord_r + 0.75 * captured

        self.t += 1
        done = torch.full((self.B,), self.t >= self.horizon, dtype=torch.bool, device=self.device)
        return StepBatch(
            obs=self._get_obs(adj),
            adj=adj,
            global_state=self._get_state(adj),
            oracle_polarity=oracle_pol,
            rewards=rewards,
            done=done,
            info={"success": encircle_score, "captured": captured, "encircle_balance": encircle_balance},
        )


class MultiHopAntiCollision:
    """Frustrated Geometric Graph Resource Allocation with Multi-Hop Relay Sync (Horizon T=25, |A|=4).

    N nodes on a 2D Random Geometric Graph (rich in frustrated triangles K3!) select 1 of 4 discrete
    channels per step:
    - 1-hop neighbors suffer severe collision penalty if they choose the SAME channel (a_i == a_j) ->
      frustrated k-coloring anti-coordination (w_ij < 0 on 1-hop edges!).
    - Source nodes observe an active sub-band parity `b_t in {0, 1}` (channels {0,1} vs {2,3}) that
      yields a network throughput bonus across the connected component, requiring multi-hop relay of
      sub-band parity `{0,1}` vs `{2,3}` WHILE anti-coordinating specific channels (0 vs 1, or 2 vs 3)
      among 1-hop neighbors!
    Supports seamless zero-shot scale transfer across N in {4, 8, 12, 16, 32, 64}.
    """

    def __init__(
        self,
        batch_size: int = 256,
        num_agents: int = 12,
        horizon: int = 25,
        device: str = "cuda",
    ):
        self.B = batch_size
        self.N = num_agents
        self.horizon = horizon
        self.device = torch.device(device)
        self.num_actions = 4
        self.obs_dim = 10
        self.state_dim = 12
        self.t = 0

        self.coords = torch.zeros(self.B, self.N, 2, device=self.device)
        self.adj = torch.zeros(self.B, self.N, self.N, device=self.device)
        self.subband = torch.zeros(self.B, dtype=torch.long, device=self.device)
        self.is_gateway = torch.zeros(self.B, self.N, device=self.device)
        self.ego_quality = torch.zeros(self.B, self.N, 4, device=self.device)
        self.prev_act = torch.zeros(self.B, self.N, 4, device=self.device)

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, dev = self.B, self.N, self.device
        self.t = 0
        box = math.sqrt(max(N, 4) / 12.0)
        self.coords = torch.rand(B, N, 2, device=dev) * box
        dist = (self.coords.unsqueeze(2) - self.coords.unsqueeze(1)).norm(dim=-1)
        eye = torch.eye(N, device=dev, dtype=torch.bool).unsqueeze(0)
        k_nn = min(3, N - 1)
        knn_idx = dist.masked_fill(eye, 1e6).topk(k_nn, dim=-1, largest=False).indices
        knn_adj = torch.zeros(B, N, N, device=dev).scatter_(-1, knn_idx, 1.0)
        self.adj = (((dist <= 0.42) & (~eye)).float() + knn_adj + knn_adj.transpose(1, 2) > 0).float()
        self.prev_act.zero_()
        self._sample_demand()
        return self._get_obs(), self.adj, self._get_state(), -0.95 * self.adj

    def _sample_demand(self):
        B, N, dev = self.B, self.N, self.device
        self.subband = torch.randint(0, 2, (B,), device=dev)  # 0 -> {0,1} preferred; 1 -> {2,3} preferred
        gw = (torch.rand(B, N, device=dev) < 0.30).float()
        top1 = torch.rand(B, N, device=dev).topk(min(2, N), dim=-1).indices
        gw.scatter_(1, top1, 1.0)
        self.is_gateway = gw
        # Mild random ego channel quality jitter
        self.ego_quality = 0.15 * torch.randn(B, N, 4, device=dev)

    def _get_obs(self) -> torch.Tensor:
        sb_oh = F.one_hot(self.subband, 2).float().unsqueeze(1) * self.is_gateway.unsqueeze(-1)  # 2D
        deg_norm = (self.adj.sum(dim=-1, keepdim=True) / 6.0).clamp(max=2.0)  # 1D
        prev_feat = torch.stack(
            [self.prev_act[:, :, 0] + self.prev_act[:, :, 1], self.prev_act[:, :, 0] + self.prev_act[:, :, 2]], dim=-1
        )
        return torch.cat([sb_oh, self.is_gateway.unsqueeze(-1), self.ego_quality, prev_feat, deg_norm], dim=-1)

    def _get_state(self) -> torch.Tensor:
        sb_full = F.one_hot(self.subband, 2).float().unsqueeze(1).expand(self.B, self.N, 2)
        return torch.cat([self._get_obs(), sb_full], dim=-1)

    def step(self, actions: torch.Tensor) -> StepBatch:
        act_oh = F.one_hot(actions, 4).float()
        ego_r = (self.ego_quality * act_oh).sum(dim=-1).mean(dim=-1)

        chosen_sb = (actions >= 2).long()
        sb_match = (chosen_sb == self.subband.unsqueeze(-1)).float().mean(dim=-1)

        same_ch = (actions.unsqueeze(-1) == actions.unsqueeze(-2)).float() * self.adj
        num_dir_edges = self.adj.sum(dim=(-1, -2)).clamp(min=1.0)
        collision_rate = same_ch.sum(dim=(-1, -2)) / num_dir_edges
        collision_free = 1.0 - collision_rate

        rewards = ego_r + 0.55 * sb_match + 1.25 * collision_free - 0.5 * collision_rate
        joint_success = collision_free * (0.5 + 0.5 * sb_match)

        self.prev_act = act_oh
        self.t += 1
        done = torch.full((self.B,), self.t >= self.horizon, dtype=torch.bool, device=self.device)
        if (not done[0]) and (self.t % 5 == 0):
            self._sample_demand()

        return StepBatch(
            obs=self._get_obs(),
            adj=self.adj,
            global_state=self._get_state(),
            oracle_polarity=-0.95 * self.adj,
            rewards=rewards,
            done=done,
            info={"success": joint_success, "collision_free": collision_free, "sb_match": sb_match},
        )


class SignedCoalitionMG:
    """Zero-Leakage Balanced Signed-Coalition Graph Markov Game (|A|=2, T=20).

    Directly tests mixed-polarity coordination where positive (+1 intra-coalition) and negative
    (-1 inter-coalition) strategic couplings coexist around every node at every timestep:
    - Zero regime scalar in obs or global_state.
    - Zero 0-hop coalition ID leakage: agents observe O(2)-rotated local phase vectors
      v_i = z_i * (cos phi_0, sin phi_0) with phi_0 ~ Unif[0, 2*pi), whose single-node marginal is
      uniform on S^1, while pairwise inner product <v_i, v_j> = z_i z_j identifies edge polarity
      on 1-hop pairs (Assumption 1).
    - Only random anchors inside ONE randomly chosen coalition observe target action c_t in {0, 1};
      all other agents in both coalitions must infer coalition-aligned or anti-aligned actions via
      multi-hop signed message passing.
    - Because |A|=2, every active edge has a unique action pair (0, 1) and universal scalar
      curvature sign sign(C_ij) = z_i z_j across all joint contexts.
    """

    def __init__(
        self,
        batch_size: int = 256,
        num_agents: int = 12,
        horizon: int = 20,
        device: str = "cuda",
    ):
        assert num_agents >= 4 and num_agents % 2 == 0, "SignedCoalitionMG requires even num_agents >= 4"
        self.B = batch_size
        self.N = num_agents
        self.horizon = horizon
        self.device = torch.device(device)
        self.num_actions = 2
        self.obs_dim = 7
        self.state_dim = 10
        self.t = 0

        self.adj = torch.zeros(self.B, self.N, self.N, device=self.device)
        self.edge_sign = torch.zeros(self.B, self.N, self.N, device=self.device)
        self.coalition_z = torch.zeros(self.B, self.N, device=self.device)
        self.context = torch.zeros(self.B, dtype=torch.long, device=self.device)
        self.anc_sign = torch.ones(self.B, device=self.device)
        self.is_anchor = torch.zeros(self.B, self.N, device=self.device)
        self.phase_vec = torch.zeros(self.B, self.N, 2, device=self.device)
        self.prev_act = torch.zeros(self.B, self.N, self.num_actions, device=self.device)
        self._base_adj, self._base_sign, self._base_z = self._init_base_template()

    def _init_base_template(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, half, dev = self.N, self.N // 2, self.device
        base_adj = torch.zeros(N, N, device=dev)
        base_sign = torch.zeros(N, N, device=dev)
        base_z = torch.cat([torch.ones(half, device=dev), -torch.ones(half, device=dev)], dim=0)
        for i in range(half):
            j = (i + 1) % half
            if i != j:
                base_adj[i, j] = base_adj[j, i] = 1.0
                base_sign[i, j] = base_sign[j, i] = 1.0
            i2, j2 = half + i, half + j
            if i2 != j2:
                base_adj[i2, j2] = base_adj[j2, i2] = 1.0
                base_sign[i2, j2] = base_sign[j2, i2] = 1.0
            base_adj[i, i2] = base_adj[i2, i] = 1.0
            base_sign[i, i2] = base_sign[i2, i] = -1.0
            if half > 2:
                k2 = half + ((i + 1) % half)
                base_adj[i, k2] = base_adj[k2, i] = 1.0
                base_sign[i, k2] = base_sign[k2, i] = -1.0
        return base_adj, base_sign, base_z

    def _build_graphs(self):
        B, N, dev = self.B, self.N, self.device
        perm = torch.rand(B, N, device=dev).argsort(dim=-1)
        idx_i = perm.unsqueeze(-1).expand(B, N, N)
        idx_j = perm.unsqueeze(-2).expand(B, N, N)
        self.adj = self._base_adj.unsqueeze(0).expand(B, N, N).gather(1, idx_i).gather(2, idx_j)
        self.edge_sign = self._base_sign.unsqueeze(0).expand(B, N, N).gather(1, idx_i).gather(2, idx_j)
        self.coalition_z = self._base_z.unsqueeze(0).expand(B, N).gather(1, perm)

    def _sample_step_state(self):
        B, N, dev = self.B, self.N, self.device
        self.context = torch.randint(0, 2, (B,), device=dev)
        self.anc_sign = torch.where(torch.rand(B, device=dev) < 0.5, torch.ones(B, device=dev), -torch.ones(B, device=dev))
        in_anc_coal = (self.coalition_z == self.anc_sign.unsqueeze(-1))
        scores = torch.where(in_anc_coal, torch.rand(B, N, device=dev), torch.full((B, N), -1.0, device=dev))
        k_anc = max(2, N // 4)
        top_idx = scores.topk(k_anc, dim=-1).indices
        self.is_anchor.zero_()
        self.is_anchor.scatter_(1, top_idx, 1.0)

        phi0 = 2.0 * math.pi * torch.rand(B, 1, device=dev)
        u0 = torch.stack([torch.cos(phi0), torch.sin(phi0)], dim=-1)  # (B, 1, 2)
        self.phase_vec = self.coalition_z.unsqueeze(-1) * u0 + 0.02 * torch.randn(B, N, 2, device=dev)

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.t = 0
        self._build_graphs()
        self.prev_act.zero_()
        self._sample_step_state()
        return self._get_obs(), self.adj, self._get_state(), self.edge_sign

    def _opt_actions(self) -> torch.Tensor:
        same_as_anc = (self.coalition_z == self.anc_sign.unsqueeze(-1))
        ctx_exp = self.context.unsqueeze(-1).expand(self.B, self.N)
        return torch.where(same_as_anc, ctx_exp, 1 - ctx_exp)

    def _get_obs(self) -> torch.Tensor:
        cue = F.one_hot(self.context, 2).float().unsqueeze(1) * self.is_anchor.unsqueeze(-1)
        return torch.cat([cue, self.is_anchor.unsqueeze(-1), self.prev_act, self.phase_vec], dim=-1)

    def _get_state(self) -> torch.Tensor:
        opt_oh = F.one_hot(self._opt_actions(), 2).float()
        return torch.cat([self._get_obs(), self.coalition_z.unsqueeze(-1), opt_oh], dim=-1)

    def step(self, actions: torch.Tensor) -> StepBatch:
        B, N = self.B, self.N
        act_oh = F.one_hot(actions, 2).float()
        anc_match = ((actions == self.context.unsqueeze(-1)).float() * self.is_anchor).sum(dim=-1) / self.is_anchor.sum(dim=-1).clamp(min=1.0)
        unary_r = 1.80 * anc_match

        centered = act_oh - 0.5  # (B, N, 2)
        sim = 2.0 * torch.bmm(centered, centered.transpose(1, 2))  # +1 if match, -1 if distinct
        num_dir_edges = self.adj.sum(dim=(-1, -2)).clamp(min=1.0)
        pair_r = (self.edge_sign * sim).sum(dim=(-1, -2)) / num_dir_edges
        rewards = unary_r + pair_r

        opt_acc = (actions == self._opt_actions()).float().mean(dim=-1)
        same_mat = (actions.unsqueeze(-1) == actions.unsqueeze(-2)).float()
        pos_mask = (self.edge_sign > 0.05).float()
        neg_mask = (self.edge_sign < -0.05).float()
        pos_coord = (same_mat * pos_mask).sum(dim=(-1, -2)) / pos_mask.sum(dim=(-1, -2)).clamp(min=1.0)
        neg_anti = ((1.0 - same_mat) * neg_mask).sum(dim=(-1, -2)) / neg_mask.sum(dim=(-1, -2)).clamp(min=1.0)

        self.prev_act = act_oh
        self.t += 1
        done = torch.full((B,), self.t >= self.horizon, dtype=torch.bool, device=self.device)
        if not done[0]:
            self._sample_step_state()

        return StepBatch(
            obs=self._get_obs(),
            adj=self.adj,
            global_state=self._get_state(),
            oracle_polarity=self.edge_sign * self.adj,
            rewards=rewards,
            done=done,
            info={"success": opt_acc, "pos_coord": pos_coord, "neg_anticoord": neg_anti},
        )


def make_env(name: str, batch_size: int = 256, num_agents: int | None = None, device: str = "cuda", **kwargs):
    if name == "regime_sweep":
        return RegimeSweepMG(batch_size=batch_size, num_agents=num_agents or 12, device=device, **kwargs)
    if name == "signed_coalition":
        return SignedCoalitionMG(batch_size=batch_size, num_agents=num_agents or 12, device=device, **kwargs)
    if name == "dynamic_split":
        return DynamicSplitNav(batch_size=batch_size, num_agents=num_agents or 8, device=device, **kwargs)
    if name == "flanking":
        return FlankingEncirclement(batch_size=batch_size, num_agents=num_agents or 6, device=device, **kwargs)
    if name == "multihop":
        return MultiHopAntiCollision(batch_size=batch_size, num_agents=num_agents or 12, device=device, **kwargs)
    raise ValueError(f"Unknown env: {name}")
