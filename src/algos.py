"""Vectorized GPU Training & Evaluation Engine for SGL-MARL, Baselines, and Causal Ablations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .envs import make_env
from .models import (
    CentralValueCritic,
    CenteredSimplexPairwiseCritic,
    DecentralizedGraphActor,
    QMixAgentAndMixer,
)


@dataclass
class MethodSpec:
    name: str
    arch: str                      # sgl | gat | res_gat | gcn | ego_minus_nbr | fagcn | mlp | mlp_id | ippo | qmix
    use_pairwise_critic: bool = False
    distill_coef: float = 0.0
    use_tie_break: bool = True
    use_rms_norm: bool = True
    use_ego_decouple: bool = True
    polarity_mode: str = "learned"


METHOD_REGISTRY: Dict[str, MethodSpec] = {
    # Main comparative methods
    "IPPO": MethodSpec("IPPO", arch="ippo", use_pairwise_critic=False, use_tie_break=False),
    "MAPPO": MethodSpec("MAPPO", arch="mlp", use_pairwise_critic=False, use_tie_break=True),
    "MAPPO-ID": MethodSpec("MAPPO-ID", arch="mlp_id", use_pairwise_critic=False, use_tie_break=False),
    "QMIX": MethodSpec("QMIX", arch="qmix", use_pairwise_critic=False, use_tie_break=False),
    "GCN-MAPPO": MethodSpec("GCN-MAPPO", arch="gcn", use_pairwise_critic=False, use_tie_break=True),
    "GAT-MAPPO": MethodSpec("GAT-MAPPO", arch="gat", use_pairwise_critic=False, use_tie_break=True),
    "Res-GAT-MAPPO": MethodSpec("Res-GAT-MAPPO", arch="res_gat", use_pairwise_critic=False, use_tie_break=True),
    "EgoMinusNbr-MAPPO": MethodSpec("EgoMinusNbr-MAPPO", arch="ego_minus_nbr", use_pairwise_critic=False, use_tie_break=True),
    "FAGCN-MAPPO": MethodSpec("FAGCN-MAPPO", arch="fagcn", use_pairwise_critic=False, use_tie_break=True),
    "SGL-MARL": MethodSpec(
        "SGL-MARL", arch="sgl", use_pairwise_critic=True, distill_coef=0.5,
        use_tie_break=True, use_rms_norm=True, use_ego_decouple=True, polarity_mode="learned"
    ),
    # Causal & architectural ablations (Block 4)
    "Oracle-Signed": MethodSpec(
        "Oracle-Signed", arch="sgl", use_pairwise_critic=True, distill_coef=0.0,
        use_tie_break=True, use_rms_norm=True, use_ego_decouple=True, polarity_mode="oracle"
    ),
    "GAT+PairCritic": MethodSpec(
        "GAT+PairCritic", arch="gat", use_pairwise_critic=True, distill_coef=0.0, use_tie_break=True
    ),
    "SGL-NoDistill": MethodSpec(
        "SGL-NoDistill", arch="sgl", use_pairwise_critic=True, distill_coef=0.0,
        use_tie_break=True, use_rms_norm=True, use_ego_decouple=True, polarity_mode="learned"
    ),
    "SGL-NoRMSNorm": MethodSpec(
        "SGL-NoRMSNorm", arch="sgl", use_pairwise_critic=True, distill_coef=0.5,
        use_tie_break=True, use_rms_norm=False, use_ego_decouple=True, polarity_mode="learned"
    ),
    "SGL-NoEgoDecouple": MethodSpec(
        "SGL-NoEgoDecouple", arch="sgl", use_pairwise_critic=True, distill_coef=0.5,
        use_tie_break=True, use_rms_norm=True, use_ego_decouple=False, polarity_mode="learned"
    ),
    "SGL-NoTieBreak": MethodSpec(
        "SGL-NoTieBreak", arch="sgl", use_pairwise_critic=True, distill_coef=0.5,
        use_tie_break=False, use_rms_norm=True, use_ego_decouple=True, polarity_mode="learned"
    ),
    "SGL-InvertedSign": MethodSpec(
        "SGL-InvertedSign", arch="sgl", use_pairwise_critic=True, distill_coef=0.5,
        use_tie_break=True, use_rms_norm=True, use_ego_decouple=True, polarity_mode="inverted"
    ),
    "SGL-Unsigned": MethodSpec(
        "SGL-Unsigned", arch="sgl", use_pairwise_critic=True, distill_coef=0.0,
        use_tie_break=True, use_rms_norm=True, use_ego_decouple=True, polarity_mode="unsigned"
    ),
    "SGL-FixedNeg": MethodSpec(
        "SGL-FixedNeg", arch="sgl", use_pairwise_critic=True, distill_coef=0.0,
        use_tie_break=True, use_rms_norm=True, use_ego_decouple=True, polarity_mode="fixed_neg"
    ),
    "SGL-ShuffledSign": MethodSpec(
        "SGL-ShuffledSign", arch="sgl", use_pairwise_critic=True, distill_coef=0.5,
        use_tie_break=True, use_rms_norm=True, use_ego_decouple=True, polarity_mode="shuffled"
    ),
}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_policy(
    actor: nn.Module,
    critic: Optional[nn.Module],
    spec: MethodSpec,
    env_name: str,
    env_kwargs: Dict[str, Any],
    num_episodes: int = 256,
    device: str = "cuda",
    record_trajectory: bool = False,
) -> Dict[str, Any]:
    env = make_env(env_name, batch_size=num_episodes, device=device, **env_kwargs)
    obs, adj, state, oracle_pol = env.reset()
    B, N, _ = obs.shape

    ep_ret = torch.zeros(B, device=device)
    succ_hist: List[float] = []
    dir_hist: List[float] = []
    actor_pol_accs: List[float] = []
    critic_pol_accs: List[float] = []
    step_pol_mean: List[float] = []
    step_oracle_mean: List[float] = []

    for _ in range(env.horizon):
        if spec.arch == "qmix":
            assert isinstance(actor, QMixAgentAndMixer)
            q_vals = actor.q_values(obs)
            actions = q_vals.argmax(dim=-1)
            dir_hist.append(0.0)
        else:
            assert isinstance(actor, DecentralizedGraphActor)
            xi = torch.randn(B, N, actor.xi_dim, device=device) if actor.use_tie_break else None
            logits, aux = actor(obs, adj, xi=xi, oracle_polarity=oracle_pol)
            probs = torch.softmax(logits, dim=-1)
            actions = Categorical(probs=probs).sample()
            dir_hist.append(float(aux["dirichlet_ratio"].item()))

            sig_mask = (oracle_pol.abs() > 0.10) & (adj > 0.5)
            if "pred_polarity" in aux and sig_mask.any():
                p_hat = aux["pred_polarity"]
                acc = ((p_hat.sign() == oracle_pol.sign())[sig_mask]).float().mean().item()
                actor_pol_accs.append(acc)
                if record_trajectory:
                    edge_m = adj > 0.5
                    step_pol_mean.append(float(p_hat[edge_m].mean().item()))
                    step_oracle_mean.append(float(oracle_pol[edge_m].mean().item()))

            if spec.use_pairwise_critic and isinstance(critic, CenteredSimplexPairwiseCritic) and sig_mask.any():
                c_out = critic(state, adj, actions)
                c_pol = c_out["polarity"]
                c_acc = ((c_pol.sign() == oracle_pol.sign())[sig_mask]).float().mean().item()
                critic_pol_accs.append(c_acc)

        step_b = env.step(actions)
        ep_ret += step_b.rewards
        succ_hist.append(float(step_b.info["success"].mean().item()))
        obs, adj, state, oracle_pol = step_b.obs, step_b.adj, step_b.global_state, step_b.oracle_polarity

    res: Dict[str, Any] = {
        "return_mean": float(ep_ret.mean().item()),
        "return_std": float(ep_ret.std().item()),
        "final_success": float(succ_hist[-1]),
        "mean_success": float(np.mean(succ_hist)),
        "dirichlet_ratio": float(np.mean(dir_hist)) if dir_hist else 0.0,
        "actor_pol_acc": float(np.mean(actor_pol_accs)) if actor_pol_accs else None,
        "critic_pol_acc": float(np.mean(critic_pol_accs)) if critic_pol_accs else None,
    }
    if record_trajectory and step_pol_mean:
        res["step_pred_polarity"] = step_pol_mean
        res["step_oracle_polarity"] = step_oracle_mean
    return res


def train_qmix(
    spec: MethodSpec,
    env_name: str,
    env_kwargs: Dict[str, Any],
    seed: int = 0,
    num_updates: int = 90,
    batch_size: int = 192,
    hidden_dim: int = 64,
    lr: float = 2.0e-3,
    gamma: float = 0.96,
    device: str = "cuda",
) -> Tuple[nn.Module, None, Dict[str, Any]]:
    set_seed(seed)
    env = make_env(env_name, batch_size=batch_size, device=device, **env_kwargs)
    model = QMixAgentAndMixer(env.obs_dim, env.state_dim, env.num_actions, hidden_dim=hidden_dim).to(device)
    target_model = QMixAgentAndMixer(env.obs_dim, env.state_dim, env.num_actions, hidden_dim=hidden_dim).to(device)
    target_model.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    curve: List[Dict[str, float]] = []
    t0 = time.time()

    for upd in range(1, num_updates + 1):
        eps = max(0.05, 0.45 * (1.0 - upd / (0.8 * num_updates)))
        obs, adj, state, _ = env.reset()
        T = env.horizon
        B, N, _ = obs.shape

        obs_buf, st_buf, act_buf, rew_buf, nobs_buf, nst_buf, done_buf = [], [], [], [], [], [], []
        for _ in range(T):
            with torch.no_grad():
                q_vals = model.q_values(obs)
                greedy = q_vals.argmax(dim=-1)
                rand_a = torch.randint(0, env.num_actions, (B, N), device=device)
                explore = (torch.rand(B, N, device=device) < eps)
                act = torch.where(explore, rand_a, greedy)
            sb = env.step(act)
            obs_buf.append(obs)
            st_buf.append(state)
            act_buf.append(act)
            rew_buf.append(sb.rewards)
            nobs_buf.append(sb.obs)
            nst_buf.append(sb.global_state)
            done_buf.append(sb.done.float())
            obs, state = sb.obs, sb.global_state

        obs_t = torch.cat(obs_buf, dim=0)     # (T*B, N, O)
        st_t = torch.cat(st_buf, dim=0)       # (T*B, N, S)
        act_t = torch.cat(act_buf, dim=0)     # (T*B, N)
        rew_t = torch.cat(rew_buf, dim=0)     # (T*B,)
        nobs_t = torch.cat(nobs_buf, dim=0)
        nst_t = torch.cat(nst_buf, dim=0)
        done_t = torch.cat(done_buf, dim=0)

        for _ in range(4):
            idx = torch.randperm(obs_t.size(0), device=device)[:512]
            q_all = model.q_values(obs_t[idx])
            q_chosen = q_all.gather(-1, act_t[idx].unsqueeze(-1)).squeeze(-1)
            q_tot = model.mix(q_chosen, st_t[idx])

            with torch.no_grad():
                next_act = model.q_values(nobs_t[idx]).argmax(dim=-1, keepdim=True)
                nq_chosen = target_model.q_values(nobs_t[idx]).gather(-1, next_act).squeeze(-1)
                nq_tot = target_model.mix(nq_chosen, nst_t[idx])
                y = rew_t[idx] + gamma * (1.0 - done_t[idx]) * nq_tot

            loss = F.smooth_l1_loss(q_tot, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        with torch.no_grad():
            for p, tp in zip(model.parameters(), target_model.parameters()):
                tp.data.mul_(0.95).add_(0.05 * p.data)

        if upd == 1 or upd % max(1, num_updates // 8) == 0 or upd == num_updates:
            ev = evaluate_policy(model, None, spec, env_name, env_kwargs, num_episodes=128, device=device)
            curve.append({"update": upd, "return_mean": ev["return_mean"], "success": ev["final_success"]})

    final_ev = evaluate_policy(model, None, spec, env_name, env_kwargs, num_episodes=256, device=device)
    final_ev["learning_curve"] = curve
    final_ev["wall_time_sec"] = round(time.time() - t0, 2)
    final_ev["num_params"] = sum(p.numel() for p in model.parameters())
    return model, None, final_ev


def train_marl(
    method_name: str,
    env_name: str,
    env_kwargs: Optional[Dict[str, Any]] = None,
    seed: int = 0,
    num_updates: int = 90,
    batch_size: int = 192,
    hidden_dim: int = 64,
    num_layers: int = 3,
    lr: float = 2.2e-3,
    gamma: float = 0.96,
    gae_lambda: float = 0.94,
    clip_eps: float = 0.2,
    ent_coef: float = 0.015,
    ppo_epochs: int = 2,
    device: str = "cuda",
    record_trajectory: bool = False,
) -> Tuple[nn.Module, Optional[nn.Module], Dict[str, Any]]:
    env_kwargs = dict(env_kwargs or {})
    spec = METHOD_REGISTRY[method_name]
    if spec.arch == "qmix":
        return train_qmix(
            spec, env_name, env_kwargs, seed=seed, num_updates=num_updates,
            batch_size=batch_size, hidden_dim=hidden_dim, device=device
        )

    set_seed(seed)
    env = make_env(env_name, batch_size=batch_size, device=device, **env_kwargs)
    actor = DecentralizedGraphActor(
        obs_dim=env.obs_dim,
        num_actions=env.num_actions,
        arch=spec.arch,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        xi_dim=4,
        train_num_agents=env.N,
        use_tie_break=spec.use_tie_break,
        use_rms_norm=spec.use_rms_norm,
        use_ego_decouple=spec.use_ego_decouple,
        polarity_mode=spec.polarity_mode,
    ).to(device)

    if spec.use_pairwise_critic:
        critic: nn.Module = CenteredSimplexPairwiseCritic(
            state_dim=env.state_dim, num_actions=env.num_actions, hidden_dim=hidden_dim
        ).to(device)
        v_critic: Optional[nn.Module] = CentralValueCritic(
            state_dim=env.state_dim, hidden_dim=hidden_dim, local_only=False
        ).to(device)
    elif spec.arch == "ippo":
        critic = CentralValueCritic(state_dim=env.obs_dim, hidden_dim=hidden_dim, local_only=True).to(device)
        v_critic = None
    else:
        critic = CentralValueCritic(state_dim=env.state_dim, hidden_dim=hidden_dim, local_only=False).to(device)
        v_critic = None

    params = list(actor.parameters()) + list(critic.parameters()) + (list(v_critic.parameters()) if v_critic is not None else [])
    opt = torch.optim.Adam(params, lr=lr)

    curve: List[Dict[str, float]] = []
    t0 = time.time()

    for upd in range(1, num_updates + 1):
        cur_ent = ent_coef * max(0.25, 1.0 - 0.75 * (upd / num_updates))
        obs, adj, state, oracle_pol = env.reset()
        T = env.horizon
        B, N, _ = obs.shape

        obs_l, adj_l, st_l, xi_l, opol_l, act_l, logp_l, rew_l, val_l, cf_l = (
            [], [], [], [], [], [], [], [], [], []
        )

        for _ in range(T):
            xi = torch.randn(B, N, actor.xi_dim, device=device) if actor.use_tie_break else torch.zeros(B, N, 1, device=device)
            with torch.no_grad():
                logits, _ = actor(obs, adj, xi=xi if actor.use_tie_break else None, oracle_polarity=oracle_pol)
                probs = torch.softmax(logits, dim=-1)
                dist = Categorical(probs=probs)
                act = dist.sample()
                logp = dist.log_prob(act)  # (B, N)

                if spec.use_pairwise_critic:
                    assert isinstance(critic, CenteredSimplexPairwiseCritic) and v_critic is not None
                    val = v_critic(state)      # (B,) clean multi-step state value baseline V(s_t)
                    cout = critic(state, adj, act, probs=probs)
                    cf_base_offset = cout["cf_adv"]  # (B, N) exact O(|A|) unbiased COMA marginal advantage in true reward units!
                elif spec.arch == "ippo":
                    val = critic(obs)          # (B, N)
                    cf_base_offset = torch.zeros_like(logp)
                else:
                    val = critic(state)        # (B,)
                    cf_base_offset = torch.zeros_like(logp)

            sb = env.step(act)
            obs_l.append(obs)
            adj_l.append(adj)
            st_l.append(state)
            xi_l.append(xi)
            opol_l.append(oracle_pol)
            act_l.append(act)
            logp_l.append(logp)
            rew_l.append(sb.rewards)
            val_l.append(val)
            cf_l.append(cf_base_offset)

            obs, adj, state, oracle_pol = sb.obs, sb.adj, sb.global_state, sb.oracle_polarity

        # GAE(lambda) computation (episodic horizon T ends with done=True -> bootstrap V_T = 0)
        rew_t = torch.stack(rew_l, dim=0)    # (T, B)
        val_t = torch.stack(val_l, dim=0)    # (T, B) or (T, B, N)
        if spec.arch == "ippo":
            rew_exp = rew_t.unsqueeze(-1).expand_as(val_t)
            adv_t = torch.zeros_like(val_t)
            gae = torch.zeros(B, N, device=device)
            for t in reversed(range(T)):
                next_v = val_t[t + 1] if t + 1 < T else torch.zeros_like(gae)
                delta = rew_exp[t] + gamma * next_v - val_t[t]
                gae = delta + gamma * gae_lambda * gae
                adv_t[t] = gae
            ret_t = adv_t + val_t  # (T, B, N)
            td1_t = ret_t
        else:
            adv_team = torch.zeros_like(val_t)  # (T, B)
            td1_t = torch.zeros_like(val_t)     # (T, B) sharp 1-step Bellman target for pairwise Q_tot!
            gae = torch.zeros(B, device=device)
            for t in reversed(range(T)):
                next_v = val_t[t + 1] if t + 1 < T else torch.zeros_like(gae)
                td1_t[t] = rew_t[t] + gamma * next_v
                delta = td1_t[t] - val_t[t]
                gae = delta + gamma * gae_lambda * gae
                adv_team[t] = gae
            ret_t = adv_team + val_t  # (T, B)

            if spec.use_pairwise_critic:
                # Unbiased additive decomposition in true physical reward units (never distort unary/pairwise ratio!)
                cf_adv_t = torch.stack(cf_l, dim=0)  # (T, B, N), zero-mean under pi_i!
                # Weight N-scaled marginal credit so per-agent pairwise counterfactual delta aligns with team TD delta
                adv_t = adv_team.unsqueeze(-1) + (N * 0.35) * cf_adv_t
            else:
                adv_t = adv_team.unsqueeze(-1).expand(T, B, N)

        # Flatten (T, B, ...) -> (T*B, ...)
        TB = T * B
        f_obs = torch.stack(obs_l, dim=0).reshape(TB, N, -1)
        f_adj = torch.stack(adj_l, dim=0).reshape(TB, N, N)
        f_st = torch.stack(st_l, dim=0).reshape(TB, N, -1)
        f_xi = torch.stack(xi_l, dim=0).reshape(TB, N, -1)
        f_opol = torch.stack(opol_l, dim=0).reshape(TB, N, N)
        f_act = torch.stack(act_l, dim=0).reshape(TB, N)
        f_logp = torch.stack(logp_l, dim=0).reshape(TB, N)
        f_adv = adv_t.reshape(TB, N)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-6)
        f_ret = ret_t.reshape(TB, N) if spec.arch == "ippo" else ret_t.reshape(TB)
        f_rew = rew_t.reshape(TB, 1).expand(TB, N) if spec.arch == "ippo" else rew_t.reshape(TB)
        f_td_delta = (td1_t - val_t).reshape(TB) if spec.arch != "ippo" else torch.zeros(TB, device=device)

        mb_size = min(3840, TB)
        for _ in range(ppo_epochs):
            perm = torch.randperm(TB, device=device)
            for start in range(0, TB, mb_size):
                mb = perm[start : start + mb_size]
                if mb.numel() < 128:
                    continue
                xi_mb = f_xi[mb] if actor.use_tie_break else None
                logits, aux = actor(f_obs[mb], f_adj[mb], xi=xi_mb, oracle_polarity=f_opol[mb])
                probs = torch.softmax(logits, dim=-1)
                dist = Categorical(probs=probs)
                new_logp = dist.log_prob(f_act[mb])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - f_logp[mb])
                surr1 = ratio * f_adv[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * f_adv[mb]
                policy_loss = -torch.min(surr1, surr2).mean()

                distill_loss = torch.tensor(0.0, device=device)
                if spec.use_pairwise_critic:
                    assert isinstance(critic, CenteredSimplexPairwiseCritic) and v_critic is not None
                    v_pred = v_critic(f_st[mb])
                    cout = critic(f_st[mb], f_adj[mb], f_act[mb], probs=probs.detach())
                    # Train pairwise interaction critic on instantaneous 1-step TD reward/advantage r_t + 0.25*delta_t
                    # so p_ij(s_t) isolates exact step-t strategic curvature without multi-step horizon blurring!
                    inst_target = f_rew[mb] + 0.25 * f_td_delta[mb]
                    critic_loss = F.mse_loss(v_pred, f_ret[mb]) + F.mse_loss(cout["q_tot"], inst_target)
                    if spec.distill_coef > 0.0 and "pred_polarity" in aux:
                        edge_mask = (f_adj[mb] > 0.5).float()
                        diff_sq = (aux["pred_polarity"] - cout["polarity"].detach()).pow(2) * edge_mask
                        distill_loss = diff_sq.sum() / edge_mask.sum().clamp(min=1.0)
                elif spec.arch == "ippo":
                    v_pred = critic(f_obs[mb])
                    critic_loss = F.mse_loss(v_pred, f_ret[mb])
                else:
                    v_pred = critic(f_st[mb])
                    critic_loss = F.mse_loss(v_pred, f_ret[mb])

                loss = policy_loss + 0.5 * critic_loss - cur_ent * entropy + spec.distill_coef * distill_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.5)
                opt.step()

        if upd == 1 or upd % max(1, num_updates // 8) == 0 or upd == num_updates:
            ev = evaluate_policy(actor, critic, spec, env_name, env_kwargs, num_episodes=128, device=device)
            curve.append({"update": upd, "return_mean": ev["return_mean"], "success": ev["final_success"]})

    final_ev = evaluate_policy(
        actor, critic, spec, env_name, env_kwargs, num_episodes=256, device=device, record_trajectory=record_trajectory
    )
    final_ev["learning_curve"] = curve
    final_ev["wall_time_sec"] = round(time.time() - t0, 2)
    final_ev["num_params"] = sum(p.numel() for p in actor.parameters())
    return actor, critic, final_ev
