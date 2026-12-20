"""Round-3 ARIS Causal Falsification & Zero-Leakage Verification Suite (5 Paired Seeds).

Directly executes every empirical check requested by `codex/gpt-6.3-astra` in Round-2 review:
1. Re-runs `SGL-ShuffledSign` (5 seeds) across all Block-4 tasks after repairing `polarity_mode='shuffled'`
   to permute actual undirected active-edge weights deterministically per cached `(obs, xi)` (preserving
   exact edge magnitudes & sign counts with PPO importance ratio == 1.0).
2. Evaluates all 11 Block-4 variants (5 seeds) on `SignedCoalition-MG` (zero regime scalar, O(2)-rotated
   local phases with uniform 0-hop marginals, |A|=2 exact scalar curvature, mixed +1/-1 edges per node).
3. Adds `SGL-FixedNeg` zero-shot scale transfer (`N_train=8 -> {4,8,16,32,64}`) on `DynamicSplit-Nav`
   and `MultiHop-AntiCollision`, plus full 7-method zero-shot scale transfer on `SignedCoalition-MG`.
4. Executes Frozen-Policy Sign-Permutation Interventions (saving 5-seed `.pt` checkpoints and per-seed
   learning curves) comparing frozen `SGL-MARL` policies under `learned`, `shuffled` (exact multiset),
   `fixed_neg`, `unsigned`, and `inverted` edge signs with identical rollout seeds, alongside a
   5-seed `blind_regime=True` (`obs[..., 7] == 0`) verification on `RegimeSweep-MG` (rho = -1.0).
"""
from __future__ import annotations

import copy
import json
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.algos import METHOD_REGISTRY, evaluate_policy, set_seed, train_marl
from scripts.run_experiments import summarize_seeds

SEEDS = [0, 1, 2, 3, 4]
EVAL_SCALES = [4, 8, 16, 32, 64]


def main():
    ckpt_dir = os.path.join(ROOT, "results", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # PART 1: Repair SGL-ShuffledSign & Add SignedCoalition-MG in Block 4
    # ------------------------------------------------------------------
    p4 = os.path.join(ROOT, "results", "block4_ablations.json")
    with open(p4, "r", encoding="utf-8") as f:
        b4 = json.load(f)

    existing_tasks = [
        ("RegimeHomophily-K3", "regime_sweep", {"rho": 1.0, "topology": "frustrated", "num_agents": 12}, 3),
        ("RegimeHeterophily-K6", "regime_sweep", {"rho": -1.0, "topology": "frustrated", "num_agents": 12}, 6),
        ("DynamicSplit-Nav", "dynamic_split", {"num_agents": 8}, 3),
        ("Flanking-Encirclement", "flanking", {"num_agents": 6}, 3),
        ("MultiHop-AntiCollision", "multihop", {"num_agents": 12}, 3),
    ]
    for t_label, env_name, kw, K in existing_tasks:
        runs = [
            train_marl("SGL-ShuffledSign", env_name, kw, seed=s, num_updates=90, num_layers=K, device="cuda")[2]
            for s in SEEDS
        ]
        summ = summarize_seeds(runs)
        b4["results"][t_label]["SGL-ShuffledSign"] = summ
        print(
            f"[R3-ShuffledFix {t_label:22s}] SGL-ShuffledSign  : ret={summ['return_mean']:7.3f}±{summ['return_std']:5.3f} "
            f"| succ={summ['success_mean']*100:5.1f}%",
            flush=True,
        )

    sc_label = "SignedCoalition-MG"
    if sc_label not in b4["tasks"]:
        b4["tasks"].append(sc_label)
    b4["results"][sc_label] = {}
    for v in b4["variants"]:
        runs = []
        for s in SEEDS:
            actor, _, ev = train_marl(v, "signed_coalition", {"num_agents": 12}, seed=s, num_updates=90, num_layers=3, device="cuda")
            runs.append(ev)
            if v == "SGL-MARL":
                torch.save(actor.state_dict(), os.path.join(ckpt_dir, f"sgl_marl_signed_coalition_seed{s}.pt"))
        summ = summarize_seeds(runs)
        b4["results"][sc_label][v] = summ
        print(
            f"[R3-SignedCoal  {sc_label:22s}] {v:18s}: ret={summ['return_mean']:7.3f}±{summ['return_std']:5.3f} "
            f"| acc={summ['success_mean']*100:5.1f}%±{summ['success_std']*100:4.1f}%",
            flush=True,
        )

    with open(p4, "w", encoding="utf-8") as f:
        json.dump(b4, f, indent=2)
    print("Updated ->", p4, flush=True)

    # ------------------------------------------------------------------
    # PART 2: Zero-Shot Scale Transfer (SGL-FixedNeg + SignedCoalition-MG)
    # ------------------------------------------------------------------
    p3 = os.path.join(ROOT, "results", "block3_scale_transfer.json")
    with open(p3, "r", encoding="utf-8") as f:
        b3 = json.load(f)

    for env_label, env_name in [("DynamicSplit-Nav", "dynamic_split"), ("MultiHop-AntiCollision", "multihop")]:
        if "SGL-FixedNeg" not in b3["results"][env_label]:
            trained = [
                train_marl("SGL-FixedNeg", env_name, {"num_agents": 8}, seed=s, num_updates=90, num_layers=3, device="cuda")[0]
                for s in SEEDS
            ]
            sdict = {}
            for n_eval in EVAL_SCALES:
                eval_runs = []
                for s_idx, actor in enumerate(trained):
                    set_seed(500 + s_idx * 10 + n_eval)
                    ev = evaluate_policy(actor, None, METHOD_REGISTRY["SGL-FixedNeg"], env_name, {"num_agents": n_eval}, num_episodes=128, device="cuda")
                    ev["wall_time_sec"] = 0.0
                    ev["num_params"] = sum(p.numel() for p in actor.parameters())
                    eval_runs.append(ev)
                sdict[str(n_eval)] = summarize_seeds(eval_runs)
            b3["results"][env_label]["SGL-FixedNeg"] = sdict
            print(
                f"[R3-ScaleFixedNeg {env_label:22s}] N=8->{sdict['8']['success_mean']*100:5.1f}% | N=64->{sdict['64']['success_mean']*100:5.1f}% (ret64={sdict['64']['return_mean']:7.2f})",
                flush=True,
            )

    b3["results"]["SignedCoalition-MG"] = {}
    for m in ["MAPPO-ID", "GAT-MAPPO", "EgoMinusNbr-MAPPO", "FAGCN-MAPPO", "SGL-Unsigned", "SGL-FixedNeg", "SGL-MARL"]:
        trained = [
            train_marl(m, "signed_coalition", {"num_agents": 8}, seed=s, num_updates=90, num_layers=3, device="cuda")[0]
            for s in SEEDS
        ]
        sdict = {}
        for n_eval in EVAL_SCALES:
            eval_runs = []
            for s_idx, actor in enumerate(trained):
                set_seed(700 + s_idx * 10 + n_eval)
                ev = evaluate_policy(actor, None, METHOD_REGISTRY[m], "signed_coalition", {"num_agents": n_eval}, num_episodes=128, device="cuda")
                ev["wall_time_sec"] = 0.0
                ev["num_params"] = sum(p.numel() for p in actor.parameters())
                eval_runs.append(ev)
            sdict[str(n_eval)] = summarize_seeds(eval_runs)
        b3["results"]["SignedCoalition-MG"][m] = sdict
        print(
            f"[R3-ScaleCoal     {m:18s}] N=4:{sdict['4']['success_mean']*100:5.1f}% | N=8:{sdict['8']['success_mean']*100:5.1f}% | N=64:{sdict['64']['success_mean']*100:5.1f}%",
            flush=True,
        )

    with open(p3, "w", encoding="utf-8") as f:
        json.dump(b3, f, indent=2)
    print("Updated ->", p3, flush=True)

    # ------------------------------------------------------------------
    # PART 3: Frozen-Policy Interventions & Zero-Regime-Sensor Control
    # ------------------------------------------------------------------
    frozen_tasks = [
        ("SignedCoalition-MG", "signed_coalition", {"num_agents": 12}, 3),
        ("RegimeHet-Blind", "regime_sweep", {"rho": -1.0, "topology": "frustrated", "num_agents": 12, "blind_regime": True}, 3),
        ("DynamicSplit-Nav", "dynamic_split", {"num_agents": 8}, 3),
        ("Flanking-Encirclement", "flanking", {"num_agents": 6}, 3),
        ("MultiHop-AntiCollision", "multihop", {"num_agents": 12}, 3),
    ]
    modes = ["learned", "shuffled", "fixed_neg", "unsigned", "inverted"]
    b5 = {"seeds": SEEDS, "modes": modes, "frozen_interventions": {}, "blind_regime_control": {}, "per_seed_curves": {}}

    # Blind-regime comparison (obs[..., 7] == 0.0)
    for m in ["GAT-MAPPO", "SGL-Unsigned", "SGL-FixedNeg", "SGL-MARL"]:
        runs = [
            train_marl(m, "regime_sweep", {"rho": -1.0, "topology": "frustrated", "num_agents": 12, "blind_regime": True}, seed=s, num_updates=90, num_layers=3, device="cuda")[2]
            for s in SEEDS
        ]
        b5["blind_regime_control"][m] = summarize_seeds(runs)
        print(
            f"[R3-BlindRegime] {m:16s}: ret={b5['blind_regime_control'][m]['return_mean']:6.3f}±{b5['blind_regime_control'][m]['return_std']:5.3f} "
            f"| anti={b5['blind_regime_control'][m]['success_mean']*100:5.1f}%",
            flush=True,
        )

    for t_label, env_name, kw, K in frozen_tasks:
        b5["frozen_interventions"][t_label] = {}
        b5["per_seed_curves"][t_label] = []
        actors = []
        for s in SEEDS:
            actor, _, ev = train_marl("SGL-MARL", env_name, kw, seed=s, num_updates=90, num_layers=K, device="cuda")
            torch.save(actor.state_dict(), os.path.join(ckpt_dir, f"sgl_marl_{env_name}_seed{s}.pt"))
            actors.append(actor)
            b5["per_seed_curves"][t_label].append({"seed": s, "curve": ev["learning_curve"]})

        for mode in modes:
            mode_runs = []
            for s_idx, actor in enumerate(actors):
                actor_copy = copy.deepcopy(actor).eval()
                actor_copy.polarity_mode = mode
                set_seed(1000 + s_idx)
                ev = evaluate_policy(actor_copy, None, METHOD_REGISTRY["SGL-MARL"], env_name, kw, num_episodes=256, device="cuda")
                ev["wall_time_sec"] = 0.0
                ev["num_params"] = sum(p.numel() for p in actor_copy.parameters())
                mode_runs.append(ev)
            summ = summarize_seeds(mode_runs)
            b5["frozen_interventions"][t_label][mode] = summ
            print(
                f"[R3-Frozen {t_label:22s}] mode={mode:10s}: ret={summ['return_mean']:7.3f}±{summ['return_std']:5.3f} | metric={summ['success_mean']*100:5.1f}%±{summ['success_std']*100:4.1f}%",
                flush=True,
            )

    p5 = os.path.join(ROOT, "results", "block5_frozen_interventions.json")
    with open(p5, "w", encoding="utf-8") as f:
        json.dump(b5, f, indent=2)
    print("Saved ->", p5, flush=True)


if __name__ == "__main__":
    main()
