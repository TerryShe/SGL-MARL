"""Reproducible 5-Seed GPU Experiment Suite for SGL-MARL (Blocks B1, B2, B3, B4).

Saves raw per-seed metrics, learning curves, parameter counts, and summary statistics
directly to `results/*.json` with zero hardcoded numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.algos import METHOD_REGISTRY, evaluate_policy, train_marl

RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def summarize_seeds(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    rets = [r["return_mean"] for r in seed_runs]
    succs = [r["final_success"] for r in seed_runs]
    dirs = [r["dirichlet_ratio"] for r in seed_runs]
    apols = [r["actor_pol_acc"] for r in seed_runs if r.get("actor_pol_acc") is not None]
    cpols = [r["critic_pol_acc"] for r in seed_runs if r.get("critic_pol_acc") is not None]
    out: Dict[str, Any] = {
        "num_seeds": len(seed_runs),
        "return_mean": float(np.mean(rets)),
        "return_std": float(np.std(rets, ddof=1) if len(rets) > 1 else 0.0),
        "per_seed_returns": [round(float(x), 4) for x in rets],
        "success_mean": float(np.mean(succs)),
        "success_std": float(np.std(succs, ddof=1) if len(succs) > 1 else 0.0),
        "per_seed_success": [round(float(x), 4) for x in succs],
        "dirichlet_mean": float(np.mean(dirs)),
        "dirichlet_std": float(np.std(dirs, ddof=1) if len(dirs) > 1 else 0.0),
        "actor_pol_acc_mean": float(np.mean(apols)) if apols else None,
        "critic_pol_acc_mean": float(np.mean(cpols)) if cpols else None,
        "num_params": seed_runs[0].get("num_params", 0),
        "mean_wall_sec": float(np.mean([r.get("wall_time_sec", 0.0) for r in seed_runs])),
    }
    # Aggregate learning curves if present
    if "learning_curve" in seed_runs[0]:
        steps = [pt["update"] for pt in seed_runs[0]["learning_curve"]]
        lc_mean, lc_std = [], []
        for idx in range(len(steps)):
            vals = [r["learning_curve"][idx]["return_mean"] for r in seed_runs]
            lc_mean.append(round(float(np.mean(vals)), 4))
            lc_std.append(round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4))
        out["curve_updates"] = steps
        out["curve_return_mean"] = lc_mean
        out["curve_return_std"] = lc_std
    if "step_pred_polarity" in seed_runs[0]:
        pred_mat = np.array([r["step_pred_polarity"] for r in seed_runs])
        orac_mat = np.array([r["step_oracle_polarity"] for r in seed_runs])
        out["step_pred_polarity_mean"] = np.round(pred_mat.mean(axis=0), 4).tolist()
        out["step_pred_polarity_std"] = np.round(pred_mat.std(axis=0), 4).tolist()
        out["step_oracle_polarity_mean"] = np.round(orac_mat.mean(axis=0), 4).tolist()
    return out


def run_block1(seeds: List[int], num_updates: int = 75, device: str = "cuda"):
    """Block 1: (rho, K) 2D phase sweep + balanced vs frustrated depth curves + unary dominance control."""
    print("\n================ BLOCK 1: (rho, K) Phase Sweep & Frustrated Depth Analysis ================", flush=True)
    rhos = [-1.0, -0.5, 0.0, 0.5, 1.0]
    depths = [1, 2, 4, 6, 8]
    heatmap_methods = ["GAT-MAPPO", "SGL-MARL"]
    data: Dict[str, Any] = {"rhos": rhos, "depths": depths, "frustrated_grid": {}, "balanced_depth_rho_neg1": {}, "unary_control": {}}

    for m in heatmap_methods:
        data["frustrated_grid"][m] = {}
        for rho in rhos:
            data["frustrated_grid"][m][str(rho)] = {}
            for K in depths:
                runs = []
                for s in seeds:
                    _, _, r = train_marl(
                        m, "regime_sweep", {"rho": rho, "topology": "frustrated"},
                        seed=s, num_updates=num_updates, num_layers=K, device=device
                    )
                    runs.append(r)
                summ = summarize_seeds(runs)
                data["frustrated_grid"][m][str(rho)][str(K)] = summ
                print(
                    f"[B1-Frustrated] {m:15s} rho={rho:+4.1f} K={K}: "
                    f"ret={summ['return_mean']:6.2f}±{summ['return_std']:4.2f} "
                    f"succ={summ['success_mean']*100:5.1f}% dirE={summ['dirichlet_mean']:.3f}",
                    flush=True,
                )

    # Balanced topology depth sweep at rho = -1.0
    depth_methods = ["GCN-MAPPO", "GAT-MAPPO", "Res-GAT-MAPPO", "EgoMinusNbr-MAPPO", "FAGCN-MAPPO", "SGL-NoRMSNorm", "SGL-MARL"]
    for m in depth_methods:
        data["balanced_depth_rho_neg1"][m] = {}
        for K in depths:
            runs = [
                train_marl(
                    m, "regime_sweep", {"rho": -1.0, "topology": "balanced"},
                    seed=s, num_updates=num_updates, num_layers=K, device=device
                )[2]
                for s in seeds
            ]
            summ = summarize_seeds(runs)
            data["balanced_depth_rho_neg1"][m][str(K)] = summ
            print(
                f"[B1-Balanced]   {m:17s} K={K}: ret={summ['return_mean']:6.2f}±{summ['return_std']:4.2f} "
                f"succ={summ['success_mean']*100:5.1f}% dirE={summ['dirichlet_mean']:.3f}",
                flush=True,
            )

    # Frustrated K sweep at rho=-1.0 across all comparison & ablation depth baselines
    for m in ["GCN-MAPPO", "Res-GAT-MAPPO", "EgoMinusNbr-MAPPO", "FAGCN-MAPPO", "SGL-NoRMSNorm", "Oracle-Signed"]:
        data["frustrated_grid"].setdefault(m, {})["-1.0"] = {}
        for K in depths:
            runs = [
                train_marl(
                    m, "regime_sweep", {"rho": -1.0, "topology": "frustrated"},
                    seed=s, num_updates=num_updates, num_layers=K, device=device
                )[2]
                for s in seeds
            ]
            summ = summarize_seeds(runs)
            data["frustrated_grid"][m]["-1.0"][str(K)] = summ
            print(
                f"[B1-FrustExtra] {m:17s} K={K}: ret={summ['return_mean']:6.2f}±{summ['return_std']:4.2f} "
                f"dirE={summ['dirichlet_mean']:.3f}",
                flush=True,
            )

    # Unary-Dominated Submodular Control (Peer A & Peer B counterexample test!)
    for m in ["GAT-MAPPO", "EgoMinusNbr-MAPPO", "SGL-NoEgoDecouple", "SGL-MARL"]:
        runs = [
            train_marl(
                m, "regime_sweep", {"rho": -0.3, "topology": "frustrated", "unary_dominance": True},
                seed=s, num_updates=90, num_layers=3, device=device
            )[2]
            for s in seeds
        ]
        summ = summarize_seeds(runs)
        data["unary_control"][m] = summ
        print(f"[B1-UnaryCtrl]  {m:18s}: ret={summ['return_mean']:6.2f}±{summ['return_std']:4.2f} opt_act={summ['success_mean']*100:5.1f}%", flush=True)

    out_path = os.path.join(RESULTS_DIR, "block1_phase_sweep.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved Block 1 -> {out_path}")


def run_block2(seeds: List[int], num_updates: int = 95, device: str = "cuda"):
    """Block 2: Main 10-Method Comparison across 4 Pure MARL+GNN Benchmarks."""
    print("\n================ BLOCK 2: Main Multi-Seed Benchmark Suite (10 Methods x 4 Tasks) ================")
    tasks = [
        ("RegimeHeterophily-Frust", "regime_sweep", {"rho": -1.0, "topology": "frustrated", "num_agents": 12}),
        ("DynamicSplit-Nav", "dynamic_split", {"num_agents": 8}),
        ("Flanking-Encirclement", "flanking", {"num_agents": 6}),
        ("MultiHop-AntiCollision", "multihop", {"num_agents": 12}),
    ]
    methods = [
        "IPPO", "MAPPO", "MAPPO-ID", "QMIX",
        "GCN-MAPPO", "GAT-MAPPO", "Res-GAT-MAPPO",
        "EgoMinusNbr-MAPPO", "FAGCN-MAPPO", "SGL-MARL",
    ]
    data: Dict[str, Any] = {"tasks": [t[0] for t in tasks], "methods": methods, "results": {}}

    for task_label, env_name, env_kw in tasks:
        data["results"][task_label] = {}
        for m in methods:
            runs = []
            rec_traj = (env_name == "dynamic_split" and m == "SGL-MARL")
            for s in seeds:
                _, _, r = train_marl(
                    m, env_name, env_kw, seed=s, num_updates=num_updates,
                    num_layers=3, device=device, record_trajectory=rec_traj
                )
                runs.append(r)
            summ = summarize_seeds(runs)
            data["results"][task_label][m] = summ
            print(
                f"[B2 {task_label:23s}] {m:17s}: ret={summ['return_mean']:7.3f}±{summ['return_std']:5.3f} "
                f"| succ={summ['success_mean']*100:5.1f}%±{summ['success_std']*100:4.1f}% "
                f"| aPol={summ['actor_pol_acc_mean']}",
                flush=True,
            )

    out_path = os.path.join(RESULTS_DIR, "block2_main_benchmarks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved Block 2 -> {out_path}")


def run_block3(seeds: List[int], num_updates: int = 95, device: str = "cuda"):
    """Block 3: Zero-Shot Population Scale Generalization (Train N=8 -> Test N in {4, 8, 16, 32, 64})."""
    print("\n================ BLOCK 3: Zero-Shot Population Scale Generalization (N=8 -> 4..64) ================")
    eval_scales = [4, 8, 16, 32, 64]
    methods = ["MAPPO-ID", "GCN-MAPPO", "GAT-MAPPO", "Res-GAT-MAPPO", "FAGCN-MAPPO", "SGL-MARL"]
    envs = [("DynamicSplit-Nav", "dynamic_split"), ("MultiHop-AntiCollision", "multihop")]
    data: Dict[str, Any] = {"train_N": 8, "eval_scales": eval_scales, "results": {}}

    for label, env_name in envs:
        data["results"][label] = {}
        for m in methods:
            scale_runs: Dict[str, List[Dict[str, Any]]] = {str(n): [] for n in eval_scales}
            spec = METHOD_REGISTRY[m]
            for s in seeds:
                actor, critic, _ = train_marl(
                    m, env_name, {"num_agents": 8}, seed=s, num_updates=num_updates, num_layers=3, device=device
                )
                for n_eval in eval_scales:
                    ep_batch = 128 if n_eval <= 32 else 64
                    ev = evaluate_policy(actor, critic, spec, env_name, {"num_agents": n_eval}, num_episodes=ep_batch, device=device)
                    scale_runs[str(n_eval)].append(ev)

            data["results"][label][m] = {}
            msg_parts = []
            for n_eval in eval_scales:
                summ = summarize_seeds(scale_runs[str(n_eval)])
                data["results"][label][m][str(n_eval)] = summ
                msg_parts.append(f"N={n_eval}:{summ['return_mean']:6.2f}({summ['success_mean']*100:4.1f}%)")
            print(f"[B3 {label:22s}] {m:15s} | " + " | ".join(msg_parts), flush=True)

    out_path = os.path.join(RESULTS_DIR, "block3_scale_transfer.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved Block 3 -> {out_path}")


def run_block4(seeds: List[int], num_updates: int = 90, device: str = "cuda"):
    """Block 4: 8-Variant Causal Polarity & Architectural Ablation Suite."""
    print("\n================ BLOCK 4: Causal Polarity & Architectural Ablations ================")
    variants = [
        "Oracle-Signed",
        "SGL-MARL",
        "GAT+PairCritic",
        "SGL-NoDistill",
        "SGL-NoRMSNorm",
        "SGL-NoEgoDecouple",
        "SGL-NoTieBreak",
        "SGL-InvertedSign",
    ]
    tasks = [
        ("RegimeHeterophily-K6", "regime_sweep", {"rho": -1.0, "topology": "frustrated", "num_agents": 12}, 6),
        ("DynamicSplit-Nav", "dynamic_split", {"num_agents": 8}, 3),
        ("Flanking-Encirclement", "flanking", {"num_agents": 6}, 3),
    ]
    data: Dict[str, Any] = {"variants": variants, "tasks": [t[0] for t in tasks], "results": {}}

    for task_label, env_name, env_kw, K_layers in tasks:
        data["results"][task_label] = {}
        for v in variants:
            runs = [
                train_marl(
                    v, env_name, env_kw, seed=s, num_updates=num_updates, num_layers=K_layers, device=device
                )[2]
                for s in seeds
            ]
            summ = summarize_seeds(runs)
            data["results"][task_label][v] = summ
            print(
                f"[B4 {task_label:21s}] {v:18s}: ret={summ['return_mean']:7.3f}±{summ['return_std']:5.3f} "
                f"| succ={summ['success_mean']*100:5.1f}% | dirE={summ['dirichlet_mean']:.3f}",
                flush=True,
            )

    out_path = os.path.join(RESULTS_DIR, "block4_ablations.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved Block 4 -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=["b1", "b2", "b3", "b4", "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t_start = time.time()
    if args.block in ("b1", "all"):
        run_block1(args.seeds, device=args.device)
    if args.block in ("b2", "all"):
        run_block2(args.seeds, device=args.device)
    if args.block in ("b3", "all"):
        run_block3(args.seeds, device=args.device)
    if args.block in ("b4", "all"):
        run_block4(args.seeds, device=args.device)
    print(f"\nALL REQUESTED EXPERIMENT BLOCKS COMPLETED IN {(time.time() - t_start)/60.0:.2f} MIN.")


if __name__ == "__main__":
    main()
