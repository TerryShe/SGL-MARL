"""Run 5-Seed Architecture-Matched Dual-Stream Controls requested in Round 1 ARIS Review.

Adds `SGL-Unsigned` (same 48/24 dual-stream + ego-decoupled + RMSNorm + Pairwise Critic, W_s = +A),
`SGL-FixedNeg` (W_s = -A), and `SGL-ShuffledSign` (random symmetric signs), plus `MultiHop-AntiCollision`
to `results/block4_ablations.json`.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.algos import train_marl
from scripts.run_experiments import summarize_seeds


def main():
    p = os.path.join(ROOT, "results", "block4_ablations.json")
    with open(p, "r", encoding="utf-8") as f:
        b4 = json.load(f)

    tasks = [
        ("RegimeHomophily-K3", "regime_sweep", {"rho": 1.0, "topology": "frustrated", "num_agents": 12}, 3),
        ("RegimeHeterophily-K6", "regime_sweep", {"rho": -1.0, "topology": "frustrated", "num_agents": 12}, 6),
        ("DynamicSplit-Nav", "dynamic_split", {"num_agents": 8}, 3),
        ("Flanking-Encirclement", "flanking", {"num_agents": 6}, 3),
        ("MultiHop-AntiCollision", "multihop", {"num_agents": 12}, 3),
    ]
    b4["tasks"] = [t[0] for t in tasks]
    for t_label, _, _, _ in tasks:
        if t_label not in b4["results"]:
            b4["results"][t_label] = {}

    ordered_variants = [
        "Oracle-Signed",
        "SGL-MARL",
        "GAT+PairCritic",
        "SGL-Unsigned",
        "SGL-FixedNeg",
        "SGL-ShuffledSign",
        "SGL-NoDistill",
        "SGL-NoRMSNorm",
        "SGL-NoEgoDecouple",
        "SGL-NoTieBreak",
        "SGL-InvertedSign",
    ]
    b4["variants"] = ordered_variants

    for t_label, env_name, kw, K in tasks:
        for v in ordered_variants:
            if v in b4["results"][t_label]:
                continue
            runs = [
                train_marl(v, env_name, kw, seed=s, num_updates=90, num_layers=K, device="cuda")[2]
                for s in [0, 1, 2, 3, 4]
            ]
            summ = summarize_seeds(runs)
            b4["results"][t_label][v] = summ
            print(
                f"[B4-Matched {t_label:22s}] {v:18s}: ret={summ['return_mean']:7.3f}±{summ['return_std']:5.3f} "
                f"| succ={summ['success_mean']*100:5.1f}%",
                flush=True,
            )

    with open(p, "w", encoding="utf-8") as f:
        json.dump(b4, f, indent=2)
    print("Saved architecture-matched controls ->", p, flush=True)


if __name__ == "__main__":
    main()
