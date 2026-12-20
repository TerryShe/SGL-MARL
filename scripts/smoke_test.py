"""Quick 30-second GPU smoke verification for SGL-MARL and baselines."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.algos import train_marl


def main():
    for env_name, kw in [
        ("regime_sweep", {"rho": -1.0, "topology": "frustrated"}),
        ("dynamic_split", {}),
        ("flanking", {}),
        ("multihop", {}),
    ]:
        print(f"=== Sanity Check on {env_name} {kw} ===", flush=True)
        for m in ["GAT-MAPPO", "Res-GAT-MAPPO", "FAGCN-MAPPO", "QMIX", "SGL-MARL"]:
            _, _, res = train_marl(m, env_name, kw, seed=0, num_updates=65, num_layers=3, device="cuda")
            c_pol = f"{res['critic_pol_acc']*100:5.1f}%" if res["critic_pol_acc"] is not None else "  -  "
            a_pol = f"{res['actor_pol_acc']*100:5.1f}%" if res["actor_pol_acc"] is not None else "  -  "
            print(
                f"  {m:16s}: ret={res['return_mean']:7.3f} | succ={res['final_success']*100:5.1f}% "
                f"| dirE={res['dirichlet_ratio']:.3f} | cPol={c_pol} | aPol={a_pol} "
                f"| t={res['wall_time_sec']:4.1f}s | params={res['num_params']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
