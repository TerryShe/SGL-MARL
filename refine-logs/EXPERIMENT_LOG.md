# Experiment Log: SGL-MARL Full 5-Seed GPU Campaign

> Permanent ARIS Stage W1.5 record of all executed experiments, hardware configurations, verified summary metrics, and exact reproduction commands. Full per-seed numbers and learning curves reside in `results/*.json` and `refine-logs/EXPERIMENT_RESULTS.md`.

## Hardware & Software Environment
- **GPU**: Single NVIDIA GeForce RTX 5060 Ti (16,311 MiB VRAM)
- **Framework**: Python 3.12 / PyTorch `2.9.0+cu130` (`D:\anaconda3\envs\torch_env\python.exe`)
- **Seeds**: `5` fixed paired seeds (`0, 1, 2, 3, 4`) across every condition (`num_seeds == 5` verified programmatically by `scripts/audit_claims.py`)

---

## Experiment 1 (`EXP-B1`): $(\rho, K)$ Phase Diagram, Frustrated Depth Scaling & Unary Control
- **Date**: 2026-12-19 | **Claims Tested**: C1, C2, C3
- **Key Results**:
  - `GAT-MAPPO` collapses at $\rho=0$ from `91.2%` ($K=4$) to `33.4%` ($K=8$, $\widetilde{\mathcal{E}}_{\mathrm{Dir}} = 0.000$) and stalls at `66.5%–66.7%` across all $K$ for $\rho \in \{-0.5, -1.0\}$.
  - `SGL-MARL` achieves `100.0%` for $\rho \in \{+0.5, +1.0\}$ across $K \in \{1..8\}$, avoids collapse at $\rho=0$ (`ret = 2.25 ± 0.01` at $K=8$), and improves monotonically with depth on frustrated triangles (`79.2% -> 83.1% -> 85.0% -> 86.3% -> 87.0%` at $\rho=-1.0$, `ret = 6.99 ± 0.03`, $\widetilde{\mathcal{E}}_{\mathrm{Dir}} = 1.430$), whereas `SGL-NoRMSNorm` plateaus at `ret = 4.85 ± 0.07`.
  - Unary-Dominated Submodular Control: `SGL-MARL` selects optimal dominant action `100.0% ± 0.0%` (`ret = 25.94 ± 0.12`) vs. `EgoMinusNbr-MAPPO` `83.9% ± 3.4%` (`23.39 ± 0.61`).
- **Reproduction**:
  ```bash
  python scripts/run_experiments.py --block b1 --seeds 0 1 2 3 4
  ```

---

## Experiment 2 (`EXP-B2`): Main 10-Method Cooperative MARL Benchmark Suite
- **Date**: 2026-12-19 | **Claims Tested**: C1, C3, C4
- **Key Results (5-seed Mean ± Std)**:
  - `RegimeHeterophily-Frust` ($N=12$): `SGL-MARL` **6.505 ± 0.253 (85.0%)** (`aPol = 100.0%`) vs. `GAT-MAPPO` `0.744 ± 0.039 (66.1%, p < 0.0001)`, `FAGCN-MAPPO` `5.144 ± 0.983 (p = 0.0174)`, `Res-GAT-MAPPO` `5.089 ± 1.103`.
  - `DynamicSplit-Nav` ($N=8$): `SGL-MARL` **22.304 ± 0.405 (77.6%)** (`aPol = 97.7%`, tracking $+0.99 \to -0.96$ intra-episode sign flip across $r_{\mathrm{split}}$) vs. `Res-GAT-MAPPO` `21.561 ± 0.155 (p = 0.0111)`, `EgoMinusNbr-MAPPO` `21.234 ± 0.413 (p = 0.0271)`, `FAGCN-MAPPO` `19.708 ± 0.644 (p = 0.0023)`, `GAT-MAPPO` `19.655 ± 0.259 (p = 0.0003)`, `QMIX` `-44.746 ± 20.039`.
  - `Flanking-Encirclement` ($N=6$): `SGL-MARL` **25.039 ± 1.018 (64.9%)** (`aPol = 92.3%`) vs. `GAT-MAPPO` `14.373 ± 0.419 (p < 0.0001)`, `FAGCN-MAPPO` `14.589 ± 0.567 (p < 0.0001)`, matching purely repulsive `EgoMinusNbr-MAPPO` (`25.585 ± 1.120`, `p = 0.464`).
  - `MultiHop-AntiCollision` ($N=12$): `SGL-MARL` **31.816 ± 0.620 (65.6% ± 0.8%)** (`aPol = 100.0%`) vs. `EgoMinusNbr-MAPPO` `27.897 ± 0.130 (57.5%, p = 0.0003)`, `FAGCN-MAPPO` `27.748 ± 0.342 (57.7%, p = 0.0002)`, `Res-GAT-MAPPO` `27.717 ± 0.342 (58.0%, p = 0.0001)`, `GAT-MAPPO` `27.424 ± 0.298 (56.8%, p = 0.0002)`.
- **Reproduction**:
  ```bash
  python scripts/run_experiments.py --block b2 --seeds 0 1 2 3 4
  ```

---

## Experiment 3 (`EXP-B3`): Zero-Shot Population Scale Generalization ($N_{\mathrm{train}}=8 \to N \in \{4..64\}$)
- **Date**: 2026-12-19 | **Claim Tested**: C4
- **Key Results**:
  - `MultiHop-AntiCollision` Zero-Shot Score (%): `SGL-MARL` sustains **67.7% ($N=4$), 66.9% ($N=8$), 65.6% ($N=16$), 65.1% ($N=32$), 64.6% ($N=64$)**, beating all baselines (`56.9%–58.6%`) at every scale.
  - `DynamicSplit-Nav` Zero-Shot Return at $N=64$: `MAPPO-ID` collapses to **`-257.12 ± 24.30`** due to zero-padded slot IDs beyond agent 8, vs. `SGL-MARL` **`-127.61 ± 8.60`** (best among all methods).
- **Reproduction**:
  ```bash
  python scripts/run_experiments.py --block b3 --seeds 0 1 2 3 4
  ```

---

## Experiment 4 (`EXP-B4`): Causal Polarity & Architectural Ablations
- **Date**: 2026-12-19 | **Claims Tested**: C1, C2, C3
- **Key Results**:
  - `GAT+PairCritic` (identical pairwise critic, unsigned GAT actor): collapses from `7.12 -> 0.76` (`Het-K6`), `21.74 -> 19.12` (`DynSplit`), `24.48 -> 13.05` (`Flanking`).
  - `SGL-InvertedSign` ($-\hat{p}_{ij}$): collapses to `0.86` (`Het-K6`) and `14.64` (`Flanking`).
  - `SGL-NoRMSNorm`: drops `Het-K6` from `7.12 -> 4.65` and `DynSplit` from `21.74 -> 20.07`.
  - `SGL-NoDistill`: drops `Flanking` from `24.48 ± 1.29 -> 20.26 ± 4.45` and raises `DynSplit` std $9\times$ (`±0.25 -> ±2.29`).
- **Reproduction**:
  ```bash
  python scripts/run_experiments.py --block b4 --seeds 0 1 2 3 4
  ```


---

## Experiment 5 (`EXP-B5`): Zero-Leakage `SignedCoalition-MG`, `FixedNeg` Scale Transfer & Frozen-Policy Interventions
- **Date**: 2026-12-19 | **Claims Tested**: C1, C2, C3, C4 (Round-3 Adversarial Causal Falsification)
- **Key Results (5 Paired Seeds `{0, 1, 2, 3, 4}`)**:
  - `SignedCoalition-MG` ($N=12, |A|=2$, zero regime scalar, $O(2)$-rotated local phases, exact $62.5\%$ fixed-sign ceiling): `SGL-MARL` **`88.1% ± 12.2%`** (`ret = 52.27 ± 3.02`, `Oracle-Signed` `96.8% ± 1.2%`) vs. `SGL-FixedNeg` `62.0% ± 3.6%`, `SGL-Unsigned` `61.3% ± 3.2%`, exact-multiset `SGL-ShuffledSign` `62.2% ± 2.8%`, `GAT+PairCritic` `50.0% ± 0.0%`.
  - Zero-Shot Scale Transfer ($N_{\mathrm{train}}=8 \to N=64$): `SGL-MARL` leads `SGL-FixedNeg` across all three $N=64$ tests (`SignedCoalition` **`83.4% ± 13.6%`** vs. `60.8% ± 4.0%`; `DynamicSplit` **`-127.6 ± 8.6`** vs. `-141.5 ± 21.9`; `MultiHop` **`64.6% ± 1.0%`** vs. `63.7% ± 1.0%`).
  - `RegimeHet-Blind` (`obs[..., 7] == 0.0`, zero regime channel): `SGL-MARL` **`6.410 ± 0.487 (84.9%)`** vs. `SGL-FixedNeg` `6.323 ± 0.355 (84.7%)` and `GAT-MAPPO` `0.786 ± 0.043 (66.6%)`.
  - Frozen-Policy Interventions (`results/checkpoints/*.pt`, identical rollout seeds, unshaped task metrics): overriding signs with `+A` collapses all 5 tasks (`88.7% -> 54.2%`, `84.5% -> 11.5%`, `77.4% -> 29.9%`, `64.2% -> 11.7%`, `65.5% -> 26.4%`), while exact-multiset edge permutation selectively collapses mixed-polarity `SignedCoalition` (**`88.7% -> 60.9%`**) while leaving uniform-sign tasks invariant.
- **Reproduction**:
  ```bash
  python scripts/run_matched_controls.py
  python scripts/run_round3_falsification.py
  ```
