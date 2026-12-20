# 5-Seed Experimental Summary (Blocks B1–B4)

All experiments run across 5 paired seeds (`{0, 1, 2, 3, 4}`) on NVIDIA GeForce RTX 5060 Ti (`torch 2.9.0+cu130`) with randomized per-episode slot permutations and matched zero-mean tie-breaking inputs $\xi_{i,t} \sim \mathcal{N}(0, I_4)$.

1. **Block 1 (`results/block1_phase_sweep.json`)**:
   - $5 \times 5$ $(\rho, K)$ phase grid ($\rho \in \{-1.0, -0.5, 0.0, +0.5, +1.0\}, K \in \{1, 2, 4, 6, 8\}$) on frustrated chordal rings.
   - `GAT-MAPPO` reaches `100.0%` for $\rho > 0$, collapses from `91.2%` ($K=4$) to `33.4%` ($K=8$, $\widetilde{\mathcal{E}}_{\mathrm{Dir}} = 0.000$) at $\rho = 0$, and stalls at `66.5%–66.7%` (`0.75 ± 0.05`) for $\rho < 0$.
   - `SGL-MARL` sustains `100.0%` for $\rho > 0$ and rises monotonically with depth under frustrated heterophily (`79.2% -> 87.0%`, return `6.99 ± 0.03` at $K=8$, vs. `4.85 ± 0.07` without per-node RMSNorm).
   - Unary-Dominated Submodular Control: `SGL-MARL` selects optimal dominant action `100.0%` (`25.94 ± 0.12`) vs. `EgoMinusNbr` `83.9%` (`23.39 ± 0.61`).

2. **Block 2 (`results/block2_main_benchmarks.json`)**:
   - 10 methods × 4 tasks × 5 seeds (`RegimeHet-Frust`, `DynamicSplit-Nav`, `Flanking-Encirclement`, `MultiHop-AntiCollision`).
   - `SGL-MARL` leads `RegimeHet-Frust` (`6.50 ± 0.25`, `85.0%`), leads equivariant policies on `DynamicSplit-Nav` (`22.30 ± 0.41`, `77.6%`, `97.7%` intra-episode polarity reversal agreement), matches specialized negative-only subtraction on repulsive `Flanking-Encirclement` (`25.04 ± 1.02`, $+74\%$ over `GAT-MAPPO` `14.37 ± 0.42`), and outperforms all 9 baselines on `MultiHop-Alloc` (`31.82 ± 0.62`, `65.6% ± 0.8%`, $p \le 0.0004$).

3. **Block 3 (`results/block3_scale_transfer.json`)**:
   - Trained strictly at $N_{\mathrm{train}} = 8$, evaluated zero-shot at $N \in \{4, 8, 16, 32, 64\}$.
   - `MultiHop-Alloc`: `SGL-MARL` maintains `67.7% -> 64.6%` vs. `56.9%–58.6%` for all baselines (`+6.7` to `+10.8` pp).
   - `DynamicSplit-Nav` ($N=64$): `MAPPO-ID` collapses to `-257.1 ± 24.3` vs. `SGL-MARL` `-127.6 ± 8.6`.

4. **Block 4 (`results/block4_ablations.json`)**:
   - 11 variants × 5 tasks (`Hom+1`, `Het-K6`, `DynSplit`, `Flanking`, `MultiHop`) × 5 seeds, isolating architecture-matched 48/24 dual-stream controls (`Matched Dual Unsigned (+A)`, `Matched Dual FixedNeg (-A)`, `Matched Dual ShuffledSign`), polarity distillation, per-node RMSNorm, ego-unary decoupling, tie-breaking randomness, and inverted signs.
