# Narrative Report: Strategic Heterophily in Graph Multi-Agent Reinforcement Learning

> ARIS Workflow 3 Bridge Document (`/paper-writing`). Synthesizes verified 5-seed experimental logs (`results/*.json`), 30 saved seed checkpoints (`results/checkpoints/*.pt`), mathematical proofs, and visual assets after 3 cross-model adversarial review rounds (`codex/gpt-6.3-astra`).

## Proposed Title
**Strategic Heterophily in Graph Multi-Agent Reinforcement Learning: Frustration-Aware Signed Laplacians and Game-Coupled Polarity Distillation**

## Target Venue
**CVPR 2026** (Official `cvpr.sty` Double-Column Format — Anonymous Review Edition `paper/main.pdf` & Camera-Ready Edition `paper/SGL_MARL_camera_ready.pdf`)

## Core Story
Graph Neural Networks (GNNs) enable permutation-equivariant decentralized policies in Multi-Agent Reinforcement Learning (MARL), yet existing architectures (DGN, DICG, MAGIC, InforMARL) rely on non-negative row-stochastic message passing that implicitly assumes *strategic homophily*. In cooperative tasks requiring spatial dispersion, congestion avoidance, flanking encirclement, channel anti-collision, or mixed-coalition coordination, agents encounter state-dependent *strategic heterophily*—submodular pairwise payoff curvature ($\mathcal{C}_{ij}^{\pi}(s_t) < 0$) rewarding divergent neighbor actions.

We establish two theoretical bottlenecks and resolve both within CTDE without agent IDs:
1. Even under matched zero-mean tie-breaking randomness $\xi_i \sim \mathcal{N}(0, I_r)$ on $d$-regular connected graphs ($s_\Theta \mu_u < 1$), non-negative operators exponentially contract anti-symmetric modes toward consensus $\operatorname{span}(\mathbf{1})$ across depth $K$, whereas balanced signed propagation preserves polarized modes (Theorem 1).
2. Naive signed propagation decays to zero on *structurally frustrated odd cycles* such as all-negative triangles $K_3^-$ where $\lambda_{\min}(\bar{L}_s) = 0.5 > 0$, whereas Frobenius-RMS normalized signed power propagation on connected graphs preserves strictly positive Dirichlet energy $\ge \lambda_2(\bar{L}_u) > 0$ whenever $E_{\lambda_1}(\bar{L}_s) \perp \operatorname{span}(\bar{D}^{1/2}\mathbf{1})$ (Theorem 2), and 0-hop row-wise $\mathrm{RMS}_i$ stabilizes non-collapsing fixed points (e.g., $(1,1,-1)^\top$ with $\widetilde{\mathcal{E}}_{\mathrm{Dir}} = 4/3 > 0$ on $K_3^-$, Remark 1).

Our method, **SGL-MARL**, couples a rank-1 Centered-Simplex Pairwise Critic (Proposition 1: closed-form curvature sign + $O(A)$ zero-mean marginal counterfactual credit without numerical Hessians) with a $(K+1)$-hop decentralized (1 scalar signed-degree handshake + $K$ dual-stream signed/envelope rounds), ego-decoupled, per-node RMS-normalized Signed-Laplacian actor via edge-pooled CTDE polarity distillation.

## Claims & Verified Evidence (5 Paired Seeds `{0, 1, 2, 3, 4}`)
1. **Theorem 1, Theorem 2 & Frustrated Depth Stability**: Verified across a $5 \times 5$ $(\rho, K)$ grid (`Fig. 2a,b`) and `RegimeHet-Blind` zero-sensor control (`6.41 ± 0.49` [`84.9%`] vs. `GAT` `0.79 ± 0.04` [`66.6%`]); at $\rho=-1, K=8$, `SGL-MARL` climbs monotonically to `6.99 ± 0.03` (`87.0%`, $\widetilde{\mathcal{E}}_{\mathrm{Dir}} = 1.43$) whereas removing per-node RMSNorm stalls at `4.85 ± 0.07` (`Fig. 2c`).
2. **Proposition 1, Ego-Unary Decoupling & Dynamic Polarity Reversal**: `SGL-MARL` selects the optimal dominant action at `100.0%` (`25.94 ± 0.12`) on the unary-dominated submodular control vs. `EgoMinusNbr`'s `83.9%`, and smoothly tracks $+0.99 \to -0.96$ intra-episode polarity reversal on `DynamicSplit-Nav` (`Fig. 4`, `97.7%` proxy agreement).
3. **Disentangling Dual-Stream Decoupling vs. Learned Per-Edge Polarity**:
   - Under spatially uniform 1-hop repulsion (`Het-K6`, `DynSplit` $N=8$, `Flanking`, `MultiHop`), architecture-matched `Dual FixedNeg (-A)` and exact-multiset `Dual ShuffledSign` (repaired with exact PPO ratio `1.0`) match or slightly exceed `SGL-MARL` while strongly outperforming `Dual Unsigned (+A)` and single-stream `EgoMinusNbr` (`27.90` -> `31.70` on `MultiHop`), isolating the contribution of dual-stream `(-A, |A|)` decoupling without hardwiring negative signs.
   - Under zero-leakage mixed-polarity coordination (`SignedCoalition-MG`, $+1$ and $-1$ edges at every node, $O(2)$-rotated local phases, exact $62.5\%$ fixed-sign ceiling), `Dual FixedNeg` (`62.0%`), `Dual Unsigned` (`61.3%`), and exact-multiset `Dual ShuffledSign` (`62.2%`) all stall at the `62.5%` ceiling, whereas `SGL-MARL` reaches **`88.1% ± 12.2%`** (`Table 3`), and frozen-policy exact-multiset sign permutation collapses unshaped accuracy from **`88.7% -> 60.9%`**.
4. **$8\times$ Zero-Shot Population Scale Transfer ($N_{\mathrm{train}}=8 \to N=64$)**: `SGL-MARL` leads all baselines (including `Dual FixedNeg`) across all three $N=64$ benchmarks: `MultiHop` (`64.6% ± 1.0%` vs. `63.7%` `FixedNeg` and `57–58%` unsigned baselines), `DynamicSplit` (`-127.6 ± 8.6` vs. `-141.5` `FixedNeg` and `-257.1` `MAPPO-ID`), and `SignedCoalition` (**`83.4% ± 13.6%`** vs. **`60.8% ± 4.0%`** `FixedNeg`, `Table 2`, `Fig. 5`).

## Known Scope Boundaries
- Decentralized 1-hop polarity distillation requires local observation pairs $(o_i, o_j)$ to carry non-aliased margin information about strategic coupling (Assumption 1; verified near `50%` on synthetic aliased two-coalition controls); and the centered-simplex critic is a rank-1 scalar-polarity projection across action pairs (exact for $A=2$, net dominant polarity for $A \ge 3$).
