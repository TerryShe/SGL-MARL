# Paper Plan: SGL-MARL

> ARIS Workflow 3 (`/paper-plan`). Target format: **CVPR 2026** (double-column, 8 pages main text + references + supplementary mathematical proofs).

## Metadata
- **Title**: *Strategic Heterophily in Graph Multi-Agent Reinforcement Learning: Frustration-Aware Signed Laplacians and Game-Coupled Polarity Distillation*
- **Venue**: CVPR 2026 (Official `cvpr.sty` LaTeX Template)
- **One-sentence contribution**: We formalize state-dependent *strategic heterophily* in multi-agent reinforcement learning via pairwise payoff curvature and propose **SGL-MARL**, coupling a sign-identifiable centered-simplex pairwise critic with an ego-decoupled, per-node RMS-normalized Signed-Laplacian actor that provably preserves both bipartite and frustrated $k$-way anti-coordination modes across deep $K$-hop communication and zero-shot population scaling.

## Claims-Evidence Matrix
| # | Claim | Evidence | Section |
|---|-------|----------|---------|
| **C1** | Under exact state automorphisms no deterministic equivariant policy breaks symmetry, while under matched zero-mean tie-breaking randomness $\xi_i$, non-negative row-stochastic MPNNs exponentially contract strategic anti-symmetric modes toward consensus $\text{span}(\mathbf{1})$ | Theorem 1 + Analytical MVP + Table 3 (`w/o TieBreak` & `GAT+PairCritic`) + Fig. 2(a,b) | §3.2, §5.2, §5.5 |
| **C2** | Naive unnormalized signed propagation $(I - \alpha \bar{L}_s)^K$ decays to zero on frustrated odd-cycle graphs ($\lambda_{\min}(\bar{L}_s) > 0$, e.g., $K_3^-$), whereas strictly 0-hop per-node RMS-normalized signed propagation preserves $\text{spec}(\bar{L}_s) \subseteq [0, 2]$ and positive unsigned Dirichlet energy across deep layers $K \in [1, 8]$ | Theorem 2 + `test_integrity.py` + Fig. 2(c) + Table 3 (`w/o RMSNorm`) | §3.3, §4.2, §5.2 |
| **C3** | Parameterizing pairwise critic interactions in the centered simplex basis $\tilde{\phi}(a) = e_a - \frac{1}{|\mathcal{A}|}\mathbf{1}$ yields closed-form co-advantage curvature $\mathcal{C}_{ij} = \frac{2}{|\mathcal{E}|}w_{ij}$ and exact $O(|\mathcal{A}|)$ unbiased COMA counterfactual baselines without numerical Hessians, while ego-unary decoupling handles unary-dominated submodular payoffs | Proposition 3 + Fig. 4 (intra-episode $+ \to -$ polarity reversal) + Unary-Dominated Control + Table 3 (`w/o EgoDecouple`, `w/o Distill`, `InvertedSign`) | §4.1, §4.3, §5.3, §5.5 |
| **C4** | Under matched randomness, matched parameter budgets, and 5 paired seeds, `SGL-MARL` outperforms 9 baselines across 4 benchmarks and transfers zero-shot from $N=8$ to $N \in \{4, 8, 16, 32, 64\}$ | Table 1, Fig. 3 (5-seed learning curves), Fig. 5 & Table 2 (zero-shot scale transfer) | §5.3, §5.4 |

## Section Plan (CVPR 2026 8-Page Budget)
1. **Introduction (~1.3 pages)**: Strategic homophily bias of existing GNN-MARL -> dynamic approach-to-split & frustrated triangle $K_3^-$ paradox -> Fig. 1 schematic -> 4 crisp contributions.
2. **Related Work (~0.9 pages)**: Equivariant GNN-MARL & symmetry breaking; Value factorization & coordination graphs (contrasting single-pass decentralized execution vs. iterative max-plus DCG/CASEC); Heterophily, signed Laplacians, and oversmoothing.
3. **Theoretical Analysis of Strategic Heterophily (~1.6 pages)**: Graph Markov Game setup & pairwise co-advantage curvature $\mathcal{C}_{ij}(s)$; Theorem 1 (Automorphism Limit & Conditional Mode-Filtering Separation); Theorem 2 (Frustrated Odd-Cycle Decay & Per-Node RMS-Signed Non-Collapse).
4. **Method: SGL-MARL (~1.4 pages)**: Centered-Simplex Pairwise Coordination Critic & Proposition 3 (exact curvature identifiability + $O(|\mathcal{A}|)$ unbiased COMA advantage); Symmetric Local Polarity Distillation; Ego-Decoupled Per-Node RMS-Normalized Signed-Laplacian Actor.
5. **Experiments (~2.4 pages)**: Setup & strict fairness/anti-leakage controls; B1 $(\rho, K)$ Phase Diagram & Frustrated Depth Analysis (Fig. 2 + Unary control); B2 Main 10-Method Comparison & Dynamic Polarity Reversal (Table 1, Fig. 3, Fig. 4); B3 Zero-Shot Population Scale Generalization $N=8 \to 64$ (Fig. 5, Table 2); B4 Causal Polarity & Component Ablations (Table 3).
6. **Conclusion (~0.4 pages)**: Concise takeaway reinforcing theoretical & empirical findings + local polarity observability scope boundary.
7. **Appendix / Supplementary Proofs**: Complete line-by-line proofs of Theorem 1, Theorem 2 & Remark 1 (row-wise $\mathrm{RMS}_i$ fixed point $(1,1,-1)^\top$ with $\widetilde{\mathcal{E}}_{\mathrm{Dir}}=4/3>0$), and Proposition 1 (rank-1 closed-form curvature sign + $O(A)$ zero-mean marginal credit) + hyperparameter & reproducibility manifest.
