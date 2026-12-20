# Research Contract: Strategic Heterophily & Frustration-Aware Signed-Laplacian MARL (`SGL-MARL`)

> Focused working document for the active ARIS idea, refined after Round-1 Cross-Model Adversarial Review (`codex/gpt-6.3-astra` `reviewer2` + `theory_critic`) and analytical MVP verification.

## Selected Idea

- **Description**: Standard permutation-equivariant GNN-MARL policies aggregate messages via non-negative row-stochastic operators, implicitly assuming *strategic homophily* (supermodular payoff alignment across neighbors). We formalize **state-dependent strategic heterophily** via pairwise game co-advantage curvature, prove a conditional mode-filtering separation theorem under matched zero-mean tie-breaking inputs, resolve representation decay on *frustrated* odd-cycle signed graphs via **RMS-Normalized Signed-Laplacian Propagation**, and couple an **Identifiable Centered-Simplex Pairwise Critic** with an **Ego-Decoupled Signed-MPNN Actor** via CTDE polarity distillation.
- **Source**: `IDEA_REPORT.md`, Idea #1 (refined via `refine-logs/round_1_council_review.md`).
- **Selection rationale**: Passed cross-model adversarial stress-testing and exact analytical falsification MVP (`96.9%` coalition accuracy vs. `52.7%` unsigned, `64.9%` residual, and `64.9%` fixed high-pass; exact `1.500` normalized Dirichlet energy preservation on frustrated triangle $K_3^-$).

## Core Claims

1. **C1 (Automorphism Limit & Conditional Mode-Filtering Separation — Theorem 1)**: While exact state/graph automorphisms prevent *any* deterministic equivariant operator from breaking symmetry (requiring ephemeral i.i.d. zero-mean tie-breaking $\xi_i \sim \mathcal{N}(0, I_r)$), under **identical** tie-breaking channels, non-negative row-stochastic MPNNs exponentially contract strategic difference modes toward $\text{span}(\mathbf{1})$ at rate $(1 - \lambda_2(\bar{L}_u))^K$, whereas signed propagation selectively retains minimum-frustration polarized modes.
2. **C2 (Frustration-Aware Non-Collapse Across Deep $K$-Hop Layers — Theorem 2)**: Unlike naive $(I - \alpha \bar{L}_s)^K$ which decays to $\mathbf{0}$ on structurally unbalanced/frustrated odd cycles (e.g., all-negative triangle $K_3^-$ with $\text{spec}(\bar{L}_s) = \{\frac{1}{2}, \frac{1}{2}, 2\}$), **RMS-Normalized Signed Propagation** $H^{(k+1)} = \text{RMSNorm}((I - \alpha \bar{L}_s) H^{(k)})$ ($\alpha \in (0, \frac{1}{2}]$) converges via power iteration onto the minimum-frustration eigenspace $E_{\lambda_{\min}}(\bar{L}_s)$ on **both balanced and frustrated graphs**, maintaining $\text{spec}(\bar{L}_s) \subseteq [0, 2]$ and strictly positive unsigned normalized Dirichlet energy $\widetilde{\mathcal{E}}_{\text{Dir}}(H^{(K)}) \ge \lambda_2(\bar{L}_u) > 0$ whenever $E_{\lambda_{\min}}(\bar{L}_s) \perp \mathbf{1}$.
3. **C3 (Exact Sign-Identifiable Centered-Simplex Critic & Ego-Unary Decoupling — Proposition 3)**: Parameterizing pairwise critic interactions in the centered simplex basis $\tilde{\phi}(a) = e_a - \frac{1}{|\mathcal{A}|}\mathbf{1}$ (or zero-mean unit-anchored continuous action basis) yields exact closed-form co-advantage curvature $\mathcal{C}_{ij}(s; a, b) = \frac{2}{|\mathcal{E}|} w_{ij}(s)$ without numerical Hessians, while decoupling the 0-hop ego-unary stream $u_\theta(o_i)$ from the $K$-hop signed relational stream prevents negative curvature from overriding dominant unary payoffs (e.g., $Q = \begin{pmatrix}3&2\\2&0\end{pmatrix}$).
4. **C4 (Empirical & Zero-Shot Scale Superiority under Matched Fairness Controls)**: Under matched random tie-breaking channels, matched parameter budgets, randomized agent/target indices, and 5 paired random seeds, `SGL-MARL` significantly outperforms `IPPO`, `MAPPO`, `QMIX`, `GCN-MAPPO`, `GAT-MAPPO (InforMARL/DGN)`, `Res-GAT-MAPPO`, `EgoMinusNbr-MAPPO`, and unsupervised `FAGCN-MAPPO` across strategic heterophily, dynamic approach-then-split physics, frustrated multi-hop coordination, and $N = 8 \to 64$ zero-shot scale transfer.

## Method Summary

`SGL-MARL` operates strictly within Centralized Training with Decentralized Execution (CTDE) without one-hot agent IDs:
1. **Identifiable Centered-Simplex Pairwise Critic**: Decomposes joint action-value (or advantage) into state baseline $V_0(s)$, scale-normalized unary utility $\frac{1}{N}\sum_i u_\phi(h_i, a_i)$, and pairwise bilinear coupling $\frac{1}{|\mathcal{E}_t|}\sum_{(i,j)\in\mathcal{E}_t} w^{\text{critic}}_{ij}(s) \langle \tilde{\phi}(a_i), \tilde{\phi}(a_j) \rangle$ with $w^{\text{critic}}_{ij}(s) \in [-1, 1]$.
2. **Local Polarity Distillation**: A permutation-invariant pairwise actor gate $\hat{w}_{ij}(o_i, o_j) = \tanh(g_\theta(o_i, o_j) + g_\theta(o_j, o_i))$ predicts edge polarity solely from local observations $(o_i, o_j)$ and is supervised during training by $\mathcal{L}_{\text{pol}} = \mathbb{E}_{(i,j)\in\mathcal{E}_t}[(\hat{w}_{ij} - \text{sg}(w^{\text{critic}}_{ij}))^2]$ under observable local margin conditions.
3. **Ego-Decoupled RMS-Normalized Signed Propagation**: Each agent receives `[o_i || xi_i]` where $\xi_i \sim \mathcal{N}(0, I_r)$ is an ephemeral tie-breaking vector (provided identically to all GNN baselines). The actor propagates relational embeddings through $K$ layers of $H^{(k+1)} = \sigma(\text{RMSNorm}((I - \alpha \bar{L}_s(\hat{W})) H^{(k)}) \Theta^{(k)})$ ($\alpha = 0.5$, degree-guarded $\bar{L}_{ii} = \mathbb{I}[\bar{d}_i > 0]$) and combines the final relational stream with an untouched 0-hop ego-unary MLP $u_\theta(o_i)$ to output $\pi_\theta(a_i | o_i, \mathcal{N}_K(i))$.

## Experiment Design

- **Environments (Pure MARL + GNN Benchmark Suite, Vectorized PyTorch CUDA)**:
  1. `RegimeSweep-MG`: Parameterized $\rho$-Coupled Multi-Hop Graph Markov Game ($\rho \in [-1, +1]$, depths $K \in \{1, 2, 4, 6, 8\}$, on Balanced $C_8$/SBM and Frustrated $K_3$/Random-Regular-Triangle graphs, plus unary-dominated distraction regime).
  2. `DynamicSplit-Nav` (Continuous/Discrete 2D Physics): $N$ homogeneous ID-free agents approach a shared cluster from afar ($\mathcal{C}_{ij} > 0$, cohesive formation bonus) and must split anti-coordinatively across $N$ distinct targets upon arrival ($\mathcal{C}_{ij} < 0$, crowding penalty) under local communication radius $r_{\text{comm}}$.
  3. `Flanking-Encirclement` (Cooperative Pursuit Physics): $N$ homogeneous pursuers coordinate over a dynamic proximity graph to encircle an evasive prey across uniformly spaced angular sectors (frustrated multi-way angular repulsion + multi-hop speed sync).
  4. `MultiHop-AntiCollision` (Frustrated Graph Resource Allocation): $N$ agents on frustrated chordal/geometric graphs allocate $C$ discrete channels under 1-hop collision penalties and 3-hop relay alignment bonuses, with zero-shot scale transfer $N = 8 \to \{4, 8, 16, 32, 64\}$.
- **Baselines (All Equivariant GNNs Receive Matched $\xi_i$ & Same Bilinear/CTDE Critic Budget)**:
  `IPPO`, `MAPPO`, `MAPPO-ID` (non-equivariant diagnostic; fails $N \neq N_{\text{train}}$), `QMIX`, `GCN-MAPPO`, `GAT-MAPPO` (InforMARL/DGN style), `Res-GAT-MAPPO` (residual skip connections), `EgoMinusNbr-MAPPO` (fixed high-pass), `FAGCN-MAPPO` (unsupervised $\tanh$ signed gates without $\mathcal{L}_{\text{pol}}$ or RMS-Signed-Laplacian).
- **Causal & Component Ablations**:
  `Oracle-Signed`, `SGL-MARL (Learned)`, `w/o Polarity Distillation`, `w/o RMS Normalization` (collapses on frustrated graphs!), `w/o Ego-Unary Decoupling` (fails unary-dominated payoff!), `Shuffled-Sign`, `Inverted-Sign (-w)`.
- **Seeds & Rigor**: `5` fixed paired seeds (`0, 1, 2, 3, 4`), randomized node/target permutation per episode, mean ± std and IQM/paired significance.

## Status

- [x] Idea selected & adversarial council vetted (`PIVOT` resolved via analytical MVP)
- [x] Environments & baseline suite implemented (`src/envs.py`, `src/models.py`, `src/algos.py`, 5 unit tests in `scripts/test_integrity.py`)
- [x] Representative & full 5-seed GPU experiments complete (`results/block1..block5.json` + 30 `.pt` checkpoints)
- [x] Causal ablations, frozen-policy exact-multiset interventions & zero-shot $N=8 \to 64$ scale transfer complete
- [x] ARIS Stage W2/W3 multi-round cross-model auto-review loop (`codex/gpt-6.3-astra`) complete
- [x] CVPR 2026 LaTeX manuscript & compiled PDFs (`paper/main.pdf` & `paper/SGL_MARL_camera_ready.pdf`) complete
