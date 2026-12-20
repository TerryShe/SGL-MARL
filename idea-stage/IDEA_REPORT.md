# Idea Discovery Report: Pure MARL + GNN Theoretical Research

> Generated via ARIS Stage W1 (`/idea-creator` + `/novelty-check`). Domain constraint: **Pure AI/ML theoretical & algorithmic MARL + GNN** (excluding domain-specific UAV/wireless wrappers).

## 1. Literature Gap Synthesis

Graph Neural Networks (GNNs) provide permutation-equivariant relational inductive biases for Multi-Agent Reinforcement Learning (MARL), underpinning communication architectures (**DGN**, Jiang et al., ICLR 2020; **MAGIC**, Niu et al., NeurIPS 2021), CTDE actor-critic aggregation (**InforMARL**, Nayak et al., ICML 2023; **HetGPPO**, Bettini et al., AAMAS 2023), and coordination graphs (**DCG**, Boehmer et al., ICML 2020; **CASEC**, Wang et al., ICLR 2022). However, existing GNN-MARL message-passing operators overwhelmingly inherit two structural assumptions from early homophilous GNNs:
1. **Non-negative row-stochastic aggregation** ($\alpha_{ij} \ge 0, \sum_j \alpha_{ij} = 1$, e.g., GCN, Softmax-GAT), which acts as a low-pass Laplacian smoother contracting neighbor representations toward consensus $\ker(L) = \text{span}(\mathbf{1})$.
2. **Static coupling polarity**, ignoring that multi-agent payoff interactions switch between supermodular coordination and submodular anti-coordination across state trajectories.

---

## 2. Raw Brainstorm Pool (8 Ideas Evaluated)

### Idea #1: Strategic Heterophily & Game-Coupled Signed-Laplacian MARL (`SELECTED`)
- **Thesis**: Formalize *State-Dependent Strategic Heterophily* via game payoff cross-differences (submodularity $\mathcal{C}_{ij}(s) < 0$). Prove that non-negative MPNNs suffer *Symmetry-Lock* and *Depth-Induced Homogenization*, and design a Signed Bilinear Coordination Critic coupled with a Normalized Signed-Laplacian Actor ($\bar{L}_s = I - \bar{D}^{-1/2} W_s \bar{D}^{-1/2}$, $\text{spec}(\bar{L}_s) \subseteq [0, 2]$) via CTDE polarity distillation.
- **Verdict**: **SURVIVED (9.0/10)** — Unifies game-theoretic submodularity with signed spectral graph theory; subsumes deep $K$-layer anti-oversmoothing while maintaining single-pass decentralized execution and zero-shot $N$-scale transfer.

### Idea #2: Spectral Orthogonality of Team Value and Counterfactual Credit
- **Thesis**: Prove team state value $V_{\text{tot}}(s) \in \ker(L)$ and zero-sum counterfactual credit $\tilde{A}_i \in \ker(L)^\perp$ occupy orthogonal Laplacian subspaces; decouple low-pass value filters from high-pass advantage wavelets.
- **Verdict**: **SURVIVED (8.2/10)** — Clean linear algebra; partially subsumed by Idea #1's signed-Laplacian nullspace theory, kept as backup candidate #2.

### Idea #3: Curvature-Induced Credit Starvation & Effective-Resistance Rewiring
- **Thesis**: Bound counterfactual value-decomposition gradients across negatively curved graph bottlenecks (Ollivier-Ricci curvature) and dynamically add Fiedler-maximizing virtual edges in CTDE critics.
- **Verdict**: **SURVIVED (8.0/10)** — Strong geometric flavor, kept as backup candidate #3.

### Idea #4: Graphon-Consistent Mean-Field Value Factorization for $N \to \infty$ Scale Transfer
- **Thesis**: Prove cut-norm Lipschitz Bellman stability $\|V_{G_N} - V_W\| \le C \|G_N - W\|_{\square}$ and normalize attention entropy + additive value mixers for zero-shot $N = 8 \to 128$ transfer.
- **Verdict**: **SURVIVED (7.8/10)** — Strong continuum-limit theory; degree/edge normalization insight integrated directly into Idea #1's critic.

### Idea #5: Spatio-Temporal GATv2 + Transformer Memory in MAPPO (`KILLED`)
- **Kill Reason**: Classic incremental "Architecture A + Architecture B" stitching without a provable theoretical impossibility or game-theoretic failure mode; high rejection risk under AI peer review.

### Idea #6: Higher-Order $k$-WL Simplicial Message Passing for MARL (`KILLED`)
- **Kill Reason**: $O(N^3)$ memory/compute blowup for 2-WL/3-WL tensors destroys scalability past $N=16$, while practical MARL coordination bottlenecks rarely stem from 1-WL non-isomorphic regular graph pathology.

### Idea #7: Diffusion-Generated Communication Topologies per Timestep (`KILLED`)
- **Kill Reason**: Running iterative denoising steps inside every RL environment step incurs $20\times$ rollout slowdown without theoretical convergence guarantees under non-stationary policy gradients.

### Idea #8: Contrastive Mutual-Information Graph Pruning for Sparse Comm (`KILLED`)
- **Kill Reason**: Heavy overlap with prior sparse communication MARL literature (SchedNet, TarMAC, MAGIC, CASEC) with low theoretical differentiation.
