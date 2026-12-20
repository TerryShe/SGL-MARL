# Idea Candidates

> Curated pool of viable pure MARL + GNN theoretical ideas surviving ARIS Stage W1 novelty and feasibility screening.

## Active Idea

**Current**: **Candidate 1 — Strategic Heterophily & Game-Coupled Signed-Laplacian MARL (`SGL-MARL`)** → see `docs/research_contract.md` for full context.

## Candidates

### Candidate 1: Strategic Heterophily & Game-Coupled Signed-Laplacian MARL (`SGL-MARL`)
- **One-line**: Formalizes state-dependent strategic heterophily via payoff submodularity and couples a Signed Bilinear Coordination Critic with a spectrally bounded Normalized Signed-Laplacian Actor to break symmetry-lock and deep over-smoothing.
- **Novelty score**: 9.0/10
- **Reviewer assessment**: Native game-theoretic formulation of heterophily (distinct from static node-label heterophily) + closed-form critic polarity without noisy numerical Hessians. Key risk: must benchmark against `FAGCN-MAPPO`, `Res-GAT-MAPPO`, and `OneHot-ID` baselines.
- **Pilot result**: SELECTED FOR ADVERSARIAL COUNCIL & FALSIFICATION
- **Estimated effort**: ~1.5 GPU hours on RTX 5060 Ti (16GB), medium implementation complexity.
- **Why selected first**: Highest conceptual originality, cleanest mathematical unification of game submodularity and signed graph spectrum, and striking visual diagnostics (2D $(\rho, K)$ phase transition + dynamic $+$ to $-$ edge polarity switching).

### Candidate 2: Spectral Orthogonality of Team Value and Counterfactual Credit
- **One-line**: Proves $V_{\text{tot}}(s) \in \ker(L)$ vs. zero-mean counterfactual credit $\tilde{A}_i \in \ker(L)^\perp$ subspace conflict and decouples low-pass critic consensus from high-pass actor wavelets.
- **Novelty score**: 8.2/10
- **Reviewer assessment**: Clean elementary proof; moderate risk of appearing close to multi-band static GNNs (`ACM-GNN`) if not carefully separated.
- **Pilot result**: NOT TESTED (depth-oversmoothing analysis integrated into Candidate 1's Theorem 2).
- **Estimated effort**: ~1.0 GPU hour.
- **Why not selected first**: Fixed unsigned spectral bands cannot adapt edge-by-edge when strategic coupling flips dynamically within an episode.

### Candidate 3: Curvature-Induced Credit Starvation in Graph Value Factorization
- **One-line**: Bounds counterfactual credit Jacobian decay via Ollivier-Ricci graph curvature and rewires CTDE bottlenecks via Fiedler-maximizing virtual edges.
- **Novelty score**: 8.0/10
- **Reviewer assessment**: Strong geometric theory; narrower applicability (mainly impacts barbell/bridge topologies).
- **Pilot result**: NOT TESTED
- **Estimated effort**: ~1.5 GPU hours.
- **Why not selected first**: Advantage is restricted to bottlenecked communication topologies rather than general cooperative games.

### Candidate 4: Graphon-Consistent Scale-Invariant MARL
- **One-line**: Proves cut-norm Lipschitz Bellman stability in the $N \to \infty$ Graphon MDP limit for zero-shot $N = 8 \to 128$ population transfer.
- **Novelty score**: 7.8/10
- **Reviewer assessment**: Rigorous continuum-limit math; prior Graphon-MARL works exist in mean-field control literature.
- **Pilot result**: NOT TESTED ($1/N$ and $1/|\mathcal{E}|$ scale normalization adopted into Candidate 1).
- **Why not selected first**: Higher prior-art density in Graphon Mean-Field Games (2022–2024).

## Killed Ideas

### Spatio-Temporal GATv2 + Transformer MAPPO
- **Kill reason**: Incremental A+B architectural combination without theoretical impossibility result.
- **Kill date**: 2026-12-19
- **Source**: IDEA_REPORT.md, Idea #5

### Higher-Order $k$-WL Simplicial MARL
- **Kill reason**: $O(N^3)$ tensor blowup prevents scaling beyond $N=16$; weak MARL motivation.
- **Kill date**: 2026-12-19
- **Source**: IDEA_REPORT.md, Idea #6

### Diffusion Topology Generator per RL Step
- **Kill reason**: $20\times$ inference overhead per timestep; unstable non-stationary RL loop.
- **Kill date**: 2026-12-19
- **Source**: IDEA_REPORT.md, Idea #7

### Contrastive MI Sparse Communication Pruning
- **Kill reason**: Overlaps heavily with MAGIC (NeurIPS 2021) and CASEC (ICLR 2022).
- **Kill date**: 2026-12-19
- **Source**: IDEA_REPORT.md, Idea #8

## Idea Switch Log

| Date | From | To | Reason |
|------|------|----|--------|
| 2026-12-19 | Initial Pool (8 ideas) | Candidate 1 (`SGL-MARL`) | Selected for highest MARL-native theoretical novelty and empirical falsifiability |
