# Experiment Plan: SGL-MARL

> ARIS Workflow 1.5 (`/experiment-plan` -> `/experiment-bridge`). Incorporates all fairness, anti-leakage, and causal controls mandated by Round-1 `gpt-6.3-astra` Council review.

**Problem**: Non-negative row-stochastic GNNs in MARL damp out task-relevant anti-symmetric modes under strategic heterophily and collapse across multi-hop layers $K$, while naive unnormalized signed propagation decays to zero on frustrated odd-cycle interaction graphs.
**Method Thesis**: Coupling an identifiable centered-simplex pairwise critic with an ego-decoupled, RMS-normalized Signed-Laplacian actor (`SGL-MARL`) via CTDE polarity distillation preserves both balanced bipartite and frustrated $k$-way anti-coordination modes across deep $K$-hop communication and transfers zero-shot across population scales $N$.

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|-------|----------------|----------------------------|---------------|
| **C1**: Conditional Mode Separation under Matched Randomness | Proves advantage is NOT due to asymmetric randomness or index leakage | Across $\rho \in [-1, +1]$, `SGL-MARL` matches unsigned GNNs at $\rho > 0$ and decisively beats `GCN/GAT/Res-GAT/EgoMinusNbr` (all given identical $\xi_i$) at $\rho < 0$ | B1, B4 |
| **C2**: Frustration-Aware Depth Stability ($K = 1 \dots 8$) | Resolves the all-negative triangle $K_3^-$ collapse counterexample | Normalized unsigned Dirichlet energy & return stay high up to $K=8$ on frustrated triangle/geometric graphs; removing RMSNorm causes deep decay | B1, B4 |
| **C3**: Exact Polarity Recovery & Dynamic Flip Tracking | Validates closed-form critic curvature & local distillation without Hessian noise | $>90\%$ edge sign recovery accuracy on observable regimes; visual time-series of $\hat{w}_{ij}(t)$ flipping from $+1$ (approach) to $-1$ (target dispersion) | B2, B4 |
| **C4**: Broad Benchmark & Zero-Shot Scale Transfer ($N=8 \to 64$) | Demonstrates MARL practicality beyond synthetic matrix games | Superior 5-seed return on `DynamicSplit-Nav`, `Flanking-Encirclement`, and `MultiHop-AntiCollision`, plus zero-shot $N \in \{4,8,16,32,64\}$ generalization where `MAPPO-ID` fails | B2, B3 |

## Experiment Blocks

### Block 1 (B1): $(\rho, K)$ Phase Transition & Balanced vs. Frustrated Spectral Verification
- **Claims tested**: C1, C2
- **Tasks**: `RegimeSweep-MG` over grid $\rho \in \{-1.0, -0.5, 0.0, +0.5, +1.0\} \times K \in \{1, 2, 4, 6, 8\}$ on (a) Balanced Two-Coalition / Ring-Chord graph and (b) Frustrated Triangle-Rich Chordal graph ($N=12$), plus Unary-Dominated Submodular control ($Q = [[3,2],[2,0]]$).
- **Compared systems**: `GAT-MAPPO`, `GCN-MAPPO`, `Res-GAT-MAPPO`, `EgoMinusNbr-MAPPO`, `FAGCN-MAPPO`, `SGL-MARL (Ours)`, `Oracle-Signed`.
- **Metrics**: Normalized Optimal Return Ratio ($J / J^*$), Unsigned Normalized Dirichlet Energy $\widetilde{\mathcal{E}}_{\text{Dir}}(H^{(K)})$, Polarity Sign Accuracy.
- **Seeds**: 5 seeds (`0, 1, 2, 3, 4`).
- **Priority**: MUST-RUN

### Block 2 (B2): Main Cooperative MARL Physics & Frustrated Graph Benchmarks
- **Claims tested**: C1, C3, C4
- **Tasks**:
  1. `DynamicSplit-Nav` ($N=8$ agents, dynamic approach $\to$ dispersion physics, partial comm radius)
  2. `Flanking-Encirclement` ($N=6$ pursuers around evasive prey, frustrated angular sector repulsion)
  3. `MultiHop-AntiCollision` ($N=12$ frustrated geometric graph, 1-hop channel anti-collision + 3-hop relay coordination)
- **Compared systems**: `IPPO`, `MAPPO`, `MAPPO-ID`, `QMIX`, `GCN-MAPPO`, `GAT-MAPPO`, `Res-GAT-MAPPO`, `EgoMinusNbr-MAPPO`, `FAGCN-MAPPO`, `SGL-MARL (Ours)`.
- **Metrics**: Episodic Team Return, Success / Coverage / Collision-Free Rate, Intra-Episode Polarity Trajectory $\hat{w}_{ij}(t)$.
- **Seeds**: 5 seeds (`0, 1, 2, 3, 4`).
- **Priority**: MUST-RUN

### Block 3 (B3): Zero-Shot Population Scale Generalization ($N = 8 \to 64$)
- **Claim tested**: C4
- **Protocol**: Train policies strictly at $N = 8$ on `DynamicSplit-Nav` and `MultiHop-AntiCollision`; evaluate **zero-shot without fine-tuning** at $N \in \{4, 8, 16, 32, 64\}$ (5 seeds). Verify `MAPPO-ID` fails dimensionally / via zero-padding degradation while `SGL-MARL` preserves per-agent normalized return.
- **Priority**: MUST-RUN

### Block 4 (B4): Causal Polarity & Architectural Ablation Suite
- **Claims tested**: C1, C2, C3
- **Variants**:
  1. `SGL-MARL (Full)`
  2. `Oracle-Signed` (upper-bound check)
  3. `w/o Polarity Distillation` ($\mathcal{L}_{\text{pol}} = 0$, pure RL actor gradients)
  4. `w/o RMS LayerNorm` (naive $(I - \alpha \bar{L}_s)^K$ — tests Theorem 2 frustrated decay!)
  5. `w/o Ego-Unary Decoupling` (tests unary-dominated submodular counterexample!)
  6. `w/o Tie-Breaking Channel` ($\xi_i = 0$ — tests Theorem 1(a) automorphism bound!)
  7. `Inverted-Sign` ($-\hat{w}_{ij}$ — causal falsification control!)
  8. `Shared Bilinear Critic + Unsigned GAT Actor` (isolates Signed Actor from Bilinear Critic!)
- **Seeds**: 5 seeds (`0, 1, 2, 3, 4`).
- **Priority**: MUST-RUN

## Run Order & Compute Budget
- **Hardware**: NVIDIA GeForce RTX 5060 Ti (16 GB VRAM), vectorized batched GPU environments (`B = 128` parallel envs on CUDA).
- **Estimated Wall-Clock**: M0 Sanity (~2 min) -> B1 Phase Sweep (~12 min) -> B2 Main Benchmarks (~20 min) -> B3 Zero-Shot Scale (~5 min) -> B4 Causal Ablations (~12 min). Total ~50 minutes GPU wall-clock.
