# Findings

> **Cross-stage discovery log.** Records research insights and engineering lessons across ARIS stages.

---

# Research Findings

## [2026-12-19] Static GNN heterophily vs. MARL strategic heterophily
- Static GNN heterophily (Pei et al. 2020; Bo et al. 2021 FAGCN) defines edge homophily via static ground-truth node labels $y_i = y_j$, which do not exist in reinforcement learning.
- In Graph MARL, strategic coupling across an edge $(i, j) \in \mathcal{E}_t$ is governed by the state-dependent **payoff cross-difference / submodularity** $\mathcal{C}_{ij}(s)$ (or continuous cross-action Hessian $\frac{\partial^2 Q}{\partial a_i \partial a_j}$). Crucially, the *same* neighbor pair transitions dynamically from **strategic homophily** ($\mathcal{C}_{ij} > 0$, group approach) to **strategic heterophily** ($\mathcal{C}_{ij} < 0$, anti-crowding target split / flanking) within a single episode.
- Implication: Must include unsupervised `FAGCN-MAPPO` (ungrounded $\tanh$ edge gates) and `Res-GAT-MAPPO` (skip connections) in baselines to prove that game-critic polarity alignment + normalized signed-Laplacian spectral bounding ($\text{spec}(\bar{L}_s) \subseteq [0, 2]$) are both necessary.

---

# Engineering Findings

## [2026-12-19] Local GPU & CVPR 2026 LaTeX toolchain verification
- Verified `D:\anaconda3\envs\torch_env\python.exe` runs PyTorch `2.9.0+cu130` with CUDA enabled on NVIDIA GeForce RTX 5060 Ti (16 GB VRAM), with `numpy`, `scipy`, `matplotlib`, `networkx`, and `gymnasium` pre-installed.
- Verified `tectonic.exe` compiles official `CVPR2026-v1(latex)` (`cvpr.sty` + `ieeenat_fullname.bst`) cleanly with zero errors.

## [2026-12-19] Cross-model adversarial council (`gpt-6.3-astra`) caught 3 critical proof edge-cases
- **Finding 1 (Automorphism Limit)**: Under exact observation equality ($x_1 = x_2$), *every* deterministic equivariant operator (including negative edges) outputs $h_1 = h_2$, bounding binary anti-coordination to $\le 1/2$. Fix: state Theorem 1(a) as the automorphism impossibility bound (citing NeurIPS 2022 expressivity results) and Theorem 1(b) as conditional mode-filtering separation under **matched zero-mean tie-breaking inputs** $\xi_i \sim \mathcal{N}(0, I_r)$ provided equally to all baselines (`96.9%` vs. `52.7%` unsigned / `64.9%` residual / `64.9%` fixed high-pass).
- **Finding 2 (Frustrated Triangle $K_3^-$ Decay)**: On an all-negative triangle $K_3^-$, $\text{spec}(\bar{L}_s) = \{0.5, 0.5, 2.0\}$ has no zero eigenvalue, so naive $(I - \alpha \bar{L}_s)^K H^{(0)} \to \mathbf{0}$. Fix: remove $\varepsilon > 0$ diagonal perturbation (use exact degree guard $\bar{L}_{ii} = \mathbb{I}[\bar{d}_i > 0]$) and apply **layer-wise RMS normalization**, turning deep propagation into power iteration onto the minimum-frustration eigenspace $E_{\lambda_{\min}}(\bar{L}_s)$ (verified at $K=12$: normalized unsigned Dirichlet energy stays at exact `1.500000`).
- **Finding 3 (Centered-Simplex Identifiability & Unary Dominance)**: In $Q = [[3,2],[2,0]]$, curvature is $-1$ yet $(0,0)$ is optimal due to dominant unary marginals. Fix: parameterize pairwise critic interactions in the centered simplex basis $\tilde{\phi}(a) = e_a - \frac{1}{|\mathcal{A}|}\mathbf{1}$ ($\|\Delta \tilde{\phi}\|^2 = 2$, exact closed-form $\mathcal{C}_{ij} = \frac{2}{|\mathcal{E}|}w_{ij}$) and decouple the Actor's 0-hop ego-unary MLP from the $K$-hop signed relational stream.

## [2026-12-19] M0 GPU Pilot Discoveries: Odd Sign-Equivariant Nonlinearity & Dual Envelope Stream
- **Half-wave rectification distortion in signed GNNs**: Applying rectified activations (`GELU`/`ReLU`) after signed message passing clips negative polarized states ($-v \mapsto 0$), breaking anti-symmetry $h_i = -h_j$. Switching the signed stream to odd 1-Lipschitz `tanh` ($\tanh(-z) = -\tanh(z)$) raised 10-layer frustrated $K_3^-$ Dirichlet energy from `1.098` to `1.400` and improved frustrated anti-coordination from `83.8%` to `92.5%` (with `100.0%` critic and actor polarity recovery).
- **Odd-hop sign inversion of shared environmental cues**: On all-negative frustrated graphs (`MultiHopAntiCollision`), propagating shared gateway sub-band cues purely through $W_s < 0$ flips the cue sign at every odd hop ($+ \to - \to +$). Splitting the width $d$ into $d/2$ signed strategic channels ($W_s$) and $d/2$ magnitude-envelope context channels ($|W_s|$, excluding tie-breaking $\xi_i$) preserves parameter efficiency (`~27k` params vs. `60k` for 4-head GAT) while enabling simultaneous multi-hop consensus relay and 1-hop anti-collision.


## [2026-12-19] ARIS Round 1–3 Cross-Model Forensic Discoveries (`codex/gpt-6.3-astra`)
- **`(K+1)`-Hop Decentralized Receptive Field**: Symmetric degree normalization $\hat{p}_{ij} / \sqrt{\bar{d}_i \bar{d}_j}$ requires neighbor degree $\bar{d}_j = \sum_{m \in \mathcal{N}(j)} |\hat{p}_{jm}|$, adding one 1-hop scalar degree handshake before $K$ dual-stream message rounds (`0.00e+00` Jacobian sensitivity at distance $\ge K+2$).
- **Frobenius vs. 0-Hop Row-Wise RMS on Frustrated $K_3^-$**: Global Frobenius-RMS power iteration reaches the Courant-Fischer floor $\lambda_2(\bar{L}_u) = 3/2$ on connected frustrated graphs whenever $E_{\lambda_1}(\bar{L}_s) \perp \operatorname{span}(\bar{D}^{1/2}\mathbf{1})$, whereas strictly 0-hop row-wise $\mathrm{RMS}_i$ maps scalar $(1, 1, -2)^\top$ to fixed point $(1, 1, -1)^\top$ with $\widetilde{\mathcal{E}}_{\mathrm{Dir}} = 4/3 > 0$ (Remark 1 & Appendix A.2).
- **Exact-Multiset `ShuffledSign` & Dual-Stream vs. Per-Edge Polarity Double Dissociation**: Permuting actual predicted active-edge weights deterministically per cached `(obs, xi)` (preserving exact edge magnitudes, sign counts, and PPO importance ratio `== 1.0`) leaves spatially uniform negative regimes (`Het-K6`, `DynSplit`, `Flanking`, `MultiHop`) invariant because all active edges share $\hat{p}_e < 0$, confirming that dual-stream `(-A, |A|)` decoupling solves uniform repulsion with multi-hop context. Conversely, on zero-leakage mixed-polarity **`SignedCoalition-MG`** ($+1$ and $-1$ edges per node, $O(2)$-rotated local phases, exact $62.5\%$ fixed-sign ceiling), `Dual FixedNeg (-A)` (`62.0%`), `Dual Unsigned (+A)` (`61.3%`), and exact-multiset `Dual ShuffledSign` (`62.2%`) all stall at `62.5%`, whereas `SGL-MARL` reaches **`88.1% ± 12.2%`** (`83.4% ± 13.6%` zero-shot at $N=64$ vs. `60.8%` `FixedNeg`), and frozen-policy exact-multiset permutation drops accuracy from **`88.7% -> 60.9%`**.
