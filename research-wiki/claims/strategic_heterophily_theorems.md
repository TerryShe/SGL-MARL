# Verified Mathematical Claims (SGL-MARL)

## 1. Theorem 1: Automorphism Invariance vs. Non-Consensus Mode Separation
- **Exact Automorphism Limit (1a)**: Under $\tau O = O$ and $\Xi \equiv 0$, *any* deterministic permutation-equivariant message-passing policy (unsigned or signed) yields $\pi_1 = \pi_2$, capping symmetric anti-coordination payoff on $K_2^-$ at $J \le 1/2$.
- **Matched Tie-Breaking Separation (1b)**: Under matched $\xi_i \sim \mathcal{N}(0, I_r)$ on connected $d$-regular graphs ($s_\Theta \mu_u < 1$), non-negative row-stochastic aggregation contracts $\Pi_\perp H_u^{(K)}$ as $O((s_\Theta \mu_u)^K)$, whereas balanced signed propagation preserves polarized modes $z \in \ker(\bar{L}_s)$ with $\widetilde{\mathcal{E}}_{\mathrm{Dir}}(z) = 2$.

## 2. Theorem 2 & Remark 1: Frustrated Odd Cycles and Normalization Semantics
- **Spectrum (2a)**: $\operatorname{spec}(\bar{L}_s) \subseteq [0, 2]$ for arbitrary symmetric signed weights $\hat{W}_s$, with $\lambda_{\min}(\bar{L}_s) = 0$ iff $(G, \operatorname{sign}(\hat{W}_s))$ is Harary-balanced. On frustrated $K_3^-$, $\operatorname{spec}(\bar{L}_s) = \{0.5, 0.5, 2.0\}$, causing unnormalized $(I - \alpha \bar{L}_s)^K H^{(0)} \to \mathbf{0}$.
- **Frobenius vs. Row-Wise RMS (2b & Remark 1)**: Global Frobenius-RMS power iteration converges to $E_{\lambda_1}(\bar{L}_s)$ with $\widetilde{\mathcal{E}}_{\mathrm{Dir}} \ge \lambda_2(\bar{L}_u) = 1.5$. Strictly 0-hop row-wise $\mathrm{RMS}_i$ prevents exponential vanishing without global pooling; on $K_3^-$, scalar $(1, 1, -2)^\top$ maps to fixed point $(1, 1, -1)^\top$ with $\widetilde{\mathcal{E}}_{\mathrm{Dir}} = 4/3 > 0$ (and empirically $\widetilde{\mathcal{E}}_{\mathrm{Dir}} \approx 1.43\text{--}1.47$ across $d=48$ signed channels).

## 3. Proposition 1: Centered-Simplex Sign Identifiability & Zero-Mean Marginal Credit
- Expanding pairwise critic interactions in $\tilde{\phi}(a) = e_a - \frac{1}{|\mathcal{A}|}\mathbf{1}$ yields closed-form co-advantage curvature $\mathcal{C}_{ij}(s; a, b) = \frac{2}{|\mathcal{E}_t|} w_{ij}(s)$ without numerical Hessians and $O(|\mathcal{A}|)$ analytic marginal counterfactual credit $A_i^{\mathrm{CF}}$ satisfying $\mathbb{E}_{a_i \sim \pi_i}[A_i^{\mathrm{CF}}] = 0$.
