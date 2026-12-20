# SGL-MARL Architecture Specification

1. **Decentralized $(K+1)$-Hop Receptive Field**:
   - Step 0 (1-hop scalar handshake): Compute $\hat{p}_{ij}(o_i, o_j) = \tanh(\psi_\theta([o_i \| o_j] + [o_j \| o_i]))$ and exchange scalar signed degrees $\bar{d}_j = \sum_{m \in \mathcal{N}(j)} |\hat{p}_{jm}| + \varepsilon$.
   - Steps $1 \dots K$: Propagate `(48D Signed Stream W_s + 24D Magnitude-Envelope Stream |W_s|)` with odd 1-Lipschitz `tanh` activation on the signed branch, `GELU` on the envelope branch, and 0-hop per-node `RMSNorm`.
   - Verified `0.00e+00` Jacobian sensitivity at graph distance $\ge K+2$ (`scripts/test_integrity.py`).
2. **Ego-Unary Decoupling**:
   - Final logits combine dedicated 0-hop ego trunk $h_{i,\mathrm{ego}}^{(0)}$ with relational embedding $h_{i,\mathrm{rel}}^{(K)}$, safeguarding dominant individual action preferences on unary-dominated submodular games (`100.0%` optimal selection vs. `83.9%` for coupled `EgoMinusNbr`).
3. **Critic-Assisted Hybrid Advantage & Edge-Pooled Polarity Distillation**:
   - Separate state value baseline $V_\psi(S_t)$ (multi-step GAE) and pairwise action-value critic $Q_\phi^{\mathrm{tot}}(S_t, \mathbf{a}_t)$ (`r_t + 0.25 * td_delta`), combined via physical-unit hybrid advantage $\hat{A}_{i,t} = A_{\mathrm{team},t}^{\mathrm{GAE}} + 0.35 N A_{i,t}^{\mathrm{CF}}$.
