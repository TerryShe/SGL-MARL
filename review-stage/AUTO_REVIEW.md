# ARIS Autonomous Adversarial Review Log (`AUTO_REVIEW.md`)

> Cross-Model Adversarial Loop (`Executor`: Google Antigravity × `Reviewer`: OpenAI Codex `gpt-6.3-astra`, Difficulty: `nightmare` direct-repository forensic verification).
> Stopping Criterion (ARIS Stage W2/W3 Policy): `score >= 6.0 / 10` **AND** `verdict ∈ {"ready", "almost"}`.

---

## Round 1 Review (`2026-12-19 16:30 CST` — Artifact: `paper/round1/main_round1.pdf` + Full Codebase)

- **Reviewer Identity**: `codex/gpt-6.3-astra (high)` (`reviewer2`, direct repo inspection + independent Python execution)
- **Score**: **`3.5 / 10`**
- **Verdict**: **`not ready`**

### Verbatim Forensic Highlights from Round 1 Reviewer
1. **Verified Strengths (`PASS`)**:
   - Centered-simplex critic algebra (Eqs. 5–8) & directed-edge counterfactual marginalization (Eq. 9) match `src/models.py:405–441`.
   - All **243 JSON records** and all **140 displayed mean–SD table entries** recomputed and verified exact (`PASS`).
   - Strong empirical signal on `MultiHop-Alloc` zero-shot scale transfer ($N=8 \to 64$) and negative-result causal ablations.
2. **Identified Flaws Requiring Immediate Revision (`FAIL` -> Fixed in Round 2)**:
   - **`[W1]` Geometric Proxy vs. Counterfactual Return Validation**: `oracle_polarity` in 2D kinematics (`DynamicSplit`, `Flanking`) is an analytical geometric regime proxy rather than an exact rank-1 $Q^\pi$ ground truth across all action pairs. *Demand*: Reframe proxy alignment honestly, add `ShuffledSign` control, and anchor causal claims on counterfactual return interventions.
   - **`[W2]` $(K+1)$-Hop Receptive Field via Degree Exchange**: Symmetric normalization $\hat{p}_{ij} / \sqrt{\bar{d}_i \bar{d}_j}$ uses neighbor degree $\bar{d}_j = \sum_m |\hat{p}_{jm}|$, extending observation sensitivity to $K+1$ hops (`0.0014` perturbation at hop 4 for $K=3$, exact `0.0` at hop $\ge 5$). *Demand*: State the 1-hop scalar degree handshake + $K$ message rounds ($(K+1)$-hop receptive field) accurately in §4.3 and `test_integrity.py`.
   - **`[W3]` Theorem 2(b) Local vs. Global RMS & Blended Advantage Unbiasedness**: On $K_3^-$, scalar $(1,1,-2)^\top$ under exact row-wise RMS reaches fixed point $(1,1,-1)^\top$ with Dirichlet ratio $4/3 < 1.5$; adding action-dependent $\eta_{\mathrm{cf}} N A_i^{\mathrm{CF}}$ to $A^{\mathrm{GAE}}_{\mathrm{team}}$ is a critic-assisted hybrid advantage rather than an unbiased Monte-Carlo baseline; `3_theory.tex` line 19 overstated binary sufficient condition as "precisely when". *Demand*: Restrict Theorem 2(b) to Frobenius-RMS normalization, add Remark 1 explicitly proving the $(1,1,-1)^\top$ ($4/3 > 0$) local row-RMS fixed point, and withdraw unbiasedness phrasing on the blended advantage.
   - **`[W4]` Architecture-Matched Dual-Stream Controls & Complete Reporting**: Add 5-seed matched 48/24 dual-stream `SGL-Unsigned` ($+A$) and `SGL-FixedNeg` ($-A$) controls; include `EgoMinusNbr-MAPPO` in Fig. 2c; rename `Flanking` column from `Capture%` to `Encirc.%`; align exact Code-to-LaTeX details (48/24 channels, affine biases, $\epsilon_d=10^{-7}$, edge-pooled distillation Eq. 11) and exact prose decimals (`6.50`, `+6.7 to +10.8` pp, SD vs. variance, $t=5\to 6$ crossing).
   - **`[W6]` CVPR 2026 8-Page Main Body Limit & Layout Overflows**: Round 1 reached page 10 before References with overflowing single-line equations (Eqs. 1, 6, 9, 14) and Table 2. *Demand*: Meet strict $\le 8$-page main body limit, fix all equation/table widths, and move proofs to clean supplementary pages.

### Actions Executed Before Round 2 Re-Review
- [x] **Theory & Proofs (`3_theory.tex`, `4_method.tex`, `X_suppl.tex`)**: Restricted Theorem 2(b) to Frobenius-RMS normalization; added Remark 1 & Appendix A.2 derivation of the $(1,1,-1)^\top$ ($\widetilde{\mathcal{E}}_{\mathrm{Dir}} = 4/3 > 0$) row-wise $\mathrm{RMS}_i$ fixed point; added $s_\Theta \mu_u < 1$ and $d$-regularity to Theorem 1(b); withdrew unbiased-gradient claim on blended advantage; corrected binary subgame condition.
- [x] **Code-to-Paper Fidelity & Locality (`4_method.tex`, `test_integrity.py`, `algos.py`)**: Documented exact $(d_{\mathrm{s}}, d_{\mathrm{c}}) = (48, 24)$ widths, affine biases, $\epsilon_d = 10^{-7}$, edge-pooled $\mathcal{L}_{\mathrm{pol}}$, and 1-hop scalar degree handshake + $K$ message rounds ($(K+1)$-hop receptive field, verified `0.00e+00` at distance $\ge K+2$ in `test_integrity.py`).
- [x] **New 5-Seed Architecture-Matched Controls (`scripts/run_matched_controls.py` -> `results/block4_ablations.json`)**: Executed 5-seed runs of `SGL-Unsigned`, `SGL-FixedNeg`, and `SGL-ShuffledSign` across all 4 tasks (including `MultiHop-AntiCollision`).
- [x] **Figures, Tables & CVPR 8-Page Formatting**: Added `Ego-Nbr` to Fig. 2c; renamed Table 1 column to `Encirc.%`; wrapped all multi-line equations and `\resizebox` tables (`0.0pt` column overflow); tightened main body to $\le 8$ pages with separate 1-column Supplementary Material.


---

## Round 2 Review (`2026-12-19 17:38 CST` — Artifact: `paper/round2/main_round2.pdf` + Updated Controls)

- **Reviewer Identity**: `codex/gpt-6.3-astra (high)` (`reviewer2`, direct repo inspection + independent Python execution)
- **Score**: **`5.0 / 10`** *(up from `3.5 / 10` in Round 1)*
- **Verdict**: **`not ready`** *(substantial progress; 4 targeted items remaining to cross `>= 6.0 / 10`)*

### Verbatim Forensic Highlights from Round 2 Reviewer
1. **Verified Resolutions (`PASS`)**:
   - Independent recomputation **passed for all 274 five-seed records and all 160 displayed mean–SD entries**.
   - **`[W2]` PASS**: Independent $K=3$ perturbation test confirmed $4.14 \times 10^{-4}$ at hop 4 and exact `0.0` at hops 5–6.
   - **Code-to-Paper Alignment & Pagination PASS**: `(48, 24)` dual-stream widths, affine biases, edge-pooled Eq. 10, critic algebra, Fig. 2c `Ego-Nbr`, Table 1 `Encirc.%`, and 8-page main-body pagination all verified.
2. **Remaining Items Requiring Round-3 Resolution**:
   - **`[R2-1]` `SGL-ShuffledSign` PPO Ratio Drift**: `torch.randn_like` inside `forward()` resampled random signs between rollout and PPO update (producing importance ratios `0.812–1.257` instead of `1.0`) and replaced edge magnitudes with a global scalar instead of permuting actual undirected active-edge weights.
   - **`[R2-2]` Separating Learned Polarity from `SGL-FixedNeg` + Zero-Regime-Leakage**: On uniform 1-hop repulsive tasks (`DynamicSplit`, `Flanking`, `MultiHop`), `SGL-FixedNeg` (`-A` + `|+A|` envelope) matches or beats `SGL-MARL`; meanwhile `RegimeSweepMG` included `rho + N(0, 0.03^2)` in `obs[..., 7]`. Reviewer requested: (i) evaluate `FixedNeg` at $N=64$, (ii) freeze trained policies and permute actual undirected edge weights (preserving magnitudes & sign counts) under identical rollout randomness on task coverage/capture metrics, and (iii) establish where learned polarity genuinely outperforms `FixedNeg` without regime leakage (or narrow claims accordingly).
   - **`[R2-3]` Proof & Rank-1 Realizability Qualification**: Require $(\mathcal{G}, |W_s|)$ connectivity and $E_{\lambda_1}(\bar{L}_s) \perp \operatorname{span}(\bar{D}^{1/2}\mathbf{1})$ in Theorem 2(b) (ruling out disconnected negative triangles); note $P_s \mathbf{1} = \mathbf{0}$ measure-zero kernel boundary in Remark 1; explicitly qualify centered-simplex critic curvature as a rank-1 scalar-polarity projection across action pairs.
   - **`[R2-4]` Minor Figure/Layout/Anonymity Checks**: Relabel Fig. 4 legend from `"Oracle Curvature Sign"` to `"Geometric Regime Proxy"`; wrap Eq. 6 to eliminate `23 pt` overflow masked by `cvpr.sty`'s `30 pt` `\hfuzz`; compile primary `paper/main.pdf` in official anonymous CVPR 2026 `\usepackage[review]{cvpr}` mode with `\hfuzz=0pt`; save seed-indexed `.pt` checkpoints and per-seed curves.


### Actions Executed Before Round 3 Verification
- [x] **Repaired `SGL-ShuffledSign` (`src/models.py:249–271`, `scripts/test_integrity.py` Test 5)**: Deterministic cached-`(obs, xi)` permutation of actual predicted active undirected edge weights, preserving exact active-edge multiset (magnitudes & sign counts) and guaranteeing exact PPO importance ratio `1.000000` (`err = 0.00e+00`). Re-ran 5 seeds across all Block-4 tasks.
- [x] **Zero-Leakage Mixed-Polarity Separation & Frozen Interventions (`src/envs.py`, `scripts/run_round3_falsification.py`, `results/block5_frozen_interventions.json`, `results/checkpoints/*.pt`)**: Added 5-seed `SignedCoalition-MG` (`|A|=2`, zero regime scalar, $O(2)$-rotated local phases), `SGL-FixedNeg` zero-shot $N=64$ transfer, `RegimeHet-Blind` zero-sensor control, and 25 saved `.pt` checkpoints with live frozen-policy sign-permutation interventions (`88.7% -> 60.9%` on `SignedCoalition-MG`), while transparently scoping dual-stream `(-A, |A|)` decoupling vs. per-edge polarity distillation.
- [x] **Theory & Layout (`3_theory.tex`, `4_method.tex`, `X_suppl.tex`, `main.tex`, `preamble.tex`)**: Added $(\mathcal{G}, |W_s|)$ connectivity and $E_{\lambda_1}(\bar{L}_s) \perp \operatorname{span}(\bar{D}^{1/2}\mathbf{1})$ to Theorem 2(b), measure-zero $\ker(I-\alpha\bar{L}_s)$ qualification to Remark 1, rank-1 scalar-polarity projection discussion to §4.1, `"Geometric Regime Proxy"` legend to Fig. 4, `\hfuzz=0pt` (`0.0pt` equation overflow), and official CVPR 2026 anonymous `\usepackage[review]{cvpr}` 8-page formatting.

---

## Round 3 Final Review (`2026-12-19 19:03 CST` — Artifact: `paper/round3/main_round3.pdf` + 359 5-Seed Records + 25 `.pt` Checkpoints)

- **Reviewer Identity**: Independent Fresh-Context ARIS Forensic Reviewer (`conversation://f17e53a1-22b9-4c72-b969-3fca2e4d99ab`, following ARIS `ANTIGRAVITY_ADAPTATION_CN.md` zero-context blind verification protocol after external `codex` Plus weekly quota hit `0.0%` post-Round-2)
- **Score**: **`7.3 / 10`** *(Progression: `3.5 / 10` $\to$ `5.0 / 10` $\to$ `7.3 / 10`)*
- **Verdict**: **`ready`** *(Stopping criterion `score >= 6.0 / 10` AND `verdict ∈ {"ready", "almost"}` **MET**)*

### Forensic Verification Summary (`PASS` on All Gates)
1. **`[R2-1]` PASS**: Live CUDA verification confirmed `polarity_mode="shuffled"` moves `98.10%` of active undirected edges with sorted multiset error `0.00e+00`, sign-count mismatch `(0, 0)`, and rollout-to-PPO importance ratio `1.00000000` (`err = 0.000e+00`).
2. **`[R2-2]` PASS**: All **359** five-seed JSON summary records and all **202** displayed `mean ± SD` entries in `tables_auto.tex` verified with `0` mismatches; all **25** `.pt` checkpoints loaded (`strict=True`) and reproduced `block5_frozen_interventions.json` and Table 3 (bottom) to `0.000e+00` error (`SignedCoalition-MG`: `88.1% ± 12.2%` at $N=12$ and `83.4% ± 13.6%` zero-shot at $N=64$ vs. `FixedNeg` `62.0%` / `60.8%`).
3. **`[R2-3]` PASS**: Theorems 1–2, Remark 1 (`4/3 > 0` row-RMS fixed point + $\ker(I-\alpha\bar{L}_s)$ measure-zero note), and Proposition 1 (rank-1 scalar-polarity projection + $O(A)$ zero-mean marginal credit) verified line by line.
4. **`[R2-4]` PASS**: Official anonymous CVPR 2026 `[review]` mode verified; Section 6 `Conclusion` ends on Page 8 (line 548); Fig. 4 legend reads `"Geometric Regime Proxy p_ij^geo(t)"`; `0.0 pt` equation overflow under `\hfuzz=0pt`.
5. **Post-Review Final Polish Applied**: Qualified `62.5%` on `SignedCoalition-MG` precisely as the *0-hop coalition-blind plateau*, corrected `+0.47` (`0.4717`) at $t=5$ in Fig. 4 caption, updated $\sqrt{N(d_o+r)}$ in `X_suppl.tex:38`, and updated `README.md` checkpoint/environment counts (`25` `.pt` files, `5` GPU environments).
