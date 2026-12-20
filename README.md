# SGL-MARL: Strategic Heterophily and Frustration-Aware Signed-Laplacian Multi-Agent Reinforcement Learning

> **Autonomous Research Built via [ARIS (Auto-Research-In-Sleep)](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep)**  
> Cross-Model Adversarial Collaboration: **Google Antigravity** (Executor) × **OpenAI Codex GPT-6.3-Astra** (Independent Adversarial Reviewer)  
> Supplementary Proofs & Complete 95% CI Tables: [`paper/supplementary.pdf`](paper/supplementary.pdf)

## Overview

Standard permutation-equivariant Graph Neural Network (GNN) policies in Multi-Agent Reinforcement Learning (MARL)—such as DGN, MAGIC, and InforMARL—aggregate neighbor messages through non-negative row-stochastic operators ($\alpha_{ij} \ge 0, \sum_j \alpha_{ij} = 1$). This imposes an implicit **Strategic Homophily** inductive bias that contracts non-consensus decision modes under **Strategic Heterophily** (submodular anti-coordination, spatial dispersion, flanking encirclement, and channel collision avoidance). Conversely, naive unnormalized signed graph propagation decays toward zero on **structurally frustrated odd cycles** (e.g., all-negative triangles $K_3^-$ where $\lambda_{\min}(\bar{L}_s) = 0.5 > 0$).

**SGL-MARL** resolves both pathologies strictly within Centralized Training with Decentralized Execution (CTDE) without agent IDs:
1. **Centered-Simplex Pairwise Coordination Critic**: Parameterizes pairwise interactions in the zero-mean simplex basis $\tilde{\phi}(a) = e_a - \frac{1}{|\mathcal{A}|}\mathbf{1}$, yielding closed-form sign-identifiable co-advantage curvature $\mathcal{C}_{ij}(s; a, b) = \frac{2}{|\mathcal{E}_t|} w_{ij}(s)$ and exact $O(|\mathcal{A}|)$ zero-mean marginal counterfactual credit $A_i^{\mathrm{CF}}$ ($\mathbb{E}_{a_i \sim \pi_i}[A_i^{\mathrm{CF}}] = 0$, blended with team GAE) without numerical Hessians.
2. **Edge-Pooled Local Polarity Distillation**: Trains a symmetric 1-hop decentralized gate $\hat{p}_{ij}(o_i, o_j) \in [-1, 1]$ from pooled centered-simplex critic curvature to track state-dependent strategic polarity reversals within a single episode.
3. **Dual-Stream Ego-Decoupled Per-Node RMS-Normalized Signed-Laplacian Actor**: Propagates relational features through a `(48D Signed W_s + 24D Magnitude-Envelope |W_s|)` dual stream over $\bar{L}_s = I - \bar{D}^{-1/2} \hat{W}_s \bar{D}^{-1/2}$ ($\operatorname{spec}(\bar{L}_s) \subseteq [0, 2]$, requiring a $(K+1)$-hop decentralized observation horizon: 1 scalar signed-degree handshake + $K$ local feature rounds) with 0-hop row-wise RMS normalization and ego-unary decoupling, preventing representation collapse on frustrated odd-cycle topologies while enabling zero-shot population scale transfer ($N = 8 \to 64$).

---

## Repository Structure (ARIS Standard Hierarchy)

```text
.
├── CLAUDE.md / GEMINI.md            # ARIS Pipeline Status dashboard & project constraints
├── MANIFEST.md                      # Timestamped artifact ledger across all ARIS stages
├── findings.md                      # Cross-stage scientific & engineering discovery log
├── PAPER_PLAN.md                    # Claim-Evidence matrix & CVPR 2026 section plan
├── NARRATIVE_REPORT.md              # Structured synthesis feeding ARIS Workflow 3
├── requirements.txt                 # Python dependencies
│
├── idea-stage/                      # ARIS W1: Idea Discovery & Novelty Filtering
│   ├── IDEA_REPORT.md               # Raw 8-idea brainstorm & kill analysis
│   ├── IDEA_CANDIDATES.md           # Curated viable pool & selection rationale
│   └── docs/research_contract.md    # Active mathematical & empirical research contract
│
├── refine-logs/                     # ARIS W1.5: Adversarial Refinement & Experiment Tracking
│   ├── round_1_council_review.md    # Verbatim GPT-6.3-Astra (`reviewer2` + `theory_critic`) blind review
│   ├── FINAL_PROPOSAL.md            # Refined post-pivot theoretical & algorithmic spec
│   ├── EXPERIMENT_PLAN.md           # 4-block experimental & causal ablation blueprint
│   ├── EXPERIMENT_TRACKER.md        # Run status checklist
│   ├── EXPERIMENT_RESULTS.md        # Auto-audited 5-seed statistical summary & p-values
│   └── EXPERIMENT_LOG.md            # Full 5-seed metrics & reproduction records
│
├── review-stage/                    # ARIS W2: Autonomous Multi-Round Adversarial Review Loop
│   ├── AUTO_REVIEW.md               # Multi-round Codex GPT-6.3-Astra peer review & score progression
│   └── REVIEW_STATE.json            # Structured review loop state
│
├── research-wiki/                   # ARIS Structured Knowledge Base (Claims, Ideas, Experiments)
│
├── src/                             # Vectorized PyTorch CUDA MARL + GNN Library
│   ├── envs.py                      # 5 batched GPU environments (randomized slot permutation, zero index leakage)
│   ├── models.py                    # SGL-MARL, 9 baselines, 10 ablations, centered-simplex pairwise critic, QMIX
│   └── algos.py                     # Vectorized PPO / Hybrid Counterfactual-GAE / QMIX training engine
│
├── scripts/                         # Deterministic Verification, Training, Audit & Plotting Scripts
│   ├── test_integrity.py            # 0-token mathematical, spectrum, (K+1)-hop locality & ShuffledSign PPO-ratio==1.0 unit tests
│   ├── smoke_test.py                # Fast 1-minute GPU sanity check across tasks
│   ├── run_experiments.py           # Full 5-seed (`0..4`) benchmark & ablation campaign (Blocks B1-B4)
│   ├── run_matched_controls.py      # 5-seed architecture-matched dual-stream causal control suite
│   ├── run_round3_falsification.py  # 5-seed zero-leakage SignedCoalition-MG, FixedNeg N=64 & frozen-policy interventions
│   ├── audit_claims.py              # Automated 5-seed completeness & paired t-test auditor
│   └── generate_figures_and_tables.py # Builds all CVPR vector PDF plots & LaTeX tables directly from `results/*.json`
│
├── results/                         # Raw 5-seed JSON experiment outputs (Blocks B1-B5) + 25 `.pt` seed checkpoints
└── paper/                           # Generated Vector Figures & Standalone Supplementary Material
    ├── figures/                     # Programmatically generated vector PDF figures (`fig1`..`fig5`, with 95% CIs)
    └── supplementary.pdf            # Official CVPR 2026 Supplementary Material (Proofs A.1-A.3, Hyperparams B, Full 95% CI/SD Tables C)
```

---

## Quick Start & Reproducibility

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Tested on Python 3.11 + PyTorch `2.9.0+cu130` on a single NVIDIA GeForce RTX 5060 Ti 16 GB GPU.)*

### 2. Run Mathematical, Spectral & Decentralized Locality Unit Tests (< 3 seconds)
```bash
python scripts/test_integrity.py
```
Verifies: (1) Exact permutation equivariance (`~1e-7`), (2) Exact $(K+1)$-hop decentralized observation receptive field (`0.0` gradient leakage at distance $\ge K+2$), (3) Theorem 2 spectrum $\subseteq [0, 2]$ & frustrated $K_3^-$ non-collapse under local RMS normalization, and (4) Proposition 1 closed-form curvature & exact zero-mean marginal counterfactual advantage.

### 3. Reproduce Full 5-Seed GPU Experiment Suite (`seeds = 0, 1, 2, 3, 4`)
```bash
python scripts/run_experiments.py --block all --seeds 0 1 2 3 4
python scripts/run_matched_controls.py
python scripts/run_round3_falsification.py
python scripts/audit_claims.py
```

### 4. Regenerate All Publication Vector Figures & Summary Tables from Raw JSON Logs
```bash
python scripts/generate_figures_and_tables.py
```
