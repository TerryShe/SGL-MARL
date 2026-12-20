# Research Output Manifest

> Auto-maintained by ARIS skills. Tracks all generated artifacts across the research lifecycle.

| Timestamp | Skill | File | Stage | Description |
|-----------|-------|------|-------|-------------|
| 2026-12-19 12:38 | /setup | CLAUDE.md | setup | Initialize ARIS dashboard and CVPR 2026 LaTeX template |
| 2026-12-19 12:40 | /idea-creator | idea-stage/IDEA_REPORT.md | idea | Brainstorm 8 pure MARL+GNN theoretical research directions and kill 4 weak/incremental candidates |
| 2026-12-19 12:41 | /novelty-check | idea-stage/IDEA_CANDIDATES.md | idea | Curate 4 surviving pure MARL+GNN theoretical candidates and select Strategic Heterophily & Signed-Laplacian MARL |
| 2026-12-19 12:42 | /research-review | refine-logs/round_1_council_review.md | refine | Round-1 blind cross-model adversarial review via Codex GPT-6.3-Astra (`reviewer2` + `theory_critic`) + analytical MVP verification |
| 2026-12-19 12:43 | /research-refine | idea-stage/docs/research_contract.md | idea | Lock refined SGL-MARL contract resolving automorphism, frustrated odd-cycle, and unary-dominance edge cases |
| 2026-12-19 12:43 | /research-refine | refine-logs/FINAL_PROPOSAL.md | refine | Snapshot refined mathematical & algorithmic proposal |
| 2026-12-19 12:43 | /experiment-plan | refine-logs/EXPERIMENT_PLAN.md | refine | Define 4 experiment blocks (B1-B4) with matched-randomness, anti-leakage, and causal polarity controls |
| 2026-12-19 12:43 | /experiment-plan | refine-logs/EXPERIMENT_TRACKER.md | refine | Initialize execution tracker (`M0-MVP` DONE; `EXP-B1..B4` queued) |
| 2026-12-19 15:33 | /run-experiment | results/block1_phase_sweep.json | experiment | Complete 5-seed (rho, K) phase grid, frustrated depth scaling (K=1..8), and unary-dominance control |
| 2026-12-19 16:22 | /run-experiment | results/block2_main_benchmarks.json | experiment | Complete 5-seed main 10-method benchmark comparison across 4 Graph Markov Games |
| 2026-12-19 16:24 | /paper-plan | PAPER_PLAN.md | paper | Lock CVPR 2026 8-page section plan and claim-evidence matrix |
| 2026-12-19 16:25 | /paper-write | paper/round1/main_round1.pdf | paper | Compile Round-1 CVPR 2026 draft for adversarial audit |
| 2026-12-19 16:35 | /auto-review-loop | review-stage/AUTO_REVIEW.md | review | Round-1 Codex GPT-6.3-Astra forensic audit (3.5/10, 243 records verified, 6 concrete fixes identified) |
| 2026-12-19 17:30 | /run-experiment | scripts/run_matched_controls.py | experiment | Execute 5-seed architecture-matched 48/24 dual-stream controls (`SGL-Unsigned`, `SGL-FixedNeg`, `SGL-ShuffledSign`) |
| 2026-12-19 17:38 | /auto-review-loop | paper/round2/main_round2.pdf | review | Round-2 Codex GPT-6.3-Astra forensic audit (5.0/10, 274 records verified, 4 final causal/layout items identified) |
| 2026-12-19 18:41 | /run-experiment | results/block5_frozen_interventions.json | experiment | Execute 5-seed zero-leakage `SignedCoalition-MG`, exact-multiset PPO-ratio==1.0 `ShuffledSign`, `FixedNeg` N=64 transfer, 25 `.pt` checkpoints, and frozen-policy interventions |
| 2026-12-19 19:03 | /auto-review-loop | review-stage/REVIEW_STATE.json | review | Round-3 independent fresh-context forensic verification (7.3/10, verdict: `ready`, 359 records & 25 checkpoints verified to 0.000e+00 error) |
| 2026-12-19 19:06 | /paper-write | paper/main.pdf | paper | Final compiled CVPR 2026 anonymous review PDF (`paper/main.pdf`) and camera-ready PDF (`paper/SGL_MARL_camera_ready.pdf`) |
