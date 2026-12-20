# Experiment Tracker

> Execution checklist for ARIS Stage W1.5 (`TODO` → `RUNNING` → `DONE`).

| Run ID | Block | Description | Seeds | Status | Notes |
|--------|-------|-------------|-------|--------|-------|
| `M0-MVP` | Pre-GPU | Analytical falsification on $K_3^-$ frustrated triangle, 2-coalition SBM, and unary-dominated matrix | Deterministic + 300 MC | `DONE` | Passed: $K_3^-$ rel Dirichlet energy `1.500`; SBM `96.9%` vs `52.7%` unsigned / `64.9%` residual |
| `M0-CAL` | Pre-GPU | 4-task GPU calibration & `test_integrity.py` 0-token gate | Seed 0 | `DONE` | All 4 unit tests `PASS`; `SGL-MARL` leads with `90.6%–100.0%` polarity recovery |
| `EXP-B1` | Block 1 | $(\rho, K)$ 2D phase-transition sweep + balanced vs. frustrated depth $K \in \{1,2,4,6,8\}$ + unary control | 5 (`0..4`) | `DONE` | Saved `results/block1_phase_sweep.json`; monotonic climb `79.2%->87.0%` at $\rho=-1, K=8$ |
| `EXP-B2` | Block 2 | Main 4 MARL benchmarks across 10 methods (`IPPO`..`SGL-MARL`) | 5 (`0..4`) | `DONE` | Saved `results/block2_main_benchmarks.json`; top equivariant return across tasks, `92.3%–100%` pol acc |
| `EXP-B3` | Block 3 | Zero-shot scale transfer ($N_{\text{train}}=8 \to N_{\text{test}} \in \{4,8,16,32,64\}$) incl. `SGL-FixedNeg` & `SignedCoalition-MG` | 5 (`0..4`) | `DONE` | Saved `results/block3_scale_transfer.json`; `SGL-MARL` leads all three $N=64$ benchmarks (`MultiHop` `64.6%`, `DynSplit` `-127.6`, `SignedCoalition` `83.4%` vs `FixedNeg` `60.8%`) |
| `EXP-B4` | Block 4 | 11-variant architecture-matched dual-stream & component ablation suite across 6 tasks (`Hom+1`, `Het-K6`, `DynSplit`, `Flanking`, `MultiHop`, `SignedCoalition`) | 5 (`0..4`) | `DONE` | Saved `results/block4_ablations.json`; exact-multiset PPO-ratio-1.0 `ShuffledSign` (`62.2%`) & `FixedNeg` (`62.0%`) hit `62.5%` ceiling on `SignedCoalition` vs `SGL-MARL` `88.1%` |
| `EXP-B5` | Block 5 | Frozen-policy exact-multiset sign-permutation interventions, `RegimeHet-Blind` zero-sensor control, & 30 saved `.pt` seed checkpoints | 5 (`0..4`) | `DONE` | Saved `results/block5_frozen_interventions.json` & `results/checkpoints/*.pt`; frozen exact-multiset permutation drops `SignedCoalition` `88.7% -> 60.9%` |
