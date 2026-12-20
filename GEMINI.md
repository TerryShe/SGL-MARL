# Project: SGL-MARL (Strategic Heterophily & Signed-Laplacian Graph MARL)

## Pipeline Status

```yaml
stage: paper           # idle | idea-discovery | implementation | training | review | paper
idea: "Strategic Heterophily in Graph MARL: Frustration-Aware Signed Laplacians and Game-Coupled Polarity Distillation"
contract: "idea-stage/docs/research_contract.md"
current_branch: "main"
baseline: "IPPO, MAPPO, MAPPO-ID, QMIX, GCN-MAPPO, GAT-MAPPO, Res-GAT-MAPPO, EgoMinusNbr-MAPPO, FAGCN-MAPPO"
training_status: complete # idle | running | complete | failed
review_score: "7.3 / 10 (ready)"
language: en
active_tasks: []
next: "Ready for GitHub push and CVPR 2026 PDF submission (paper/main.pdf & paper/SGL_MARL_camera_ready.pdf)"
last_updated: "2026-12-19 19:06"
```

## Project Constraints

- **Pure AI/ML Theoretical & Algorithmic Scope**: Focus strictly on foundational **Multi-Agent Reinforcement Learning (MARL) + Graph Neural Networks (GNNs)** theory and methodology; zero domain-specific wrappers (no UAV/wireless/traffic simulation fluff).
- **ARIS Cross-Model Adversarial Assurance**: Executed via Google Antigravity (`google` family) + OpenAI Codex `gpt-6.3-astra` (`openai` family) + Fresh-Context Forensic Verification across Idea Discovery (W1), Experiment Refinement (W1.5), Multi-Round Auto-Review Loop (W2: `3.5 -> 5.0 -> 7.3 / 10 [ready]`), and Paper Writing (W3).
- **Submission Format**: Official **CVPR 2026** English LaTeX author kit (`cvpr.sty`, double-column, strict 8-page main text + references + supplementary proofs, `0.0pt` equation overflow under `\hfuzz=0pt`), compiled cleanly via `tectonic`.
- **Scientific Integrity**: 100% genuine multi-seed (`5` fixed seeds: `0, 1, 2, 3, 4`) PyTorch CUDA runs across 5 vectorized Graph Markov Games (359 verified 5-seed JSON records, 202 verified table entries, 25 saved `.pt` checkpoints).

## Non-Goals

- Domain-engineered UAV/robotics simulator wrappers or heavy external binary dependencies.
- Non-equivariant hacks (e.g., hardcoded agent-index roles) as the primary method—used strictly as diagnostic baselines (`MAPPO-ID`) to demonstrate why permutation-equivariant zero-shot scale transfer ($N = 8 \to 64$) fails under fixed one-hot IDs.

## Compute Budget

- **Local Hardware**: Single NVIDIA GeForce RTX 5060 Ti (16 GB VRAM), PyTorch `2.9.0+cu130` (`D:\anaconda3\envs\torch_env`).
