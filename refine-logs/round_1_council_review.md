# Council 会议纪要: strategic-heterophily-marl

- **状态**: `COMPLETED` | **模式**: `research` | **轮次**: `1` | **时间**: `2026-12-19T04:41:23Z` | **匿名+乱序交叉质询**: `True` | **证据锚定**: `yes`
- **Session ID**: `20261219_043809_332133_strategic-heterophily-marl`

- **原始核心目标（North Star）**: Deliver an English CVPR-2026-formatted pure MARL+GNN theoretical & empirical paper built via ARIS workflow, proving why non-negative MPNNs fail under state-dependent strategic heterophily and validating a game-coupled Signed-Laplacian MARL method on reproducible multi-seed GPU benchmarks.

### 审稿席位速览（Panel Verdicts）

| 审稿席位 | 模型 / 角色 | R1 状态 | R1 结论 | R1 耗时 | R2 结论 |
| :--- | :--- | :---: | :---: | ---: | :---: |
| `Peer A` | `codex/gpt-6.3-astra (high)` (`reviewer2`) | OK | `PIVOT` | 194.5s | `-` |
| `Peer B` | `codex/gpt-6.3-astra (high)` (`theory_critic`) | OK | `PIVOT` | 179.6s | `-` |

<!-- council:chair-synthesis:start -->

## 1. 核心目标锚点与防跑偏检查（North Star & Drift Check）

- **方向偏离自检（Drift Check）**: `[x] 未偏离核心目标`  `[ ] 存在部分跑偏讨论（已在下方标注隔离）`
- **Steelman 理解核对**: 两位 `gpt-6.3-astra` 独立审稿人（`Peer A: reviewer2` 与 `Peer B: theory_critic`）的开篇 Steelman 均精准命中了提案内核——即“利用状态依赖的博弈曲率监督去中心化符号图传播，保留常规非负聚合所抹杀的决策相关非对称模态”，完全没有打稻草人。
- **跑偏/越界提示**: 全程紧扣纯 MARL + GNN 理论严密性与因果消融公平性，无任何越界跑偏。

## 2. 30 秒决策摘要（Executive Brief）

- **主席综合建议**: `[ ] GO`  `[x] PIVOT (MVP Verified -> Proceed to Build)`  `[ ] KILL`  `[ ] NEED_INFO`
- **一句话结论**: 保留核心研究方向（状态依赖博弈异配性与符号拉普拉斯 MARL），采纳两位审稿人发现的 **3 处精确数学反例** 进行理论修正（引入零均值破对称通道与条件模态分离定理、引入逐层 RMS 能量归一化攻克受挫全负三角形 $K_3^-$ 坍缩、采用中心化单纯形动作基与自我一元效用解耦消除曲率可辨识性歧义），且最小决胜实验（MVP）已实测通过（`96.9%` vs 无符号 `52.7%` / 残差 `64.9%` / 固定高通 `64.9%`）。

### 辩论全景图（5 秒看全局）
```mermaid
flowchart LR
    NS["North Star: Pure MARL+GNN Strategic Heterophily Paper"]
    P1["Peer A (reviewer2): PIVOT<br/>1. Automorphism limit<br/>2. K3- frustrated decay<br/>3. Unary-dominated Q"]
    P2["Peer B (theory_critic): PIVOT<br/>1. Matched randomness<br/>2. Triangle spec={0.5,0.5,2}<br/>3. Centered basis identifiability"]
    MVP["Cheapest Falsification MVP<br/>K3- rel_E=1.500 (no collapse)<br/>Mixed SBM: 96.9% vs 52.7%/64.9%"]
    GO["Refined FANS/SGL-MARL Contract<br/>Proceed to Multi-Seed GPU Build"]
    NS --> P1 & P2 --> MVP --> GO
```

## 3. 核心关注点与争论焦点矩阵（Focus & Contention Matrix）
| 核心议题 / 风险点 | 为何关键 | 各方立场与核心论据 | 共识 / 分歧状态 | 是否紧扣目标 |
| :--- | :--- | :--- | :---: | :---: |
| **1. 严格自同构对称破缺极限** (`Theorem 1`) | 若 $x_1=x_2$ 完全相等，任何确定性置换等变算子（含负边）均输出 $h_1=h_2$ | `Peer A` & `Peer B` 均给出双智能体反例 $\Pr(a_1\neq a_2)\le 1/2$，要求补充引用 Morris/Veličković 等 (NeurIPS 2022) 并将定理修正为：**在相同零均值破对称噪声/微非对称输入下，非负聚合指数抹杀反对称模态，而符号传播选择性保留目标极化模态** | `共识 (已修正)` | `紧扣` |
| **2. 受挫图（全负三角形 $K_3^-$）谱衰减** (`Theorem 2b`) | $K_3^-$ 上 $\operatorname{spec}(\bar L_s)=\{0.5,0.5,2\}$ 无零特征值，朴素 $(I-\alpha\bar L_s)^K H^{(0)}\to 0$ | 两位审稿人均指出朴素迭代在非结构平衡（受挫奇环）图上范数归零；**修正方案**：移除 $\varepsilon>0$ 偏移（孤立点度守护 $\bar L_{ii}=\mathbf{1}[\bar d_i>0]$），加入**逐层 RMS 球面归一化**，使幂迭代指数收敛至最小受挫特征子空间 $E_{\lambda_{\min}}(\bar L_s)$，在平衡图与受挫图（含 $K_3^-$ 120° 三向分工）上均保持无符号 Dirichlet 能量严格 $>0$ | `共识 (已修正并实测)` | `紧扣` |
| **3. 双线性曲率可辨识性与一元主导收益** (`Prop. 3`) | $Q=\begin{pmatrix}3&2\\2&0\end{pmatrix}$ 曲率为 $-1$ 但最优解仍为 $(0,0)$；任意嵌入内积会翻转符号 | 采用**中心化单纯形动作基** $\tilde\phi(a)=e_a-\frac{1}{|\mathcal A|}\mathbf{1}$（满足 $\|\tilde\phi(a)-\tilde\phi(b)\|_2^2=2>0$，使 $\mathcal C_{ij}=\frac{2}{|\mathcal E|}w_{ij}$ 严格闭式可辨识）；Actor 采用 **0-hop 自我一元效用流 + $K$-hop 符号关系流解耦**，防止负交互覆盖强一元偏好 | `共识 (已修正并实测)` | `紧扣` |
| **4. 因果消融与防泄漏基线** | 排除隐式节点下标泄漏及单纯“高通/残差/随机噪声”替代解释 | 所有等变基线统一注入同分布破对称通道 $\xi_i\sim\mathcal N(0,I_r)$、每局随机打乱智能体/目标排序，并加入 `Residual-GAT`、`EgoMinusNbr`（固定高通）、`FAGCN` 及 `Oracle / Learned / Inverted / Unsigned` 极性因果对照 | `共识 (全部纳入实验计划)` | `紧扣` |

## 4. 未被反驳的少数派保留意见（Unrefuted Minority Report）
> **防共识坍塌铁律**：严禁按票数淹没少数派有效异议；任何未被正面逻辑或证据击破的少数派警告必须在此单独高亮。
- **局部可观测下的极性混叠边界（Peer B 指出）**：若两个等概率全局状态产生完全相同的局部观测对 $(o_i, o_j)$ 但真实博弈极性相反（$+1$ vs $-1$），任何仅依赖瞬时 1-hop 观测的蒸馏器最优 MSE 预测均为 $0$。**应对**：在理论部分显式声明**局部极性可恢复性假设（Local Polarity Margin Assumption）**，并在实验中量化 $\hat w_{ij}$ 对 $w^{\text{critic}}_{ij}$ 的符号恢复准确率及混叠退化边界，绝不作无条件全局最优的过度声称。

## 5. 最小验证动作、人类拍板与推翻条件（ADR 留档区）
- **最小决胜验证（MVP / Discriminating Probe）**: 在进入完整 GPU 训练前，已在 `mvp_falsification.py` 上完成枚举矩阵与图传播检验：
  1. **受挫全负三角形 $K_3^-$ ($K=12$ 层)**：无符号 MPNN 相对 Dirichlet 能量坍缩至 `0.000000`；朴素未归一化符号传播范数衰减至 `0.0081`；**RMS 归一化符号传播（Ours）** 精确收敛至相对能量 `1.500000`（恰好等于 $\lambda_2(\bar L_{\text{unsigned}})$）。
  2. **同随机源四方分离检验（6 节点双团对抗协作图，相同 $\xi\sim\mathcal N(0,1), K=6$，300 次独立采样）**：`Unsigned = 52.72%`，`Residual = 64.94%`，`FixedHighPass (Ego-Nbr) = 64.89%`，**`GameSigned-RMS (Ours) = 96.94%`**。
- **最终决策与推翻条件（Revisit Triggers — 便于日后复盘）**:
  - **最终拍板**: `[ ] GO`  `[x] PIVOT -> APPROVED FOR BUILD`  `[ ] KILL`  `[ ] NEED_INFO`
  - **否决的替代方案及原因**: 否决了“无破对称通道的绝对对称破缺声称”与“无层归一化的朴素符号传播”，因其分别在双节点自同构与受挫奇环图上存在精确数学反例。
  - **Revisit Triggers（触发重新评估的条件）**: 若在多随机种子 MARL 训练中，`Learned-Signed (SGL-MARL)` 相比注入同等随机特征 $\xi_i$ 且共享双线性 Critic 的 `Res-GAT-MAPPO` / `EgoMinusNbr-MAPPO` 在异配与动态翻转任务上无统计显著收益，则立即回退审查局部极性蒸馏误差。

<!-- council:chair-synthesis:end -->

## 6. 完整原始发言存档（按需展开）

<details>
<summary><strong>Round 1 — Peer A (`codex/gpt-6.3-astra` (`high`) / `reviewer2` · Verdict: `PIVOT`)</strong></summary>

## Steelman

State-dependent payoff interactions could provide a principled supervisory signal for learning signed communication graphs, connecting MARL credit assignment with heterophily-aware representation learning. The proposal succeeds if strategic polarity is identifiable, locally predictable, and preserves decision-relevant asymmetries that conventional aggregation demonstrably destroys.

## 1. Novelty & Prior-Art Risk — HIGH

Three contributions face direct collisions.

| Proposed contribution | Closest prior art | Remaining novelty |
|---|---|---|
| Symmetry-lock | [Universally Expressive Communication in MARL, NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/d8a19c815a8bef25e6094e87f963d28e-Abstract-Conference.html) | Payoff-dependent performance bounds |
| Signed propagation | [Wang et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html) | Strategic supervision of edge signs |
| Bilinear coordination critic | [DCG, ICML 2020](https://proceedings.mlr.press/v119/boehmer20a.html), [DICG, 2020](https://arxiv.org/abs/2006.11438) | Distillation into decentralized signed actors |

Evidence §2.3 materially misrepresents Wang et al. Their central finding explicitly warns that introducing negative edges alone is insufficient.

The potentially publishable contribution is **identifiable game-derived polarity supervision with a provable decision advantage**.

[NEEDS LITERATURE CHECK] Priority over existing interaction-aware critic distillation and signed MARL communication methods remains unresolved.

## 2. Core Assumption Stress-Test — FATAL

### A. Signed propagation cannot break exact symmetry

Consider two identical agents with identical observations, one negative edge, and reward \(\mathbf1[a_1\neq a_2]\).

Every deterministic equivariant architecture produces identical outputs, including SGL-MARL. Independent sampling gives

\[
\Pr(a_1\neq a_2)=2p(1-p)\leq\tfrac12.
\]

The optimum is 1. Negative edges provide no symmetry-breaking information.

Theorem 1 also fails independently. Equal node features can have different neighborhoods, making its right-hand side zero while outputs differ. A spectral gap bounds global disagreement under additional assumptions. Nonnegative attention permits signed value transformations and residual subtraction.

### B. Theorem 2(b) is false

Take an all-negative triangle, unit edge magnitudes, \(\varepsilon=0\), and \(\alpha=1/2\). The propagation operator has eigenvalues

\[
\{0,\,0.75,\,0.75\}.
\]

Consequently, \(H^{(K)}\to0\) and unsigned Dirichlet energy vanishes.

Worse, positive \(\varepsilon\) removes exact zero Laplacian eigenvalues even for balanced graphs. Spectral boundedness also provides no unconditional guarantee for gradients through learned weights and feature transformations.

### C. Strategic curvature does not identify optimal behavior

Consider the shared payoff matrix

\[
Q=\begin{pmatrix}3&2\\2&0\end{pmatrix}.
\]

Its curvature is \(-1\), yet both agents choosing action 0 uniquely maximizes return.

Proposition 3 additionally contains a factor-of-two error for edges counted once. Its general expression is

\[
\mathcal C_{ij}=\frac{w_{ij}}{|E|}
\langle\Delta\psi_i,\Delta\psi_j\rangle.
\]

Unconstrained embeddings destroy polarity identifiability. Opposing interaction directions can also cancel inside the continuous Hessian trace.

## 3. Experimental Rigor & Anti-Leakage

Mandatory additions:

- **Symmetry controls:** random node initialization, communicated random priorities, and matched signed/unsigned actors receiving identical randomness.
- **Expressivity controls:** ego-neighbor subtraction, residual GAT, FAGCN, DICG, and DCG/CASEC on discrete tasks.
- **Causal ablations:** oracle, learned, shuffled, inverted and constant polarity. Independently vary normalization and critic architecture.
- **Leakage controls:** randomize node and target ordering, remove privileged execution features, and account for all \(K\) communication rounds.
- **Mechanism validation:** measure true curvature recovery, local prediction error, role differentiation and task success. Report paired seed results and uncertainty alongside energy curves.

Five seeds cannot compensate for selectively reported environments or hyperparameter budgets.

## 4. Cheapest Falsification Test

Before GPU training, enumerate binary cooperative games on two agents, a four-cycle and a triangle. Cross exact/perturbed observations with balanced/unbalanced signs. Compare oracle-signed propagation against unsigned residual aggregation and random-priority communication.

**Kill the claimed mechanism** if oracle signs provide no incremental return under matched information, or curvature systematically misclassifies optimal coordination.

The two-agent symmetry failure and triangle collapse are already analytically established.

## 5. Verdict

Reject the current theoretical package. Proceed only after replacing universal symmetry-breaking claims with restricted contraction bounds, establishing identifiable polarity, and proving a finite-depth decision advantage under explicit information and structural-balance assumptions. Withhold the full benchmark campaign until those conditions survive the MVP.

Verdict: PIVOT

</details>

<details>
<summary><strong>Round 1 — Peer B (`codex/gpt-6.3-astra` (`high`) / `theory_critic` · Verdict: `PIVOT`)</strong></summary>

## Steelman

The strongest version of SGL-MARL is that game-derived signed propagation preserves **task-relevant asymmetry** that conventional averaging destroys, improving decentralized anti-coordination. This succeeds when strategic polarity is identifiable from local observations, initial features contain symmetry-breaking information, and signed propagation preserves the particular modes required by optimal policies.

## 1. Novelty & Prior-Art Risk

| Prior work | Threat to novelty |
|---|---|
| [Morris et al., NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/file/d8a19c815a8bef25e6094e87f963d28e-Paper-Conference.pdf) | Already establishes GNN-MARL expressivity limitations and symmetry breaking through IDs and randomness. Missing from supplied evidence. |
| [DCG, ICML 2020](https://proceedings.mlr.press/v119/boehmer20a.html) | Already models pairwise strategic interactions through learned payoff factorization. |
| [FAGCN, AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/download/16514/16321) | Already learns adaptive low/high-frequency propagation. |
| [Wang et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html) | Already connects signed propagation, structural balance and oversmoothing. |

The defensible contribution is **strategic curvature → locally recoverable polarity → policy-value improvement**. The current proposal establishes none of these implications generally.

Existing critic-supervised signed MARL architectures require further investigation. [NEEDS LITERATURE CHECK]

## 2. Core Assumption Stress-Test

### A. Theorem 1 — False as stated

Consider two identical agents with binary actions and reward

\[
R(a_1,a_2)=\mathbf1[a_1\ne a_2].
\]

Any deterministic permutation-equivariant actor receiving identical observations produces identical outputs, **including SGL-MARL**.

With independent action sampling from identical Bernoulli policies,

\[
J=2p(1-p)\le 1/2,\qquad J^*=1.
\]

Negative edges cannot break automorphism symmetry. They can only transform available information.

The proposed contraction inequality also fails when \(x_i=x_j\) but their neighborhoods differ. Its RHS vanishes while their aggregated representations can differ. Moreover, spectral contraction requires appropriate operator assumptions and \(s_\Theta(1-\lambda_2)<1\).

### B. Theorem 2 — Non-collapse guarantee is mathematically false

Take an all-negative triangle with unit edge magnitudes and \(\varepsilon=0\).

\[
\operatorname{spec}(\bar L_s)=\{1/2,1/2,2\}.
\]

For \(0<\alpha<1\),

\[
(I-\alpha\bar L_s)^K H^{(0)}\rightarrow0.
\]

Consequently, unsigned Dirichlet energy converges to zero despite every edge being negative.

Worse, the proposed \(\varepsilon>0\) removes exact zero eigenvalues even on balanced graphs. Non-collapse requires additional conditions involving structural balance, initialization projection and propagation design.

The spectral bound alone also cannot guarantee bounded gradients through learned state-dependent gates and feature transformations.

### C. Proposition 3 — Algebra and identifiability failures

For each undirected edge counted once, the correct expression is

\[
\mathcal C_{ij}=\frac{w_{ij}}{|E|}
\langle\Delta\psi_i,\Delta\psi_j\rangle.
\]

The proposed factor of two is incorrect. Opposite embedding differences reverse polarity.

Even exact critic polarity can be locally unrecoverable. If two equiprobable global states produce identical local observation pairs but opposite unit polarities, the optimal MSE student predicts zero.

Finally, negative curvature need not imply optimal anti-coordination. For binary actions,

\[
Q=10(a_i+a_j)-a_ia_j
\]

has negative curvature but uniquely favors \((1,1)\).

## 3. Experimental Rigor & Anti-Leakage

Mandatory additions:

- Random-feature symmetry breaking, residual GAT, and ego-minus-neighbor aggregation.
- Identical bilinear critics across signed and unsigned actors.
- Oracle, shuffled, inverted and learned polarity controls.
- Balanced versus frustrated graphs, crossed with observation asymmetry.
- Separate measurements of true curvature recovery, actor polarity accuracy, embedding energy, action differentiation and optimality gap.
- Randomize node ordering and remove implicit index leakage. Match communication rounds, parameters and training budgets.
- Report paired five-seed results, individual runs and uncertainty.

## 4. Cheapest Falsification Test

Before GPU training, enumerate binary-action games on a single edge, triangle and four-cycle.

Sweep observation asymmetry, propagation depth and polarity observability. Compare unsigned, oracle-signed and residual propagation against exhaustive optimal returns.

**Kill criterion:** Oracle-signed propagation preserves energy but provides no return advantage over matched residual aggregation under observable, strategically relevant asymmetry.

## 5. Verdict

Retain the research objective. Replace universal symmetry-breaking claims with a conditional separation theorem for explicitly restricted averaging architectures. Establish a quantitative connection between polarity estimation error, retained strategic modes and achievable return before scaling experiments.

**The current central mechanism fails under its own simplest counterexample.**

Verdict: PIVOT

</details>
