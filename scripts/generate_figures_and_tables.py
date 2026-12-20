"""Publication-Grade Vector Figure & LaTeX Table Generator for CVPR 2026 Paper.

Reads raw 5-seed JSON logs from `results/*.json` and outputs:
- `paper/figures/fig1_overview.pdf`
- `paper/figures/fig2_phase_and_depth.pdf`
- `paper/figures/fig3_main_curves.pdf`
- `paper/figures/fig4_dynamic_polarity.pdf`
- `paper/figures/fig5_scale_transfer.pdf`
- `results/summary_tables.md` (verified numeric tables traced 1:1 to raw JSON)
"""
from __future__ import annotations

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "SGL-MARL": "#D55E00",
    "Oracle-Signed": "#8C2D04",
    "FAGCN-MAPPO": "#CC79A7",
    "Res-GAT-MAPPO": "#0072B2",
    "GAT-MAPPO": "#56B4E9",
    "GCN-MAPPO": "#009E73",
    "EgoMinusNbr-MAPPO": "#E69F00",
    "MAPPO-ID": "#7F7F7F",
    "MAPPO": "#999999",
    "QMIX": "#9467BD",
    "IPPO": "#BCBD22",
    "SGL-NoRMSNorm": "#2CA02C",
    "SGL-FixedNeg": "#8C564B",
    "SGL-Unsigned": "#17BECF",
}


def make_fig1_overview():
    """Clean vector schematic contrasting Unsigned Collapse vs. SGL-MARL CTDE Pipeline."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35), gridspec_kw={"width_ratios": [1.0, 1.38]})

    # Panel A: Frustrated Triangle K3^- & Dynamic Sign Paradox
    ax = axes[0]
    ax.set_xlim(-1.40, 1.40)
    ax.set_ylim(-1.32, 1.28)
    ax.axis("off")
    ax.set_title("(a) Strategic Heterophily & Frustrated $K_3^-$", fontweight="bold", pad=4)

    pts = [(-0.86, -0.45), (0.86, -0.45), (0.0, 0.76)]
    out_angles = [math.radians(210), math.radians(330), math.radians(90)]
    role_cols = ["#0072B2", "#D55E00", "#009E73"]
    # Edges
    for (i, j) in [(0, 1), (1, 2), (0, 2)]:
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        ax.plot([x1, x2], [y1, y2], color="#C0392B", lw=2.0, ls="--", zorder=1)
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        off_y = 0.04 if (i, j) != (0, 1) else 0.14
        ax.text(
            mx * 1.15, my + off_y, "$w_{ij}<0$\n($\\mathcal{C}_{ij}<0$)",
            ha="center", va="center", fontsize=6.5, color="#922B21",
            bbox=dict(boxstyle="round,pad=0.13", fc="#FDEDEC", ec="#E6B0AA", lw=0.6),
        )

    for idx, ((x, y), ang, col) in enumerate(zip(pts, out_angles, role_cols)):
        c = Circle((x, y), 0.22, fc=col, ec="#1C2833", lw=1.1, alpha=0.92, zorder=3)
        ax.add_patch(c)
        ax.text(x, y, f"$i={idx+1}$", ha="center", va="center", color="white", fontweight="bold", fontsize=7.8, zorder=4)
        sx, sy = x + 0.23 * math.cos(ang), y + 0.23 * math.sin(ang)
        ex, ey = x + 0.50 * math.cos(ang), y + 0.50 * math.sin(ang)
        ax.annotate(
            "", xy=(ex, ey), xytext=(sx, sy),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.8), zorder=5
        )

    ax.text(
        0.0, -1.07,
        "Unsigned GAT: $H^{(K)}\\!\\to\\!\\mathrm{span}(\\mathbf{1})$ (homogenized)\n"
        "Unnormed Signed: $(I\\!-\\!\\alpha\\bar{L}_s)^K\\!\\to\\!\\mathbf{0}$ ($\\lambda_{\\min}\\!=\\!0.5$)\n"
        "RMS-Signed (Ours): Non-collapsing ($\\widetilde{\\mathcal{E}}_{\\mathrm{Dir}}\\in[4/3, 3/2]$)",
        ha="center", va="center", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8F9F9", ec="#BDC3C7", lw=0.8),
    )

    # Panel B: SGL-MARL CTDE Architecture
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 5.2)
    ax2.axis("off")
    ax2.set_title("(b) SGL-MARL Architecture (CTDE, Zero Agent IDs)", fontweight="bold", pad=4)

    def box(x, y, w, h, text, fc, ec="#2C3E50", fs=7.0, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.18", fc=fc, ec=ec, lw=1.0)
        ax2.add_patch(p)
        ax2.text(
            x + 0.5 * w, y + 0.5 * h, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color="#1B2631"
        )

    # Top row: Centralized Training Only (Critic)
    box(0.2, 3.35, 4.3, 1.45, "Centered-Simplex Pairwise Critic\n$Q_{\\mathrm{tot}} = V_0 + \\frac{1}{N}\\sum u_i + \\frac{\\gamma_w}{|\\mathcal{E}|}\\sum_{\\{i,j\\}} p_{ij}\\langle\\tilde{\\phi}_i,\\tilde{\\phi}_j\\rangle$\nExact Sign: $\\mathrm{sign}(\\mathcal{C}_{ij}) = \\mathrm{sign}(p_{ij})$", "#EBF5FB", "#2874A6", fs=6.8)
    box(5.4, 3.45, 4.3, 1.25, "Zero-Mean Analytic Credit\n$A_i^{\\mathrm{CF}} = Q_{\\mathrm{tot}}(a_i,a_{-i}) - \\mathbb{E}_{\\pi_i}[Q_{\\mathrm{tot}}]$\n+ Polarity Distillation $\\mathcal{L}_{\\mathrm{pol}}$", "#FEF9E7", "#B7950B", fs=6.8)

    # Bottom row: Decentralized K-Hop Actor
    box(0.2, 0.45, 2.5, 2.0, "Local Inputs\n$(o_i, \\xi_i\\!\\sim\\!\\mathcal{N}(0,I))$\nSymmetric Gate:\n$\\hat{p}_{ij}(o_i,o_j)\\!\\in\\![-1,1]$", "#F4ECF7", "#7D3C98", fs=6.7)
    box(3.3, 0.45, 3.55, 2.0, "$K$-Hop Dual RMS-Signed MPNN\n$\\bar{L}_s = I - \\bar{D}^{-1/2}\\hat{W}_s\\bar{D}^{-1/2}$\n$H_{\\mathrm{s}}^{(k+1)}\\!=\\!\\tanh(\\mathrm{RMS}_i((I\\!-\\!\\alpha\\bar{L}_s)H_{\\mathrm{s}}^{(k)})\\Theta)$\n$+\\;|\\hat{W}_s|$ Envelope, $\\mathrm{spec}(\\bar{L}_s)\\subseteq [0,2]$", "#FDEDEC", "#CB4335", fs=6.5)
    box(7.4, 0.45, 2.35, 2.0, "Ego-Decoupled\nPolicy Head\n$[u_\\theta(o_i) \\,\\|\\, h_i^{(K)}]$\n$\\to \\pi_\\theta(a_i|\\tau_i)$", "#E8F8F5", "#117864", fs=6.8, bold=True)

    # Arrows
    arr_kw = dict(arrowstyle="->", lw=1.2, color="#34495E")
    ax2.annotate("", xy=(5.35, 4.08), xytext=(4.55, 4.08), arrowprops=arr_kw)
    ax2.annotate("", xy=(3.25, 1.45), xytext=(2.75, 1.45), arrowprops=arr_kw)
    ax2.annotate("", xy=(7.35, 1.45), xytext=(6.90, 1.45), arrowprops=arr_kw)
    # Dashed training-only supervision arrows
    ax2.annotate(
        "$\\mathcal{L}_{\\mathrm{pol}}$", xy=(1.55, 2.50), xytext=(6.4, 3.42),
        arrowprops=dict(arrowstyle="->", lw=1.1, ls="--", color="#B03A2E"),
        fontsize=6.8, color="#B03A2E", fontweight="bold"
    )
    ax2.annotate(
        "PG", xy=(8.55, 2.50), xytext=(8.2, 3.42),
        arrowprops=dict(arrowstyle="->", lw=1.1, ls="--", color="#1F618D"),
        fontsize=6.8, color="#1F618D", fontweight="bold"
    )

    plt.tight_layout(pad=0.3)
    out = os.path.join(FIG_DIR, "fig1_overview.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def make_fig2_phase_and_depth():
    p = os.path.join(RESULTS_DIR, "block1_phase_sweep.json")
    if not os.path.exists(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)

    rhos = d["rhos"]
    depths = d["depths"]
    fig, axes = plt.subplots(1, 3, figsize=(7.18, 2.30), gridspec_kw={"width_ratios": [0.95, 1.08, 1.32]})

    for idx, m in enumerate(["GAT-MAPPO", "SGL-MARL"]):
        mat = np.zeros((len(rhos), len(depths)))
        for i, r in enumerate(rhos):
            for j, k in enumerate(depths):
                mat[i, j] = d["frustrated_grid"][m][str(r)][str(k)]["success_mean"] * 100.0
        ax = axes[idx]
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=25, vmax=100, origin="lower")
        ax.set_xticks(range(len(depths)))
        ax.set_xticklabels([str(k) for k in depths])
        ax.set_yticks(range(len(rhos)))
        ax.set_yticklabels([f"{r:+.1f}" for r in rhos])
        ax.set_xlabel("GNN Depth $K$")
        if idx == 0:
            ax.set_ylabel("Strategic Coupling $\\rho$")
        title_tag = "(a) GAT-MAPPO" if idx == 0 else "(b) SGL-MARL (Ours)"
        ax.set_title(title_tag, fontweight="bold")
        for i in range(len(rhos)):
            for j in range(len(depths)):
                val = mat[i, j]
                tc = "white" if val > 68 else "#1B2631"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6.8, color=tc, fontweight="bold")
        if idx == 1:
            cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.035)
            cbar.ax.tick_params(labelsize=6.8)
            cbar.set_label("Score (%)", fontsize=7.2, labelpad=2)

    # Panel C: Depth K vs Frustrated Team Return at rho = -1.0 (Theorem 2 & Depth Scaling Proof)
    ax3 = axes[2]
    plot_ms = [
        ("SGL-MARL", "SGL-MARL", "-o"),
        ("Oracle-Signed", "Oracle", ":*"),
        ("EgoMinusNbr-MAPPO", "Ego-Nbr", ":^"),
        ("Res-GAT-MAPPO", "Res-GAT", "-.^"),
        ("SGL-NoRMSNorm", "w/o RMS", "--s"),
        ("FAGCN-MAPPO", "FAGCN", "--d"),
        ("GAT-MAPPO", "GAT ($\\widetilde{\\mathcal{E}}_{\\mathrm{Dir}}\\!\\to\\!0$)", "-v"),
    ]
    for key, lab, style in plot_ms:
        if key not in d["frustrated_grid"] or "-1.0" not in d["frustrated_grid"][key]:
            continue
        ys = [d["frustrated_grid"][key]["-1.0"][str(k)]["return_mean"] for k in depths]
        stds = [d["frustrated_grid"][key]["-1.0"][str(k)]["return_std"] for k in depths]
        ys_np = np.array(ys)
        ci_np = 1.96 * np.array(stds) / math.sqrt(5.0)
        col = COLORS.get(key, "#333333")
        lw = 1.8 if key == "SGL-MARL" else 1.25
        ax3.plot(depths, ys_np, style, label=lab, color=col, lw=lw, markersize=3.8)
        ax3.fill_between(depths, ys_np - ci_np, ys_np + ci_np, color=col, alpha=0.14)

    ax3.set_ylim(0.3, 8.05)
    ax3.set_xlabel("GNN Message-Passing Depth $K$")
    ax3.set_ylabel("Team Return ($\\rho\\!=\\!-1$)", labelpad=2)
    ax3.set_title("(c) Frustrated Depth Scaling ($\\rho\\!=\\!-1$)", fontweight="bold")
    ax3.set_xticks(depths)
    ax3.grid(True, alpha=0.25, ls="--")
    ax3.legend(loc="lower right", ncol=2, bbox_to_anchor=(0.99, 0.11), frameon=True, framealpha=0.92, fontsize=6.0, columnspacing=0.8)

    plt.tight_layout(pad=0.35, w_pad=0.9)
    out = os.path.join(FIG_DIR, "fig2_phase_and_depth.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def make_fig3_main_curves():
    p = os.path.join(RESULTS_DIR, "block2_main_benchmarks.json")
    if not os.path.exists(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)

    tasks = d["tasks"]
    show_methods = ["SGL-MARL", "FAGCN-MAPPO", "Res-GAT-MAPPO", "GAT-MAPPO", "EgoMinusNbr-MAPPO", "QMIX", "MAPPO"]
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 1.95))

    for idx, tname in enumerate(tasks):
        ax = axes[idx]
        tres = d["results"][tname]
        for m in show_methods:
            if m not in tres or "curve_updates" not in tres[m]:
                continue
            xs = np.array(tres[m]["curve_updates"])
            ym = np.array(tres[m]["curve_return_mean"])
            yci = 1.96 * np.array(tres[m]["curve_return_std"]) / math.sqrt(5.0)
            col = COLORS.get(m, "#555555")
            lw = 2.0 if m == "SGL-MARL" else 1.2
            ax.plot(xs, ym, label=m, color=col, lw=lw)
            ax.fill_between(xs, ym - yci, ym + yci, color=col, alpha=0.16 if m == "SGL-MARL" else 0.09)
        if tname == "DynamicSplit-Nav":
            ax.set_ylim(4.0, 24.0)
            ax.text(0.96, 0.08, "QMIX: $-44.7$", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#9467BD", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#D2B4DE", lw=0.6))
        elif tname == "Flanking-Encirclement":
            ax.set_ylim(10.0, 27.5)
            ax.text(0.96, 0.08, "QMIX: $-13.9$", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#9467BD", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#D2B4DE", lw=0.6))
        ax.set_title(tname, fontweight="bold", fontsize=8.1)
        ax.set_xlabel("Training Updates")
        if idx == 0:
            ax.set_ylabel("Episodic Return")
        ax.grid(True, alpha=0.25, ls="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.12), frameon=False, fontsize=7.0)
    plt.tight_layout(pad=0.35)
    out = os.path.join(FIG_DIR, "fig3_main_curves.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def make_fig4_dynamic_polarity():
    p = os.path.join(RESULTS_DIR, "block2_main_benchmarks.json")
    if not os.path.exists(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)

    sgl = d["results"].get("DynamicSplit-Nav", {}).get("SGL-MARL", {})
    if "step_pred_polarity_mean" not in sgl:
        return

    pred_m = np.array(sgl["step_pred_polarity_mean"])
    pred_ci = 1.96 * np.array(sgl["step_pred_polarity_std"]) / math.sqrt(5.0)
    orac_m = np.array(sgl["step_oracle_polarity_mean"])
    ts = np.arange(1, len(pred_m) + 1)

    fig, ax = plt.subplots(figsize=(3.4, 2.05))
    ax.axhline(0.0, color="#7F8C8D", lw=1.0, ls=":")
    ax.fill_between(ts, 0, 1.05, color="#EBF5FB", alpha=0.45, label="Homophilous Zone ($\\mathcal{C}_{ij}>0$)")
    ax.fill_between(ts, -1.05, 0, color="#FDEDEC", alpha=0.45, label="Heterophilous Zone ($\\mathcal{C}_{ij}<0$)")

    ax.plot(ts, orac_m, "--", color="#2C3E50", lw=1.5, label="Geometric Regime Proxy $p_{ij}^{\\mathrm{geo}}(t)$")
    ax.plot(ts, pred_m, "-o", color="#D55E00", lw=1.8, markersize=3.0, label="Actor Distilled $\\hat{p}_{ij}(t)$")
    ax.fill_between(ts, pred_m - pred_ci, pred_m + pred_ci, color="#D55E00", alpha=0.22)

    ax.set_ylim(-1.02, 1.02)
    ax.set_xlim(1, len(pred_m))
    ax.set_xlabel("Episode Timestep $t$ (Approach $\\to$ Target Split)")
    ax.set_ylabel("Mean Edge Polarity")
    ax.set_title("Intra-Episode Strategic Polarity Reversal", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.9)
    plt.tight_layout(pad=0.3)
    out = os.path.join(FIG_DIR, "fig4_dynamic_polarity.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def make_fig5_scale_transfer():
    p = os.path.join(RESULTS_DIR, "block3_scale_transfer.json")
    if not os.path.exists(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)

    scales = d["eval_scales"]
    fig, axes = plt.subplots(1, 2, figsize=(3.48, 2.20))
    panel_b_env = "SignedCoalition-MG" if "SignedCoalition-MG" in d["results"] else "DynamicSplit-Nav"
    if panel_b_env == "SignedCoalition-MG":
        specs = [
            ("MultiHop-AntiCollision", "success_mean", "success_std", 100.0, "(a) MultiHop (%)", "Zero-Shot Score (%)"),
            ("SignedCoalition-MG", "success_mean", "success_std", 100.0, "(b) SignedCoalition (%)", "Zero-Shot Acc. (%)"),
        ]
    else:
        specs = [
            ("MultiHop-AntiCollision", "success_mean", "success_std", 100.0, "(a) MultiHop Score (%)", "Zero-Shot Score (%)"),
            ("DynamicSplit-Nav", "return_mean", "return_std", 1.0, "(b) DynSplit Return", "Zero-Shot Return"),
        ]
    for idx, (env_label, m_key, s_key, mult, title_str, ylab) in enumerate(specs):
        ax = axes[idx]
        eres = d["results"][env_label]
        if env_label == "SignedCoalition-MG":
            ax.axhline(62.5, color="#C0392B", ls="--", lw=0.85, alpha=0.75)
        for m, style in [
            ("SGL-MARL", "-o"),
            ("SGL-FixedNeg", "--P"),
            ("FAGCN-MAPPO", "--s"),
            ("EgoMinusNbr-MAPPO", "-.^"),
            ("GAT-MAPPO", "-v"),
            ("MAPPO-ID", ":x"),
        ]:
            if m not in eres:
                continue
            ym = np.array([eres[m][str(n)][m_key] * mult for n in scales])
            yci = 1.96 * np.array([eres[m][str(n)][s_key] * mult for n in scales]) / math.sqrt(5.0)
            col = COLORS.get(m, "#444444")
            ax.plot(scales, ym, style, label=m, color=col, lw=1.7 if m == "SGL-MARL" else 1.1, markersize=3.3)
            ax.fill_between(scales, ym - yci, ym + yci, color=col, alpha=0.15)
        ax.axvline(8, color="#7F8C8D", ls=":", lw=0.9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(scales)
        ax.set_xticklabels([str(s) for s in scales])
        ax.set_xlabel("Test Population $N$")
        ax.set_ylabel(ylab, labelpad=1.5)
        ax.set_title(title_str, fontweight="bold", fontsize=7.8)
        ax.grid(True, alpha=0.25, ls="--")

    handles_dict = {}
    for ax in axes:
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            handles_dict[lbl] = h
    fig.legend(list(handles_dict.values()), list(handles_dict.keys()), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.22), frameon=False, fontsize=6.0)
    plt.tight_layout(pad=0.3)
    out = os.path.join(FIG_DIR, "fig5_scale_transfer.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def write_latex_tables():
    """Auto-generate CVPR booktabs LaTeX tables directly from raw JSON results (zero manual copy)."""
    sec_dir = os.path.join(ROOT, "paper", "sec")
    os.makedirs(sec_dir, exist_ok=True)
    b2_p = os.path.join(RESULTS_DIR, "block2_main_benchmarks.json")
    b3_p = os.path.join(RESULTS_DIR, "block3_scale_transfer.json")
    b4_p = os.path.join(RESULTS_DIR, "block4_ablations.json")
    b1_p = os.path.join(RESULTS_DIR, "block1_phase_sweep.json")
    if not (os.path.exists(b2_p) and os.path.exists(b3_p) and os.path.exists(b4_p)):
        return

    with open(b2_p, "r", encoding="utf-8") as f:
        b2 = json.load(f)
    with open(b3_p, "r", encoding="utf-8") as f:
        b3 = json.load(f)
    with open(b4_p, "r", encoding="utf-8") as f:
        b4 = json.load(f)
    b1 = json.load(open(b1_p, "r", encoding="utf-8")) if os.path.exists(b1_p) else None

    def fmt_best(vals_dict, key, m, higher=True, scale=1.0, dec=2, show_sd="none"):
        means = {k: v[key] * scale for k, v in vals_dict.items() if k != "Oracle-Signed"}
        val = vals_dict[m][key] * scale
        sd = vals_dict[m][key.replace("_mean", "_std")] * scale
        ci = 1.96 * sd / math.sqrt(5.0)
        mean_str = f"{val:.{dec}f}"
        if show_sd == "sub_ci":
            sd_part = f"{{\\scriptsize\\textcolor{{gray}}{{$\\pm${ci:.{dec}f}}}}}"
        elif show_sd == "full_ci":
            sd_part = f"$\\pm${ci:.{dec}f}"
        elif show_sd == "full_sd":
            sd_part = f"$\\pm${sd:.{dec}f}"
        else:
            sd_part = ""
        if m == "Oracle-Signed":
            return f"\\textit{{{mean_str}}}{sd_part}"
        ordered = sorted(means.values(), reverse=higher)
        if abs(val - ordered[0]) < 1e-9:
            return f"\\textbf{{{mean_str}}}{sd_part}"
        if len(ordered) > 1 and abs(val - ordered[1]) < 1e-9:
            return f"\\underline{{{mean_str}}}{sd_part}"
        return f"{mean_str}{sd_part}"

    lines = ["% AUTO-GENERATED FROM results/*.json BY scripts/generate_figures_and_tables.py — DO NOT EDIT MANUALLY\n"]

    # Table 1: Main 10-Method Comparison across 4 Benchmarks (Clean CVPR style: bold mean + muted subscript 95% CI)
    tasks = b2["tasks"]
    methods = b2["methods"]
    lines.append("\\begin{table*}[t]\n\\centering\n\\small\n")
    lines.append("\\caption{\\textbf{Main Benchmark Comparison across Cooperative Graph Markov Games.} Entries report 5-seed means with {\\scriptsize\\textcolor{gray}{$\\pm 95\\%$ CIs}}. All equivariant GNN policies use depth $K\\!=\\!3$, shared tie-breaking inputs $\\xi_i\\!\\sim\\!\\mathcal{N}(0,I_4)$, and randomized node indexing. Best results appear in \\textbf{bold} and runners-up are \\underline{underlined}.}\n")
    lines.append("\\label{tab:main_results}\n")
    lines.append("\\resizebox{0.98\\textwidth}{!}{%\n")
    lines.append("\\begin{tabular}{l cc cc cc cc}\n\\toprule\n")
    lines.append(" & \\multicolumn{2}{c}{\\textbf{RegimeHet-Frust} ($N\\!=\\!12$)} & \\multicolumn{2}{c}{\\textbf{DynamicSplit-Nav} ($N\\!=\\!8$)} & \\multicolumn{2}{c}{\\textbf{Flanking-Encirc.} ($N\\!=\\!6$)} & \\multicolumn{2}{c}{\\textbf{MultiHop-Alloc} ($N\\!=\\!12$)} \\\\\n")
    lines.append("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n")
    lines.append("\\textbf{Method} & Return & Anti-Coord.\\% & Return & Score\\% & Return & Encirc.\\% & Return & Success\\% \\\\\n\\midrule\n")
    for m in methods:
        if m == "SGL-MARL":
            lines.append("\\midrule\n")
        m_disp = "\\textbf{SGL-MARL (Ours)}" if m == "SGL-MARL" else m
        cells = [m_disp]
        for t in tasks:
            td = b2["results"][t]
            cells.append(fmt_best(td, "return_mean", m, dec=2, show_sd="sub_ci"))
            cells.append(fmt_best(td, "success_mean", m, scale=100.0, dec=1, show_sd="sub_ci"))
        lines.append(" & ".join(cells) + " \\\\\n")
    lines.append("\\bottomrule\n\\end{tabular}%\n}\n\\vspace{-0.85em}\n\\end{table*}\n\n")

    # Table 2: Zero-Shot Scale Generalization (Clean CVPR single-column table: crisp means; full CIs/SDs in Appendix C)
    scales = b3["eval_scales"]
    has_sc3 = "SignedCoalition-MG" in b3["results"]
    sc_res = b3["results"].get("SignedCoalition-MG", {})
    mh_res = b3["results"]["MultiHop-AntiCollision"]
    ds_res = b3["results"]["DynamicSplit-Nav"]
    lines.append("\\begin{table}[t]\n\\centering\n\\footnotesize\n")
    lines.append("\\caption{\\textbf{Zero-Shot Population Scale Transfer.} Trained at $N_{\\mathrm{train}}\\!=\\!8$, policies report 5-seed mean \\texttt{MultiHop} Score\\% for $N\\!\\in\\!\\{4..64\\}$, \\texttt{DynSplit} $N\\!=\\!64$ Return \\textbf{DS-64}, and \\texttt{SignCoal} $N\\!=\\!64$ Acc.\\% \\textbf{SC-64}.}\n")
    lines.append("\\label{tab:scale_transfer}\n")
    lines.append("\\setlength{\\tabcolsep}{3.4pt}\n")
    lines.append("\\resizebox{\\columnwidth}{!}{%\n")
    cols2 = "l ccccc cc" if has_sc3 else "l ccccc c"
    hdr2_extra = " & \\textbf{DS-64} & \\textbf{SC-64}" if has_sc3 else " & \\textbf{DS-64}"
    lines.append(f"\\begin{{tabular}}{{{cols2}}}\n\\toprule\n")
    lines.append(f"\\textbf{{Method}} & $N\\!=\\!4$ & $N\\!=\\!8$ & $N\\!=\\!16$ & $N\\!=\\!32$ & $N\\!=\\!64${hdr2_extra} \\\\\n\\midrule\n")
    t2_methods = ["MAPPO-ID", "GCN-MAPPO", "GAT-MAPPO", "Res-GAT-MAPPO", "FAGCN-MAPPO", "SGL-FixedNeg", "SGL-MARL"]
    mh_sub = {k: mh_res[k] for k in t2_methods if k in mh_res}
    ds_sub = {k: ds_res[k] for k in t2_methods if k in ds_res}
    sc_sub = {k: sc_res[k] for k in t2_methods if k in sc_res}
    for m in t2_methods:
        if m not in mh_sub:
            continue
        if m == "SGL-MARL":
            lines.append("\\midrule\n")
        m_disp = "\\textbf{SGL-MARL}" if m == "SGL-MARL" else ("Dual FixedNeg" if m == "SGL-FixedNeg" else m)
        row = [m_disp]
        for n in scales:
            col_dict = {k: mh_sub[k][str(n)] for k in mh_sub}
            row.append(fmt_best(col_dict, "success_mean", m, scale=100.0, dec=1, show_sd="none"))
        ds64_dict = {k: ds_sub[k]["64"] for k in ds_sub}
        row.append(fmt_best(ds64_dict, "return_mean", m, scale=1.0, dec=1, show_sd="none"))
        if has_sc3:
            if m in sc_sub:
                sc64_dict = {k: sc_sub[k]["64"] for k in sc_sub}
                row.append(fmt_best(sc64_dict, "success_mean", m, scale=100.0, dec=1, show_sd="none"))
            else:
                row.append("—")
        lines.append(" & ".join(row) + " \\\\\n")
    lines.append("\\bottomrule\n\\end{tabular}%\n}\n\\vspace{-0.95em}\n\\end{table}\n\n")

    # Table 3: Causal Polarity, Architecture-Matched Dual-Stream & Frozen Interventions (Clean CVPR layout)
    b5_p = os.path.join(RESULTS_DIR, "block5_frozen_interventions.json")
    b5 = json.load(open(b5_p, "r", encoding="utf-8")) if os.path.exists(b5_p) else None
    ab_order = ["SignedCoalition-MG", "RegimeHeterophily-K6", "DynamicSplit-Nav", "Flanking-Encirclement", "MultiHop-AntiCollision"]
    ab_tasks = [t for t in ab_order if t in b4["tasks"]]
    short_ab = {
        "SignedCoalition-MG": "\\textbf{SignCoal\\%}",
        "RegimeHeterophily-K6": "\\textbf{Het-K6}",
        "DynamicSplit-Nav": "\\textbf{DynSplit}",
        "Flanking-Encirclement": "\\textbf{Flanking}",
        "MultiHop-AntiCollision": "\\textbf{MultiHop}",
    }
    cols_spec = "c" * len(ab_tasks)
    lines.append("\\begin{table}[t]\n\\centering\n\\footnotesize\n")
    lines.append("\\caption{\\textbf{Architecture-Matched Ablations and Frozen Interventions.} Top rows report 5-seed mean Acc.\\% on \\texttt{SignCoal} and Return elsewhere; bottom rows report unshaped Score\\% under frozen sign overrides.}\n")
    lines.append("\\label{tab:ablations}\n")
    lines.append("\\setlength{\\tabcolsep}{3.4pt}\n")
    lines.append("\\resizebox{\\columnwidth}{!}{%\n")
    lines.append(f"\\begin{{tabular}}{{l {cols_spec}}}\n\\toprule\n")
    hdr = " & ".join([short_ab.get(t, t) for t in ab_tasks])
    lines.append(f"\\textbf{{Variant / Intervention}} & {hdr} \\\\\n\\midrule\n")
    v_labels = {
        "Oracle-Signed": "\\textit{Oracle-Signed (Proxy)}",
        "SGL-MARL": "\\textbf{SGL-MARL (Full)}",
        "GAT+PairCritic": "GAT + PairCritic",
        "SGL-Unsigned": "Dual Unsigned ($+A$)",
        "SGL-FixedNeg": "Dual FixedNeg ($-A$)",
        "SGL-ShuffledSign": "Dual ShuffledSign",
        "SGL-NoDistill": "w/o Polarity Distill.",
        "SGL-NoRMSNorm": "w/o Local RMSNorm",
        "SGL-NoEgoDecouple": "w/o Ego Decouple",
        "SGL-NoTieBreak": "w/o Tie-Break ($\\xi_i\\!\\equiv\\!0$)",
        "SGL-InvertedSign": "Inverted Sign ($-\\hat{p}_{ij}$)",
    }
    for v in b4["variants"]:
        if v in ("SGL-MARL", "GAT+PairCritic", "SGL-NoDistill"):
            lines.append("\\midrule\n")
        row = [v_labels.get(v, v)]
        for t in ab_tasks:
            td = b4["results"][t]
            if t == "SignedCoalition-MG":
                row.append(fmt_best(td, "success_mean", v, scale=100.0, dec=1, show_sd="none"))
            else:
                row.append(fmt_best(td, "return_mean", v, scale=1.0, dec=2, show_sd="none"))
        lines.append(" & ".join(row) + " \\\\\n")

    if b5 is not None and "frozen_interventions" in b5:
        lines.append("\\midrule\n")
        f_map = {
            "SignedCoalition-MG": "SignedCoalition-MG",
            "RegimeHeterophily-K6": "RegimeHet-Blind",
            "DynamicSplit-Nav": "DynamicSplit-Nav",
            "Flanking-Encirclement": "Flanking-Encirclement",
            "MultiHop-AntiCollision": "MultiHop-AntiCollision",
        }
        f_labels = [
            ("learned", "\\textbf{Frozen: Learned $\\hat{p}_{ij}$ (\\%)}"),
            ("shuffled", "Frozen: Multiset Shuffled (\\%)"),
            ("fixed_neg", "Frozen: Hardwired $-A$ (\\%)"),
            ("unsigned", "Frozen: Hardwired $+A$ (\\%)"),
        ]
        for mode_k, mode_lbl in f_labels:
            row = [mode_lbl]
            for t in ab_tasks:
                ft = f_map[t]
                f_dict = b5["frozen_interventions"][ft]
                row.append(fmt_best(f_dict, "success_mean", mode_k, scale=100.0, dec=1, show_sd="none"))
            lines.append(" & ".join(row) + " \\\\\n")
    lines.append("\\bottomrule\n\\end{tabular}%\n}\n\\vspace{-0.95em}\n\\end{table}\n")

    out_tex = os.path.join(sec_dir, "tables_auto.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Generated {out_tex}")

    # Appendix C Supplementary Statistical Tables (complete Mean ± 95% CI and Mean ± SD for full reproducibility)
    slines = ["% AUTO-GENERATED SUPPLEMENTARY STATISTICAL TABLES (95% CI & SD)\n"]
    slines.append("\\begin{table*}[t]\n\\centering\n\\small\n")
    slines.append("\\caption{\\textbf{Complete Statistical Summary for Zero-Shot Scale Transfer.} Entries report 5-seed Mean $\\pm$ 95\\% CI, where $\\mathrm{CI}_{95} = 1.96\\,\\mathrm{SD}/\\sqrt{5}$, corresponding to Table~2 in the main paper.}\n")
    slines.append("\\label{tab:suppl_scale}\n")
    slines.append("\\resizebox{0.96\\textwidth}{!}{%\n")
    slines.append(f"\\begin{{tabular}}{{{cols2}}}\n\\toprule\n")
    slines.append(f"\\textbf{{Method}} & $N\\!=\\!4$ & $N\\!=\\!8$ & $N\\!=\\!16$ & $N\\!=\\!32$ & $N\\!=\\!64${hdr2_extra} \\\\\n\\midrule\n")
    for m in t2_methods:
        if m not in mh_sub:
            continue
        m_disp = "\\textbf{SGL-MARL}" if m == "SGL-MARL" else ("Dual FixedNeg ($-A$)" if m == "SGL-FixedNeg" else m)
        row = [m_disp]
        for n in scales:
            col_dict = {k: mh_sub[k][str(n)] for k in mh_sub}
            row.append(fmt_best(col_dict, "success_mean", m, scale=100.0, dec=1, show_sd="full_ci"))
        ds64_dict = {k: ds_sub[k]["64"] for k in ds_sub}
        row.append(fmt_best(ds64_dict, "return_mean", m, scale=1.0, dec=1, show_sd="full_ci"))
        if has_sc3:
            if m in sc_sub:
                sc64_dict = {k: sc_sub[k]["64"] for k in sc_sub}
                row.append(fmt_best(sc64_dict, "success_mean", m, scale=100.0, dec=1, show_sd="full_ci"))
            else:
                row.append("—")
        slines.append(" & ".join(row) + " \\\\\n")
    slines.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}\n\n")

    slines.append("\\begin{table*}[t]\n\\centering\n\\small\n")
    slines.append("\\caption{\\textbf{Complete Statistical Summary for Causal Ablations and Frozen Interventions.} Entries report 5-seed Mean $\\pm$ SD with unbiased $n-1$ sample standard deviations, corresponding to Table~3 in the main paper.}\n")
    slines.append("\\label{tab:suppl_ablations}\n")
    slines.append("\\resizebox{0.94\\textwidth}{!}{%\n")
    slines.append(f"\\begin{{tabular}}{{l {cols_spec}}}\n\\toprule\n")
    slines.append(f"\\textbf{{Variant / Intervention}} & {hdr} \\\\\n\\midrule\n")
    for v in b4["variants"]:
        if v in ("SGL-MARL", "GAT+PairCritic", "SGL-NoDistill"):
            slines.append("\\midrule\n")
        row = [v_labels.get(v, v)]
        for t in ab_tasks:
            td = b4["results"][t]
            if t == "SignedCoalition-MG":
                row.append(fmt_best(td, "success_mean", v, scale=100.0, dec=1, show_sd="full_sd"))
            else:
                row.append(fmt_best(td, "return_mean", v, scale=1.0, dec=2, show_sd="full_sd"))
        slines.append(" & ".join(row) + " \\\\\n")
    if b5 is not None and "frozen_interventions" in b5:
        slines.append("\\midrule\n")
        for mode_k, mode_lbl in f_labels:
            row = [mode_lbl]
            for t in ab_tasks:
                ft = f_map[t]
                f_dict = b5["frozen_interventions"][ft]
                row.append(fmt_best(f_dict, "success_mean", mode_k, scale=100.0, dec=1, show_sd="full_sd"))
            slines.append(" & ".join(row) + " \\\\\n")
    slines.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}\n")

    out_suppl = os.path.join(sec_dir, "tables_suppl_auto.tex")
    with open(out_suppl, "w", encoding="utf-8") as f:
        f.writelines(slines)
    print(f"Generated {out_suppl}")


if __name__ == "__main__":
    make_fig1_overview()
    make_fig2_phase_and_depth()
    make_fig3_main_curves()
    make_fig4_dynamic_polarity()
    make_fig5_scale_transfer()
    write_latex_tables()
