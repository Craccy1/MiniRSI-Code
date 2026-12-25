"""Plot Figure 2: Main Matched-Budget Results & OOD-Complexity Pareto Frontier."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Songti SC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = "/Users/craccy/Desktop/数据集/minimal_rsi_code"
DATA = json.load(open(os.path.join(BASE, "results/experiment_summary.json"), encoding="utf-8"))
OUT_DIR = os.path.join(BASE, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

# --- Panel A: ID vs OOD-Avg vs OOD-Large ---
labels = ["First-Fit\n(教科书)", "Best-Fit\n(教科书)", "Baseline\nRandom", "SI-Fixed\n(固定U0)", "RSI-Unreg\n(无正则)", "RSI-Reg\n(本文完整)"]
ref = DATA["reference_bin_pack"]
sm = DATA["summary_bin_pack"]

id_vals = [ref["First-Fit"]["evolve"]["score"], ref["Best-Fit"]["evolve"]["score"],
           sm["baseline_random"]["evolve"]["mean"], sm["si_fixed"]["evolve"]["mean"],
           sm["rsi_unreg"]["evolve"]["mean"], sm["rsi_reg"]["evolve"]["mean"]]
id_err = [0, 0, sm["baseline_random"]["evolve"]["std"], sm["si_fixed"]["evolve"]["std"],
          sm["rsi_unreg"]["evolve"]["std"], sm["rsi_reg"]["evolve"]["std"]]

ood_vals = [ref["First-Fit"]["ood_avg"], ref["Best-Fit"]["ood_avg"],
            sm["baseline_random"]["ood_avg"]["mean"], sm["si_fixed"]["ood_avg"]["mean"],
            sm["rsi_unreg"]["ood_avg"]["mean"], sm["rsi_reg"]["ood_avg"]["mean"]]
ood_err = [0, 0, sm["baseline_random"]["ood_avg"]["std"], sm["si_fixed"]["ood_avg"]["std"],
           sm["rsi_unreg"]["ood_avg"]["std"], sm["rsi_reg"]["ood_avg"]["std"]]

lg_vals = [ref["First-Fit"]["ood_large"]["score"], ref["Best-Fit"]["ood_large"]["score"],
           sm["baseline_random"]["ood_large"]["mean"], sm["si_fixed"]["ood_large"]["mean"],
           sm["rsi_unreg"]["ood_large"]["mean"], sm["rsi_reg"]["ood_large"]["mean"]]
lg_err = [0, 0, sm["baseline_random"]["ood_large"]["std"], sm["si_fixed"]["ood_large"]["std"],
          sm["rsi_unreg"]["ood_large"]["std"], sm["rsi_reg"]["ood_large"]["std"]]

x = np.arange(len(labels))
w = 0.26
b1 = ax1.bar(x - w, id_vals, w, yerr=id_err, capsize=2.5, label="进化集 ID (Evolve)", color="#5D6D7E", edgecolor="#222222", lw=0.7)
b2 = ax1.bar(x, ood_vals, w, yerr=ood_err, capsize=2.5, label="留出分布外均分 (OOD-Avg)", color="#2874A6", edgecolor="#222222", lw=0.7)
b3 = ax1.bar(x + w, lg_vals, w, yerr=lg_err, capsize=2.5, label="大规模外推 (OOD-Large, C=150)", color="#1E8449", edgecolor="#222222", lw=0.7)

ax1.axhline(ref["Best-Fit"]["ood_avg"], color="#2874A6", ls="--", lw=1.0, alpha=0.75)
ax1.text(3.7, ref["Best-Fit"]["ood_avg"] - 0.14, f"Best-Fit OOD-Avg ({ref['Best-Fit']['ood_avg']:.2f}%)",
         fontsize=7.6, color="#1B4F72", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))

for bars, errs in ((b1, id_err), (b2, ood_err), (b3, lg_err)):
    for bar, er in zip(bars, errs):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + er + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, rotation=90)

ax1.set_ylim(92.2, 97.6)
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8.0)
ax1.set_ylabel("装箱效率 (% 相对 L1 理论下界)", fontsize=9.0, fontweight="bold")
ax1.set_title("(a) 同预算（360次评估×5种子）ID 与 OOD 泛化性能对比", fontsize=9.8, fontweight="bold", pad=8)
ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CCCCCC")
ax1.grid(axis="y", ls=":", alpha=0.5)

# --- Panel B: OOD-Avg vs AST Complexity Pareto Frontier ---
pts = [
    ("RSI-Reg (本文)", sm["rsi_reg"]["ast_nodes"]["mean"], sm["rsi_reg"]["ood_avg"]["mean"],
     sm["rsi_reg"]["ood_eval_ms"]["mean"], "*", "#1E8449", 210, (132, 93.88)),
    ("Baseline-Random", sm["baseline_random"]["ast_nodes"]["mean"], sm["baseline_random"]["ood_avg"]["mean"],
     sm["baseline_random"]["ood_eval_ms"]["mean"], "o", "#7F8C8D", 85, (148, 93.45)),
    ("SI-Fixed", sm["si_fixed"]["ast_nodes"]["mean"], sm["si_fixed"]["ood_avg"]["mean"],
     sm["si_fixed"]["ood_eval_ms"]["mean"], "s", "#2874A6", 90, (195, 93.62)),
    ("RSI-Unreg (过拟合)", sm["rsi_unreg"]["ast_nodes"]["mean"], sm["rsi_unreg"]["ood_avg"]["mean"],
     sm["rsi_unreg"]["ood_eval_ms"]["mean"], "X", "#C0392B", 110, (218, 93.42)),
]

ax2.fill_between([111.2, 330], 93.30, 93.86, color="#E8F6F3", alpha=0.65, zorder=1)
ax2.text(225, 93.33, "被 RSI-Reg 严格帕累托支配区域\n（更高 AST 复杂度且更低 OOD 泛化分）",
         ha="center", va="bottom", fontsize=7.8, color="#444444", style="italic")

ax2.axhline(ref["Best-Fit"]["ood_avg"], color="#555555", ls="--", lw=1.0, zorder=2)
ax2.text(98, ref["Best-Fit"]["ood_avg"] + 0.015, f"Best-Fit 基准 ({ref['Best-Fit']['ood_avg']:.2f}%)", fontsize=7.6, color="#444444")

for name, nodes, ood, ms, mk, col, sz, (tx, ty) in pts:
    ax2.scatter(nodes, ood, marker=mk, s=sz, color=col, edgecolor="#111111", lw=0.8, zorder=5)
    fw = "bold" if "RSI-Reg" in name or "Unreg" in name else "normal"
    ax2.annotate(f"{name}\n(AST={nodes:.1f}, OOD={ood:.2f}%, {ms:.1f}ms)",
                 xy=(nodes, ood), xytext=(tx, ty), fontsize=7.6, fontweight=fw, color="#111111",
                 arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8), zorder=6)

ax2.set_xlim(92, 332)
ax2.set_ylim(93.30, 93.98)
ax2.set_xlabel("演化所得 Python 代码 AST 节点数（越低越简洁高效）", fontsize=9.0, fontweight="bold")
ax2.set_ylabel("留出分布外综合效率 OOD-Avg (%)", fontsize=9.0, fontweight="bold")
ax2.set_title("(b) OOD 泛化性能—代码复杂度—推理耗时帕累托前沿", fontsize=9.8, fontweight="bold", pad=8)
ax2.grid(ls=":", alpha=0.5)

plt.tight_layout(pad=1.0)
out_path = os.path.join(OUT_DIR, "fig2_minirsi_main_results.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
print("Saved", out_path)
