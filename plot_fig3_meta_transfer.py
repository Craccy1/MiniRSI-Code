"""Plot Figure 3: Level-2 Meta-Harness Self-Evolution & Cross-Domain Transfer."""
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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

# --- Panel A: Meta-Harness Operator Weight Evolution (Seed 42 accepted gens) ---
mh_acc = [m for m in DATA["raw_runs_bin_pack"]["rsi_reg"][0]["meta_history"] if m.get("accepted") and "meta" in m]
gens = [f"U_{m['meta_gen']}\n(eval={m['eval_step']})" for m in mh_acc]
ops_show = [
    ("add_term", "项增量 (add_term)", "#2874A6", "o"),
    ("diag_branch", "诊断分支 (diag_branch)", "#1E8449", "s"),
    ("tune_const", "常数微调 (tune_const)", "#7D3C98", "^"),
    ("prune_simplify", "L1 剪枝 (prune_simplify)", "#D68910", "D"),
    ("raw_band_branch", "窄带过拟合分支 (raw_band)", "#C0392B", "X"),
]

gx = np.arange(len(gens))
for key, label, col, mk in ops_show:
    ys = [m["meta"]["op_weights"][key] for m in mh_acc]
    lw = 2.4 if key in ("raw_band_branch", "add_term", "diag_branch") else 1.6
    ls = "--" if key == "raw_band_branch" else "-"
    ax1.plot(gx, ys, marker=mk, color=col, lw=lw, ls=ls, markersize=6.5, label=label)
    ax1.text(gx[-1] + 0.05, ys[-1], f"{ys[-1]:.3f}", fontsize=7.6, color=col, va="center", fontweight="bold")

ax1.annotate("过拟合算子权重自主压低 9.1×\n(0.150 → 0.016)",
             xy=(gx[-1], mh_acc[-1]["meta"]["op_weights"]["raw_band_branch"]),
             xytext=(1.02, 0.082), fontsize=7.8, color="#922B21", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.0))

ax1.set_xlim(-0.18, len(gens) - 0.52)
ax1.set_ylim(0.0, 0.31)
ax1.set_xticks(gx)
ax1.set_xticklabels(gens, fontsize=8.4)
ax1.set_ylabel("元改进器算子调度概率", fontsize=9.0, fontweight="bold")
ax1.set_title("(a) Level-2 元源码 U_t 算子调度权重跨代自演化（Seed 42）", fontsize=9.6, fontweight="bold", pad=8)
ax1.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CCCCCC")
ax1.grid(ls=":", alpha=0.5)

# --- Panel B: Cross-Domain Zero-Shot Transfer (Bin Packing U_T* -> Load Balancing) ---
tr = DATA["summary_transfer"]
ref_lb = DATA["reference_load_balance"]["Greedy-Min-Load"]

cats = ["Greedy-Min-Load\n(教科书基线)", "SI-Fixed (U0)\n(固定基线)", "Transferred U_T*\n(装箱元算子零样本迁移)"]
ood_scores = [ref_lb["ood_transfer"], tr["si_fixed_u0"]["ood_transfer"]["mean"], tr["transferred_u_star"]["ood_transfer"]["mean"]]
ood_errs = [0.0, tr["si_fixed_u0"]["ood_transfer"]["std"], tr["transferred_u_star"]["ood_transfer"]["std"]]
ast_nodes = [18.0, tr["si_fixed_u0"]["ast_nodes"]["mean"], tr["transferred_u_star"]["ast_nodes"]["mean"]]

x2 = np.arange(len(cats))
w2 = 0.34
bars_s = ax2.bar(x2 - w2/2, ood_scores, w2, yerr=ood_errs, capsize=3, color="#2874A6", edgecolor="#222222", lw=0.7, label="OOD 调度效率 (%)")
ax2.set_ylim(90.5, 94.2)
ax2.set_ylabel("OOD 负载均衡效率 (% 相对 L1 下界)", fontsize=8.8, fontweight="bold", color="#1B4F72")
ax2.set_xticks(x2)
ax2.set_xticklabels(cats, fontsize=8.0)

ax2_r = ax2.twinx()
bars_a = ax2_r.bar(x2 + w2/2, ast_nodes, w2, color="#E67E22", alpha=0.85, edgecolor="#222222", lw=0.7, label="演化代码 AST 节点数")
ax2_r.set_ylim(0, 255)
ax2_r.set_ylabel("目标代码 AST 节点数（越低越简洁）", fontsize=8.8, fontweight="bold", color="#A04000")

for b, er in zip(bars_s, ood_errs):
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + er + 0.06, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=7.6, color="#1B4F72", fontweight="bold")
for b in bars_a:
    ax2_r.text(b.get_x() + b.get_width()/2, b.get_height() + 5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.6, color="#A04000", fontweight="bold")

ax2.set_title("(b) 跨任务零样本迁移（装箱 U_T* → 负载均衡）：简洁度与保守度权衡", fontsize=9.4, fontweight="bold", pad=8)
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_r.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.5, frameon=True, facecolor="white")
ax2.grid(axis="y", ls=":", alpha=0.4)

plt.tight_layout(pad=1.0)
out_path = os.path.join(OUT_DIR, "fig3_minirsi_meta_transfer.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
print("Saved", out_path)
