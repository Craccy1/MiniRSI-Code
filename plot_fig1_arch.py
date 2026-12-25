"""Plot Figure 1: MiniRSI-Code Dual-Level Architecture & Immutable Kernel."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Songti SC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "/Users/craccy/Desktop/数据集/minimal_rsi_code/figures"
os.makedirs(OUT_DIR, exist_ok=True)

fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
ax.set_xlim(0, 11.5)
ax.set_ylim(0, 6.2)
ax.axis("off")

def box(x, y, w, h, title, body, fc="#F7F9FB", ec="#2C3E50", lw=1.4, tc="#1A252F", fs_t=9.5, fs_b=8.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                       facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 0.24, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=tc)
    if body:
        ax.text(x + w/2, y + h - 0.52, body, ha="center", va="top", fontsize=fs_b, color="#222222", linespacing=1.32)

def arrow(x1, y1, x2, y2, label="", color="#2C3E50", rad=0.0, ls="-", lx=0.0, ly=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45",
                                color=color, lw=1.35, ls=ls, connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = (x1 + x2)/2 + lx, (y1 + y2)/2 + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.8, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88))

# Outer title
ax.text(5.75, 5.98, "MiniRSI-Code 双层递归自我改进最小闭环系统架构（物理隔离验证内核 + 双层代码自演化）",
        ha="center", va="top", fontsize=11.5, fontweight="bold", color="#111111")

# Zone 1: Level-2 Meta-Loop (Top)
z2 = FancyBboxPatch((0.25, 4.05), 11.0, 1.55, boxstyle="round,pad=0.06,rounding_size=0.16",
                    facecolor="#EBF3FA", edgecolor="#2874A6", linewidth=1.3, linestyle="--")
ax.add_patch(z2)
ax.text(0.42, 5.48, "外层元递归闭环（Level-2 Strict RSI：改进器 Harness 源码自改写 U_t → U_{t+1}）",
        ha="left", va="top", fontsize=8.8, fontweight="bold", color="#1B4F72")

box(0.45, 4.22, 3.1, 0.98, "遥测诊断器 (Meta-Telemetry)",
    "统计各算子命中率、停滞步数、\nAST 复杂度漂移与 ID-MetaVal 泛化差", fc="#FFFFFF", ec="#2874A6")
box(4.15, 4.22, 3.2, 0.98, "元源码生成器 (meta_harness.py)",
    "生成候选 improver_cand.py：\n调整算子权重、温度 λ、退火预算与阈值", fc="#FFFFFF", ec="#2874A6")
box(7.95, 4.22, 3.1, 0.98, "试运行微循环验证与热加载",
    "同预算 16 步 Meta-Val 试跑验证；\n通过后持久化 U_{t+1} 并 importlib 热加载", fc="#FFFFFF", ec="#2874A6")

arrow(3.55, 4.71, 4.15, 4.71, color="#1B4F72")
arrow(7.35, 4.71, 7.95, 4.71, color="#1B4F72")

# Zone 2: Level-1 Inner Loop (Middle-Left)
z1 = FancyBboxPatch((0.25, 0.35), 7.15, 3.35, boxstyle="round,pad=0.06,rounding_size=0.16",
                    facecolor="#F4F6F6", edgecolor="#34495E", linewidth=1.3)
ax.add_patch(z1)
ax.text(0.42, 3.58, "内层代码演化闭环（Level-1 Object-Level：可执行 Python 算法源码 h_t → h_{t+1}）",
        ha="left", va="top", fontsize=8.8, fontweight="bold", color="#2C3E50")

box(0.45, 2.18, 3.1, 1.12, "DGM 踩石谱系归档 (Archive)",
    "按 p_i ∝ s_i · h_i 采样父代源码；\n兼顾任务得分 s_i 与低子代数探索度 h_i", fc="#FFFFFF", ec="#34495E")
box(4.05, 2.18, 3.15, 1.12, "诊断驱动 AST 变异 (ast_code_ops)",
    "余弦退火 L0 编辑预算 b_t；6 类算子：\n诊断分支、项增删、常数微调、L1 剪枝", fc="#FFFFFF", ec="#34495E")
box(4.05, 0.58, 3.15, 1.12, "双端统计选择正则 (Selector)",
    "泄漏/魔数 Critic 拦截 + 经验噪声带；\nL2 复杂度代价门限 ΔC ≤ β0 + β1·ΔS", fc="#FFFFFF", ec="#34495E")
box(0.45, 0.58, 3.1, 1.12, "当前生效改进器模块 U_t",
    "磁盘独立文件 improver_gen_t.py\n控制父代选择、算子调度与准入门槛", fc="#FEF9E7", ec="#B7950B", tc="#7D6608")

arrow(3.55, 2.74, 4.05, 2.74, label="父代+诊断", ly=0.22)
arrow(4.05, 1.14, 3.55, 1.14, label="准入决策", ly=-0.22)
arrow(2.00, 1.70, 2.00, 2.18, label="调度控制", color="#B7950B", lx=-0.48)

# Zone 3: Immutable Verifier Kernel (Middle-Right)
z3 = FancyBboxPatch((7.75, 0.35), 3.50, 3.35, boxstyle="round,pad=0.06,rounding_size=0.16",
                    facecolor="#FDEDEC", edgecolor="#922B21", linewidth=1.6)
ax.add_patch(z3)
ax.text(7.92, 3.58, "不可变隔离验证内核（物理只读边界）",
        ha="left", va="top", fontsize=8.8, fontweight="bold", color="#922B21")

box(7.95, 2.30, 3.10, 0.98, "AST 安全白名单与静态审计",
    "禁用 import/exec/循环/dunder；\n统计 AST 节点数、分支数与魔数等式", fc="#FFFFFF", ec="#922B21")
box(7.95, 1.22, 3.10, 0.92, "两级级联确定性评测引擎",
    "Stage-1 (3例快筛) → Stage-2 (全量)；\n输出装箱效率、耗时与碎片诊断画像", fc="#FFFFFF", ec="#922B21")
box(7.95, 0.52, 3.10, 0.56, "严格隔离数据集：Evolve / MetaVal / 3×OOD",
    "", fc="#FADBD8", ec="#922B21", fs_t=8.2)

# Cross-zone arrows
arrow(7.20, 2.78, 7.95, 2.78, label="候选源码", color="#922B21", ly=0.20)
arrow(7.95, 1.55, 7.20, 1.35, label="得分+诊断", color="#922B21", ly=-0.24)
arrow(9.50, 4.22, 2.00, 1.70, label="热加载 U_{t+1} 覆盖生效", color="#B7950B", rad=0.14, ls="--", lx=1.55, ly=0.45)
arrow(1.90, 3.30, 1.90, 4.22, label="每 80 步上报遥测", color="#1B4F72", lx=-0.65)

plt.tight_layout(pad=0.2)
out_path = os.path.join(OUT_DIR, "fig1_minirsi_architecture.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
print("Saved", out_path)
