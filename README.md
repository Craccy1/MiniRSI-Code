# MiniRSI-Code：面向代码启发式演化的正则化最小递归自我改进闭环系统

本项目为《深度学习》课程期末大作业第二部分（最小闭环实验）的可复现代码仓库，围绕 **Code 方向（可执行 Python 启发式源码合成与自改写改进器 Harness 演化）** 构建了一个零第三方依赖、完全确定性可复现的双层递归自我改进（Strict RSI）最小闭环系统。

## 系统架构与核心模块

```text
minimal_rsi_code/
├── benchmarks.py        # 在线装箱（ID + Meta-Val + 3×OOD）与跨任务负载均衡调度基准
├── verifier_kernel.py   # 不可变隔离验证内核：AST安全白名单、两级级联评测与失败诊断画像
├── ast_code_ops.py      # 可执行Python源码IR、6类诊断/结构变异算子与L1代数剪枝
├── meta_harness.py      # 可自改写Python改进器Harness(improver_gen_t.py)生成与动态热加载
├── rsi_engine.py        # 同预算闭环引擎（支持 Baseline / SI-Fixed / RSI-Unreg / RSI-Reg）
├── run_experiments.py   # 一键复现：5种子×4方法同预算对比 + 跨任务元算子迁移实验
└── results/             # 真实实验日志(experiment_summary.json)、演化源码与Harness快照
```

## 核心设计特点（与第一部分综述严格呼应）

1. **双层代码优化对象（$S_t = (h_t, B_t, \mathcal{U}_t)$）**：
   - **内层目标代码 $h_t$**：真实可执行的 Python 优先级评分函数（`score_bin` / `score_machine`）。
   - **外层改进器 Harness $\mathcal{U}_t$**：动态生成并持久化至磁盘的独立 Python 模块 `improver_gen_t.py`，在运行期经由 `importlib` 热加载并自我修订父代采样温度、算子调度权重、退火编辑预算与复杂度准入门槛。
2. **不可变隔离验证内核（Immutable Verifier Kernel）**：
   - 严格 AST 白名单校验（禁止 `import`、`exec`、循环及双下划线属性访问），杜绝代码级沙箱越界。
   - 两级级联评测（Stage-1 快筛淘汰低效候选 → Stage-2 全量确定性打分）与三类失败诊断画像。
3. **同预算对照与跨任务元算子迁移**：
   - 所有对比方法（`baseline_random`、`si_fixed`、`rsi_unreg`、`rsi_reg`）共享完全一致的总评估预算（含 `RSI` 外层元试运行微循环消耗）。
   - 支持将装箱任务上演化得到的元改进器 $\mathcal{U}_T^*$ 零样本迁移至全新任务（在线多处理器负载均衡调度），验证严格意义上的“改进能力本身的提升”。

## 一键复现

无需安装任何第三方库（仅需 Python 3.8+ 标准库）：

```bash
python3 run_experiments.py
```

运行完成后，完整实验指标、演化轨迹、最优可执行 Python 源码与各代自改写 Harness 模块将自动输出至 `results/` 目录。
