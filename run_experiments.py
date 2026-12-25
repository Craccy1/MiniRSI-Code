"""One-click reproducible experiment runner for MiniRSI-Code.

Runs:
1. Reference textbook heuristics on Bin Packing (ID + 3 OOD suites).
2. Matched-budget 5-seed x 4-method comparison (Baseline-Random, SI-Fixed,
   RSI-Unreg, RSI-Reg) on Online Bin Packing.
3. Zero-shot Cross-Domain Meta-Operator Transfer: transferring evolved U_T*
   from Bin Packing to unseen Online Multiprocessor Load Balancing.
4. Persists all raw metrics, trajectories, evolved Python code, and harness
   snapshots into `results/`.
"""

import json
import os
import statistics
import time
from typing import Any, Dict, List

from benchmarks import (
    REFERENCE_BIN_HEURISTICS,
    REFERENCE_LB_HEURISTICS,
    build_bin_packing_suites,
    build_load_balancing_suites,
)
from rsi_engine import run_rsi_experiment
from verifier_kernel import evaluate_bin_packing, evaluate_load_balancing

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
HARNESS_DIR = os.path.join(RES_DIR, "harnesses")
SEEDS = [42, 102, 202, 302, 402]
MODES = ["baseline_random", "si_fixed", "rsi_unreg", "rsi_reg"]


def _mean_std(vals: List[float]) -> Dict[str, float]:
    m = sum(vals) / float(len(vals))
    sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 3), "std": round(sd, 3)}


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(HARNESS_DIR, exist_ok=True)
    t_start = time.perf_counter()

    bp_suites = build_bin_packing_suites(master_seed=2026)
    lb_suites = build_load_balancing_suites(master_seed=2026)

    # 1. Reference textbook heuristics
    ref_bp: Dict[str, Any] = {}
    for name, code in REFERENCE_BIN_HEURISTICS.items():
        ref_bp[name] = {}
        for s_name, insts in bp_suites.items():
            r = evaluate_bin_packing(code, insts)
            ref_bp[name][s_name] = {
                "score": round(r["score"], 3),
                "excess_pct": round(r["excess_pct"], 3),
                "eval_ms": round(r["eval_ms"], 3),
                "ast_nodes": r["ast_nodes"],
            }
        ood_vals = [ref_bp[name][k]["score"] for k in ("ood_bimodal", "ood_large", "ood_uniform")]
        ref_bp[name]["ood_avg"] = round(sum(ood_vals) / 3.0, 3)

    print("=== Reference Textbook Bin Packing Heuristics ===")
    for name, m in ref_bp.items():
        print(
            f"  {name:18s} | ID={m['evolve']['score']:6.3f}% | "
            f"OOD-Bi={m['ood_bimodal']['score']:6.3f}% | OOD-Lg={m['ood_large']['score']:6.3f}% | "
            f"OOD-Uni={m['ood_uniform']['score']:6.3f}% | OOD-Avg={m['ood_avg']:6.3f}%"
        )

    # 2. Primary Matched-Budget 5-seed x 4-method comparison
    raw_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MODES}
    summary_bp: Dict[str, Any] = {}
    evolved_harnesses = []

    print("\n=== Primary Matched-Budget Comparison (Budget=360 evals, 5 seeds) ===")
    for mode in MODES:
        for sd in SEEDS:
            res = run_rsi_experiment(
                mode=mode,
                domain="bin_pack",
                suites=bp_suites,
                seed=sd,
                total_budget=360,
                meta_interval=80,
                meta_trial_evals=16,
                artifact_dir=HARNESS_DIR,
            )
            if mode == "rsi_reg":
                evolved_harnesses.append(res["final_harness_spec"])
            # Strip non-JSON HarnessSpec before saving
            res_json = {k: v for k, v in res.items() if k != "final_harness_spec"}
            ood_avg = sum(
                res["final_metrics"][k]["score"] for k in ("ood_bimodal", "ood_large", "ood_uniform")
            ) / 3.0
            res_json["ood_avg"] = round(ood_avg, 4)
            res_json["id_ood_gap"] = round(res["final_metrics"]["evolve"]["score"] - ood_avg, 4)
            raw_runs[mode].append(res_json)

        runs = raw_runs[mode]
        summary_bp[mode] = {
            "evolve": _mean_std([r["final_metrics"]["evolve"]["score"] for r in runs]),
            "ood_bimodal": _mean_std([r["final_metrics"]["ood_bimodal"]["score"] for r in runs]),
            "ood_large": _mean_std([r["final_metrics"]["ood_large"]["score"] for r in runs]),
            "ood_uniform": _mean_std([r["final_metrics"]["ood_uniform"]["score"] for r in runs]),
            "ood_avg": _mean_std([r["ood_avg"] for r in runs]),
            "id_ood_gap": _mean_std([r["id_ood_gap"] for r in runs]),
            "ast_nodes": _mean_std([float(r["best_ast_nodes"]) for r in runs]),
            "ood_eval_ms": _mean_std([
                sum(r["final_metrics"][k]["eval_ms"] for k in ("ood_bimodal", "ood_large", "ood_uniform"))
                for r in runs
            ]),
            "meta_generations": _mean_std([float(r["meta_generations"]) for r in runs]),
            "stage1_pruned": _mean_std([float(r["stage1_pruned"]) for r in runs]),
            "rejected_critic": _mean_std([float(r["rejected_critic"]) for r in runs]),
            "rejected_cost": _mean_std([float(r["rejected_cost"]) for r in runs]),
        }
        sm = summary_bp[mode]
        print(
            f"  {mode:16s} | ID={sm['evolve']['mean']:6.3f}±{sm['evolve']['std']:.2f} | "
            f"OOD-Avg={sm['ood_avg']['mean']:6.3f}±{sm['ood_avg']['std']:.2f} | "
            f"Gap={sm['id_ood_gap']['mean']:+5.2f} | AST={sm['ast_nodes']['mean']:5.1f} | "
            f"ms={sm['ood_eval_ms']['mean']:5.1f} | MetaGen={sm['meta_generations']['mean']:.1f}"
        )

    # Save best evolved Python programs for inspection in report
    for m_tag in ("rsi_reg", "rsi_unreg", "si_fixed"):
        best_r = max(raw_runs[m_tag], key=lambda r: r["ood_avg"])
        with open(os.path.join(RES_DIR, f"best_{m_tag}_bin_pack.py"), "w", encoding="utf-8") as f:
            f.write(best_r["best_code"])

    # 3. Cross-Domain Zero-Shot Meta-Operator Transfer (Bin Packing U_T* -> Load Balancing)
    ref_lb = {}
    for name, code in REFERENCE_LB_HEURISTICS.items():
        ref_lb[name] = {
            s_name: round(evaluate_load_balancing(code, insts)["score"], 3)
            for s_name, insts in lb_suites.items()
        }

    transfer_runs: Dict[str, List[Dict[str, Any]]] = {"si_fixed_u0": [], "transferred_u_star": []}
    for idx, sd in enumerate(SEEDS):
        r0 = run_rsi_experiment(
            mode="si_fixed", domain="load_balance", suites=lb_suites, seed=sd,
            total_budget=200, artifact_dir=HARNESS_DIR,
        )
        rt = run_rsi_experiment(
            mode="si_fixed", domain="load_balance", suites=lb_suites, seed=sd,
            total_budget=200, artifact_dir=HARNESS_DIR, override_harness=evolved_harnesses[idx],
        )
        transfer_runs["si_fixed_u0"].append({k: v for k, v in r0.items() if k != "final_harness_spec"})
        transfer_runs["transferred_u_star"].append({k: v for k, v in rt.items() if k != "final_harness_spec"})

    summary_transfer = {}
    print("\n=== Cross-Domain Zero-Shot Meta-Operator Transfer (Load Balancing, Budget=200) ===")
    print(f"  Reference Greedy-Min-Load: evolve={ref_lb['Greedy-Min-Load']['evolve']}%, ood={ref_lb['Greedy-Min-Load']['ood_transfer']}%")
    for k_name, rlist in transfer_runs.items():
        summary_transfer[k_name] = {
            "evolve": _mean_std([r["final_metrics"]["evolve"]["score"] for r in rlist]),
            "ood_transfer": _mean_std([r["final_metrics"]["ood_transfer"]["score"] for r in rlist]),
            "ast_nodes": _mean_std([float(r["best_ast_nodes"]) for r in rlist]),
        }
        sm = summary_transfer[k_name]
        print(
            f"  {k_name:20s} | ID={sm['evolve']['mean']:6.3f}±{sm['evolve']['std']:.2f} | "
            f"OOD={sm['ood_transfer']['mean']:6.3f}±{sm['ood_transfer']['std']:.2f} | "
            f"AST={sm['ast_nodes']['mean']:5.1f}"
        )

    payload = {
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "seeds": SEEDS,
        "budget_bin_pack": 360,
        "budget_transfer": 200,
        "reference_bin_pack": ref_bp,
        "summary_bin_pack": summary_bp,
        "raw_runs_bin_pack": raw_runs,
        "reference_load_balance": ref_lb,
        "summary_transfer": summary_transfer,
    }
    out_json = os.path.join(RES_DIR, "experiment_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved complete experiment results to {out_json} in {payload['runtime_sec']}s.")


if __name__ == "__main__":
    main()
