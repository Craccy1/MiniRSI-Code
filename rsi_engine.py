"""Unified Matched-Budget Minimal RSI Closed-Loop Engine.

Supports four controlled experimental conditions under the exact same total
candidate evaluation budget (including meta-trial evaluations):
- baseline_random: random AST synthesis without lineage archive
- si_fixed:        Level-1 SI with fixed human-designed harness U_0
- rsi_unreg:       Level-2 RSI with self-modifying U_t optimizing raw ID score
- rsi_reg:         Level-2 Regularized RSI (MiniRSI-Code) with stepping-stone
                   archive, L0 annealing, L1/L2 + critic regularization, and
                   meta-val-verified U_t -> U_{t+1} code rewrites.
"""

import os
import random
from typing import Any, Dict, List, Optional, Tuple

from ast_code_ops import ProgramIR, apply_k_edits, random_program, seed_program
from meta_harness import (
    HarnessSpec,
    OP_NAMES,
    make_initial_harness,
    propose_meta_rewrite,
    write_and_load_harness,
)
from verifier_kernel import evaluate_bin_packing, evaluate_load_balancing


def _eval_domain(domain: str, code: str, instances: list, fast_floor: Optional[float] = None) -> Dict[str, Any]:
    if domain == "bin_pack":
        return evaluate_bin_packing(code, instances, cascade_fast_floor=fast_floor)
    return evaluate_load_balancing(code, instances, cascade_fast_floor=fast_floor)


def run_rsi_experiment(
    mode: str,
    domain: str,
    suites: Dict[str, list],
    seed: int,
    total_budget: int = 360,
    meta_interval: int = 80,
    meta_trial_evals: int = 16,
    artifact_dir: Optional[str] = None,
    override_harness: Optional[HarnessSpec] = None,
) -> Dict[str, Any]:
    """Run one controlled seed under a strict total candidate evaluation budget."""
    rng = random.Random(seed)
    evolve_suite = suites["evolve"]
    meta_val_suite = suites.get("meta_val", evolve_suite)

    eval_count = 0
    stage1_pruned = 0
    rejected_critic = 0
    rejected_cost = 0
    accepted_count = 0

    # Initialize seed program h_0
    init_ir = seed_program(domain)
    init_code = init_ir.to_python()
    init_res = _eval_domain(domain, init_code, evolve_suite)
    eval_count += 1

    archive: List[Dict[str, Any]] = [{
        "id": 0,
        "parent_id": -1,
        "ir": init_ir,
        "code": init_code,
        "score": init_res["score"],
        "ast_nodes": init_res["ast_nodes"],
        "eval_ms": init_res["eval_ms"],
        "diagnostics": init_res.get("diagnostics", {}),
        "children": 0,
        "step": eval_count,
    }]
    best_rec = archive[0]

    # Initialize harness U_0 (and write/hot-load actual Python module)
    harness_dir = os.path.join(artifact_dir, f"{mode}_seed{seed}") if artifact_dir else "/tmp/minirsi_harness"
    spec = override_harness.clone() if override_harness is not None else make_initial_harness(
        "si_fixed" if mode == "baseline_random" else mode
    )
    meta_gen = 0
    h_mod, h_path, _ = write_and_load_harness(spec, meta_gen, harness_dir)

    meta_history: List[Dict[str, Any]] = [{
        "meta_gen": 0,
        "eval_step": eval_count,
        "accepted": True,
        "harness_path": h_path,
        "meta": dict(h_mod.HARNESS_META),
    }]

    trajectory: List[Dict[str, Any]] = [{
        "eval": eval_count,
        "best_evolve": best_rec["score"],
        "best_nodes": best_rec["ast_nodes"],
        "meta_gen": meta_gen,
    }]

    op_tries = {k: 0 for k in OP_NAMES}
    op_hits = {k: 0 for k in OP_NAMES}
    stagnation = 0
    last_meta_eval = 0
    epoch_start_score = best_rec["score"]

    while eval_count < total_budget:
        # Level-2 Meta-Self-Modification U_t -> U_{t+1}
        if (
            mode in ("rsi_unreg", "rsi_reg")
            and override_harness is None
            and (eval_count - last_meta_eval) >= meta_interval
            and (total_budget - eval_count) > (meta_trial_evals + 20)
        ):
            last_meta_eval = eval_count
            regularized = (mode == "rsi_reg")
            # Measure current ID vs Meta-Val gap (only used by regularized RSI)
            id_val_gap = 0.0
            if regularized:
                v_res = _eval_domain(domain, best_rec["code"], meta_val_suite)
                eval_count += 1
                id_val_gap = max(0.0, best_rec["score"] - v_res["score"])

            telemetry = {
                "op_positive_hits": dict(op_hits),
                "op_tries": dict(op_tries),
                "stagnation_steps": stagnation,
                "id_val_gap": id_val_gap,
            }
            cand_spec = propose_meta_rewrite(spec, telemetry, regularized, rng)
            trial_mod, trial_path, _ = write_and_load_harness(cand_spec, meta_gen + 100, harness_dir)

            # Sandboxed trial micro-cycle under the SAME counted evaluation budget
            trial_best_ir = best_rec["ir"].clone()
            trial_best_score = best_rec["score"]
            trial_best_nodes = best_rec["ast_nodes"]
            trial_base_val = _eval_domain(domain, trial_best_ir.to_python(), meta_val_suite if regularized else evolve_suite)["score"]
            eval_count += 1
            trial_best_val = trial_base_val

            for t_step in range(meta_trial_evals - 2):
                if eval_count >= total_budget:
                    break
                k_ed = trial_mod.compute_edit_budget(eval_count, total_budget)
                sc_ed = trial_mod.compute_step_scale(eval_count, total_budget)
                ops = trial_mod.sample_operators(k_ed, rng)
                c_ir, _ = apply_k_edits(trial_best_ir, ops, best_rec["diagnostics"], rng, step_scale=sc_ed)
                c_code = c_ir.to_python()
                c_res = _eval_domain(domain, c_code, evolve_suite, fast_floor=trial_best_score - 3.5)
                eval_count += 1
                if not c_res["ok"] or c_res.get("pruned_stage1"):
                    continue
                raw_b = sum(1 for cl in c_ir.clauses if cl.kind == "raw_band")
                ok_acc, _ = trial_mod.accept_candidate(
                    trial_best_score, c_res["score"], trial_best_nodes, c_res["ast_nodes"],
                    c_res.get("magic_eq_count", 0), raw_b,
                )
                if ok_acc:
                    trial_best_ir = c_ir
                    trial_best_score = c_res["score"]
                    trial_best_nodes = c_res["ast_nodes"]
                    if c_res["score"] > best_rec["score"]:
                        # Also retain genuine trial discoveries in archive
                        rec = {
                            "id": len(archive), "parent_id": best_rec["id"], "ir": c_ir, "code": c_code,
                            "score": c_res["score"], "ast_nodes": c_res["ast_nodes"],
                            "eval_ms": c_res["eval_ms"], "diagnostics": c_res.get("diagnostics", {}),
                            "children": 0, "step": eval_count,
                        }
                        archive.append(rec)
                        best_rec = rec
                        accepted_count += 1

            # Meta-acceptance criterion
            final_val = _eval_domain(domain, trial_best_ir.to_python(), meta_val_suite if regularized else evolve_suite)["score"]
            eval_count += 1
            trial_gain = final_val - trial_base_val
            prev_rate = (best_rec["score"] - epoch_start_score) / max(1.0, float(meta_interval))
            trial_rate = trial_gain / max(1.0, float(meta_trial_evals))
            accept_meta = (trial_gain >= 0.0) and (trial_rate >= prev_rate * 0.5 or meta_gen == 0)

            if accept_meta:
                meta_gen += 1
                spec = cand_spec
                h_mod, h_path, _ = write_and_load_harness(spec, meta_gen, harness_dir)
                meta_history.append({
                    "meta_gen": meta_gen,
                    "eval_step": eval_count,
                    "accepted": True,
                    "trial_gain": round(trial_gain, 4),
                    "harness_path": h_path,
                    "meta": dict(h_mod.HARNESS_META),
                })
            else:
                meta_history.append({
                    "meta_gen": meta_gen,
                    "eval_step": eval_count,
                    "accepted": False,
                    "trial_gain": round(trial_gain, 4),
                })
            epoch_start_score = best_rec["score"]
            op_tries = {k: 0 for k in OP_NAMES}
            op_hits = {k: 0 for k in OP_NAMES}
            continue

        # Inner-loop candidate proposal
        if mode == "baseline_random":
            parent = best_rec
            cand_ir = random_program(domain, rng)
            ops = ["random"]
        else:
            p_idx = h_mod.select_parent_index(archive, rng)
            parent = archive[p_idx]
            parent["children"] += 1
            k_edits = h_mod.compute_edit_budget(eval_count, total_budget)
            step_sc = h_mod.compute_step_scale(eval_count, total_budget)
            ops = h_mod.sample_operators(k_edits, rng)
            cand_ir, _ = apply_k_edits(parent["ir"], ops, parent["diagnostics"], rng, step_scale=step_sc)

        cand_code = cand_ir.to_python()
        fast_floor = (best_rec["score"] - 4.0) if mode != "baseline_random" else None
        res = _eval_domain(domain, cand_code, evolve_suite, fast_floor=fast_floor)
        eval_count += 1

        for op in ops:
            if op in op_tries:
                op_tries[op] += 1

        if not res["ok"]:
            stagnation += 1
            continue
        if res.get("pruned_stage1"):
            stage1_pruned += 1
            stagnation += 1
            continue

        raw_bands = sum(1 for cl in cand_ir.clauses if cl.kind == "raw_band")
        if mode == "baseline_random":
            ok_acc = res["score"] > best_rec["score"]
            acc_reason = "accepted" if ok_acc else "lower"
        else:
            ok_acc, acc_reason = h_mod.accept_candidate(
                parent["score"], res["score"], parent["ast_nodes"], res["ast_nodes"],
                res.get("magic_eq_count", 0), raw_bands,
            )

        if not ok_acc:
            if "critic" in acc_reason:
                rejected_critic += 1
            elif "cost" in acc_reason or "bloat" in acc_reason:
                rejected_cost += 1
            stagnation += 1
        else:
            accepted_count += 1
            if res["score"] > parent["score"]:
                for op in ops:
                    if op in op_hits:
                        op_hits[op] += 1
            rec = {
                "id": len(archive),
                "parent_id": parent["id"],
                "ir": cand_ir,
                "code": cand_code,
                "score": res["score"],
                "ast_nodes": res["ast_nodes"],
                "eval_ms": res["eval_ms"],
                "diagnostics": res.get("diagnostics", {}),
                "children": 0,
                "step": eval_count,
            }
            archive.append(rec)
            # Cap archive to top-24 diverse entries to prevent memory bloat
            if len(archive) > 24:
                archive.sort(key=lambda r: r["score"], reverse=True)
                archive = archive[:18] + archive[-6:]
            if res["score"] > best_rec["score"] + 1e-9 or (
                abs(res["score"] - best_rec["score"]) <= 0.01 and res["ast_nodes"] < best_rec["ast_nodes"]
            ):
                best_rec = rec
                stagnation = 0
            else:
                stagnation += 1

        if eval_count % 20 == 0 or eval_count >= total_budget:
            trajectory.append({
                "eval": eval_count,
                "best_evolve": round(best_rec["score"], 4),
                "best_nodes": best_rec["ast_nodes"],
                "meta_gen": meta_gen,
            })

    # Final strict evaluation on ALL isolated suites (ID + all held-out OOD)
    final_metrics: Dict[str, Any] = {}
    for s_name, s_insts in suites.items():
        r = _eval_domain(domain, best_rec["code"], s_insts)
        final_metrics[s_name] = {
            "score": round(r["score"], 4),
            "excess_pct": round(r.get("excess_pct", 0.0), 4),
            "eval_ms": round(r["eval_ms"], 3),
        }

    return {
        "mode": mode,
        "domain": domain,
        "seed": seed,
        "total_evals": eval_count,
        "accepted_count": accepted_count,
        "stage1_pruned": stage1_pruned,
        "rejected_critic": rejected_critic,
        "rejected_cost": rejected_cost,
        "meta_generations": meta_gen,
        "best_ast_nodes": best_rec["ast_nodes"],
        "best_code_lines": len(best_rec["code"].splitlines()),
        "best_code": best_rec["code"],
        "final_metrics": final_metrics,
        "final_harness_spec": spec,
        "meta_history": meta_history,
        "trajectory": trajectory,
    }
