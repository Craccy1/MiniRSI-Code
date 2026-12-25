"""Immutable Verifier Kernel for Minimal Code-RSI.

Implements:
1. Strict AST Security Whitelist (prevents imports, file I/O, attribute access,
   loops, dunder hacks, or sandbox escape).
2. Two-Stage Cascade Evaluation (Stage-1 fast sanity filter -> Stage-2 full suite).
3. Deterministic Execution & Fine-Grained Failure Diagnostics for Bin Packing
   and Load Balancing.
4. RRSI-style Leakage / Magic-Constant Critic & Structural Complexity Auditor.
"""

import ast
import math
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from benchmarks import l1_bin_lower_bound, l1_makespan_lower_bound

ALLOWED_AST_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AugAssign, ast.If, ast.IfExp, ast.Expr, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.Num, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Pow, ast.UAdd, ast.USub, ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE,
)

SAFE_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "float": float,
    "int": int,
    "round": round,
}


def audit_code_security_and_complexity(code: str, expected_fn: str) -> Dict[str, Any]:
    """Verify AST safety whitelist and compute structural complexity metrics."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"valid": False, "reason": f"syntax_error: {exc}"}

    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return {"valid": False, "reason": "must_define_single_function"}
    fn_node = tree.body[0]
    if fn_node.name != expected_fn:
        return {"valid": False, "reason": f"wrong_fn_name: {fn_node.name}"}

    ast_nodes = 0
    branch_count = 0
    magic_eq_count = 0
    for node in ast.walk(tree):
        ast_nodes += 1
        if not isinstance(node, ALLOWED_AST_NODES):
            return {"valid": False, "reason": f"disallowed_ast_node: {type(node).__name__}"}
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return {"valid": False, "reason": "dunder_access_blocked"}
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_BUILTINS:
                return {"valid": False, "reason": "disallowed_call"}
        if isinstance(node, (ast.If, ast.IfExp)):
            branch_count += 1
        if isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, ast.Eq) and isinstance(comp, ast.Constant):
                    if isinstance(comp.value, (int, float)) and comp.value not in (0, 0.0, 1, 1.0):
                        magic_eq_count += 1

    return {
        "valid": True,
        "ast_nodes": ast_nodes,
        "branch_count": branch_count,
        "code_lines": len([ln for ln in code.splitlines() if ln.strip()]),
        "magic_eq_count": magic_eq_count,
    }


def compile_safe_function(code: str, expected_fn: str) -> Tuple[Optional[Callable], Dict[str, Any]]:
    audit = audit_code_security_and_complexity(code, expected_fn)
    if not audit["valid"]:
        return None, audit
    ns: Dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
    except Exception as exc:
        return None, {"valid": False, "reason": f"compile_exec_error: {exc}"}
    fn = ns.get(expected_fn)
    if not callable(fn):
        return None, {"valid": False, "reason": "not_callable"}
    return fn, audit


def _run_bin_packing_instance(fn: Callable, cap: int, items: List[int]) -> Tuple[float, float, Dict[str, float]]:
    bins_rem: List[int] = []
    bins_load: List[int] = []
    for item in items:
        best_idx = -1
        best_score = -1e18
        n_bins = len(bins_rem)
        avg_rem = (sum(bins_rem) / n_bins) if n_bins > 0 else float(cap)
        for idx in range(n_bins):
            rem = bins_rem[idx]
            if rem >= item:
                sc = fn(item, rem, bins_load[idx], cap, n_bins, avg_rem)
                if not isinstance(sc, (int, float)) or math.isnan(sc) or math.isinf(sc):
                    raise ValueError("invalid_score")
                if sc > best_score:
                    best_score = float(sc)
                    best_idx = idx
        if best_idx == -1:
            bins_rem.append(cap - item)
            bins_load.append(item)
        else:
            bins_rem[best_idx] -= item
            bins_load[best_idx] += item

    used = len(bins_rem)
    lb = l1_bin_lower_bound(cap, items)
    eff = 100.0 * lb / float(used)
    excess = 100.0 * (used - lb) / float(lb)
    tiny_gap = sum(1 for r in bins_rem if 1 <= r <= max(1, int(0.12 * cap))) / float(used)
    half_empty = sum(1 for r in bins_rem if r >= int(0.35 * cap)) / float(used)
    exact_fill = sum(1 for r in bins_rem if r == 0) / float(used)
    return eff, excess, {
        "tiny_gap_rate": tiny_gap,
        "half_empty_rate": half_empty,
        "exact_fill_rate": exact_fill,
    }


def evaluate_bin_packing(
    code: str,
    instances: List[Tuple[int, List[int]]],
    cascade_fast_floor: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate candidate bin-packing code with optional 2-stage cascade filter."""
    fn, audit = compile_safe_function(code, "score_bin")
    if fn is None:
        return {"ok": False, "score": 0.0, "reason": audit.get("reason", "invalid"), **audit}

    t0 = time.perf_counter()
    effs: List[float] = []
    excesses: List[float] = []
    tiny_gaps: List[float] = []
    half_empties: List[float] = []
    exact_fills: List[float] = []

    try:
        # Stage 1: Fast cascade check on first 3 instances
        n_fast = min(3, len(instances))
        for cap, items in instances[:n_fast]:
            eff, exc, diag = _run_bin_packing_instance(fn, cap, items)
            effs.append(eff)
            excesses.append(exc)
            tiny_gaps.append(diag["tiny_gap_rate"])
            half_empties.append(diag["half_empty_rate"])
            exact_fills.append(diag["exact_fill_rate"])
        if cascade_fast_floor is not None and (sum(effs) / len(effs)) < cascade_fast_floor:
            return {
                "ok": True,
                "pruned_stage1": True,
                "score": sum(effs) / len(effs),
                "excess_pct": sum(excesses) / len(excesses),
                "eval_ms": (time.perf_counter() - t0) * 1000.0,
                **audit,
                "diagnostics": {
                    "tiny_gap_rate": sum(tiny_gaps) / len(tiny_gaps),
                    "half_empty_rate": sum(half_empties) / len(half_empties),
                    "exact_fill_rate": sum(exact_fills) / len(exact_fills),
                    "std_score": 0.0,
                },
            }

        # Stage 2: Remaining instances
        for cap, items in instances[n_fast:]:
            eff, exc, diag = _run_bin_packing_instance(fn, cap, items)
            effs.append(eff)
            excesses.append(exc)
            tiny_gaps.append(diag["tiny_gap_rate"])
            half_empties.append(diag["half_empty_rate"])
            exact_fills.append(diag["exact_fill_rate"])
    except Exception as exc:
        return {"ok": False, "score": 0.0, "reason": f"runtime_error: {exc}", **audit}

    eval_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "pruned_stage1": False,
        "score": sum(effs) / len(effs),
        "excess_pct": sum(excesses) / len(excesses),
        "eval_ms": eval_ms,
        **audit,
        "diagnostics": {
            "tiny_gap_rate": sum(tiny_gaps) / len(tiny_gaps),
            "half_empty_rate": sum(half_empties) / len(half_empties),
            "exact_fill_rate": sum(exact_fills) / len(exact_fills),
            "std_score": statistics.pstdev(effs) if len(effs) > 1 else 0.0,
        },
    }


def evaluate_load_balancing(
    code: str,
    instances: List[Tuple[int, List[int]]],
    cascade_fast_floor: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate candidate online multiprocessor load-balancing code."""
    fn, audit = compile_safe_function(code, "score_machine")
    if fn is None:
        return {"ok": False, "score": 0.0, "reason": audit.get("reason", "invalid"), **audit}

    t0 = time.perf_counter()
    effs: List[float] = []
    imbalances: List[float] = []
    try:
        n_fast = min(3, len(instances))
        for idx_i, (n_machines, jobs) in enumerate(instances):
            loads = [0.0] * n_machines
            counts = [0] * n_machines
            for job in jobs:
                max_l = max(loads)
                min_l = min(loads)
                avg_l = sum(loads) / float(n_machines)
                best_m = 0
                best_sc = -1e18
                for m in range(n_machines):
                    sc = fn(job, loads[m], max_l, avg_l, min_l, counts[m])
                    if not isinstance(sc, (int, float)) or math.isnan(sc) or math.isinf(sc):
                        raise ValueError("invalid_score")
                    if sc > best_sc:
                        best_sc = float(sc)
                        best_m = m
                loads[best_m] += float(job)
                counts[best_m] += 1
            makespan = max(loads)
            lb = l1_makespan_lower_bound(n_machines, jobs)
            effs.append(100.0 * lb / makespan)
            imbalances.append((makespan - min(loads)) / max(1.0, lb))
            if cascade_fast_floor is not None and idx_i + 1 == n_fast:
                if (sum(effs) / len(effs)) < cascade_fast_floor:
                    return {
                        "ok": True,
                        "pruned_stage1": True,
                        "score": sum(effs) / len(effs),
                        "eval_ms": (time.perf_counter() - t0) * 1000.0,
                        **audit,
                        "diagnostics": {"imbalance_ratio": sum(imbalances) / len(imbalances)},
                    }
    except Exception as exc:
        return {"ok": False, "score": 0.0, "reason": f"runtime_error: {exc}", **audit}

    return {
        "ok": True,
        "pruned_stage1": False,
        "score": sum(effs) / len(effs),
        "eval_ms": (time.perf_counter() - t0) * 1000.0,
        **audit,
        "diagnostics": {
            "imbalance_ratio": sum(imbalances) / len(imbalances),
            "std_score": statistics.pstdev(effs) if len(effs) > 1 else 0.0,
        },
    }
