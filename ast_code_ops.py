"""Structured Python code representation and semantic/AST mutation operators.

Every candidate heuristic is maintained as a structured ProgramIR that compiles
to clean, readable, AST-verified Python source code (either `score_bin` for
Online Bin Packing or `score_machine` for Online Load Balancing).
"""

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class Term:
    weight: float
    expr: str


@dataclass
class BranchClause:
    cond: str
    delta: float
    kind: str  # "normalized" or "raw_band"


@dataclass
class ProgramIR:
    domain: str  # "bin_pack" or "load_balance"
    terms: List[Term] = field(default_factory=list)
    clauses: List[BranchClause] = field(default_factory=list)

    def to_python(self) -> str:
        if self.domain == "bin_pack":
            lines = [
                "def score_bin(item, rem, load, cap, n_bins, avg_rem):",
                "    after = rem - item",
                "    after_r = after / float(cap)",
                "    item_r = item / float(cap)",
                "    load_r = load / float(cap)",
                "    avg_r = avg_rem / float(cap)",
                "    score = 0.0",
            ]
        else:
            lines = [
                "def score_machine(job, m_load, max_load, avg_load, min_load, m_count):",
                "    denom = max(1.0, avg_load + float(job))",
                "    after_l = (m_load + float(job)) / denom",
                "    gap_max = (max_load - (m_load + float(job))) / denom",
                "    gap_min = (m_load - min_load) / denom",
                "    cnt_r = float(m_count) / max(1.0, float(m_count) + 5.0)",
                "    score = 0.0",
            ]
        for t in self.terms:
            lines.append(f"    score += ({t.weight:.4f}) * ({t.expr})")
        for cl in self.clauses:
            lines.append(f"    if {cl.cond}:")
            lines.append(f"        score += ({cl.delta:.4f})")
        lines.append("    return score")
        return "\n".join(lines) + "\n"

    def clone(self) -> "ProgramIR":
        return copy.deepcopy(self)


BIN_TERM_POOL = [
    "-after_r",
    "-(after_r ** 2)",
    "-(after_r ** 3)",
    "1.0 / (after_r + 0.05)",
    "-abs(after_r - avg_r)",
    "load_r * item_r",
    "-((after_r - 0.25) ** 2)",
    "item_r / (rem / float(cap) + 0.05)",
    "-abs(after_r - 0.35)",
    "-(after_r * (1.0 - after_r))",
]

LB_TERM_POOL = [
    "-after_l",
    "-(after_l ** 2)",
    "gap_max",
    "-gap_min",
    "-cnt_r",
    "-(gap_min ** 2)",
    "1.0 / (after_l + 0.2)",
    "-abs(after_l - 1.0)",
]


def seed_program(domain: str) -> ProgramIR:
    """Create initial weak seed program (First-Fit-like / naive linear seed)."""
    if domain == "bin_pack":
        return ProgramIR(domain="bin_pack", terms=[Term(-0.1, "after_r")], clauses=[])
    return ProgramIR(domain="load_balance", terms=[Term(-0.2, "after_l")], clauses=[])


def random_program(domain: str, rng: random.Random) -> ProgramIR:
    pool = BIN_TERM_POOL if domain == "bin_pack" else LB_TERM_POOL
    n_terms = rng.randint(1, 3)
    terms = [Term(rng.uniform(-2.0, 2.0), rng.choice(pool)) for _ in range(n_terms)]
    return ProgramIR(domain=domain, terms=terms, clauses=[])


def mutate_program(
    parent: ProgramIR,
    operator: str,
    diagnostics: Dict[str, float],
    rng: random.Random,
    step_scale: float = 1.0,
) -> Tuple[ProgramIR, str]:
    """Apply one structured mutation operator to a ProgramIR clone."""
    child = parent.clone()
    pool = BIN_TERM_POOL if child.domain == "bin_pack" else LB_TERM_POOL

    if operator == "tune_const":
        targets = []
        if child.terms:
            targets.append("term")
        if child.clauses:
            targets.append("clause")
        if not targets:
            child.terms.append(Term(rng.uniform(-1.5, 1.5), rng.choice(pool)))
            return child, "tune_const:init_term"
        pick = rng.choice(targets)
        if pick == "term":
            t = rng.choice(child.terms)
            t.weight += rng.gauss(0.0, 0.45 * step_scale)
            return child, f"tune_const:term({t.expr})"
        cl = rng.choice(child.clauses)
        cl.delta += rng.gauss(0.0, 0.8 * step_scale)
        return child, "tune_const:clause_delta"

    if operator == "add_term":
        existing = {t.expr for t in child.terms}
        avail = [e for e in pool if e not in existing]
        expr = rng.choice(avail) if avail else rng.choice(pool)
        child.terms.append(Term(rng.uniform(-1.5, 1.5), expr))
        return child, f"add_term:{expr}"

    if operator == "diag_branch":
        if child.domain == "bin_pack":
            tiny = diagnostics.get("tiny_gap_rate", 0.0)
            half = diagnostics.get("half_empty_rate", 0.0)
            exact = diagnostics.get("exact_fill_rate", 0.0)
            candidates = []
            if exact < 0.35:
                candidates.append(("after == 0", rng.uniform(1.5, 4.5)))
            if tiny > 0.12:
                lo = round(rng.uniform(0.01, 0.04), 3)
                hi = round(rng.uniform(0.09, 0.18), 3)
                candidates.append((f"{lo} <= after_r <= {hi}", rng.uniform(-3.0, -0.5)))
            if half > 0.15:
                th = round(rng.uniform(0.32, 0.55), 3)
                candidates.append((f"after_r >= {th} and load_r > 0.0", rng.uniform(-2.0, -0.3)))
            if not candidates:
                th = round(rng.uniform(0.18, 0.42), 3)
                candidates.append((f"after_r <= {th}", rng.uniform(-1.5, 1.5)))
            cond, delta = rng.choice(candidates)
            child.clauses.append(BranchClause(cond=cond, delta=delta, kind="normalized"))
            return child, f"diag_branch:{cond}"
        else:
            th = round(rng.uniform(0.85, 1.15), 3)
            cond = rng.choice([
                f"after_l <= {th}",
                f"gap_max >= {round(rng.uniform(0.0, 0.25), 3)}",
                f"gap_min <= {round(rng.uniform(0.02, 0.15), 3)}",
            ])
            child.clauses.append(BranchClause(cond=cond, delta=rng.uniform(-1.5, 2.5), kind="normalized"))
            return child, f"diag_branch:{cond}"

    if operator == "raw_band_branch":
        # Unnormalized / narrow-band branch prone to ID memorization if unregularized
        if child.domain == "bin_pack":
            c_after = rng.randint(2, 32)
            w = rng.randint(1, 4)
            c_item = rng.randint(18, 52)
            cond = rng.choice([
                f"abs(after - {c_after}) <= {w}",
                f"after >= {c_after} and after <= {c_after + w + 2} and item >= {c_item}",
                f"rem >= {c_after + 20} and rem <= {c_after + 30}",
            ])
        else:
            c_load = rng.randint(30, 120)
            cond = f"abs(m_load - {c_load}) <= {rng.randint(5, 15)}"
        child.clauses.append(BranchClause(cond=cond, delta=rng.uniform(-2.5, 2.5), kind="raw_band"))
        return child, f"raw_band_branch:{cond}"

    if operator == "prune_simplify":
        # L1 structural pruning: remove weakest term or redundant branch
        if child.clauses and (not child.terms or rng.random() < 0.65):
            idx = min(range(len(child.clauses)), key=lambda i: abs(child.clauses[i].delta))
            child.clauses.pop(idx)
            return child, "prune_simplify:drop_clause"
        if len(child.terms) > 1:
            idx = min(range(len(child.terms)), key=lambda i: abs(child.terms[i].weight))
            child.terms.pop(idx)
            return child, "prune_simplify:drop_term"
        return child, "prune_simplify:noop"

    # Fallback: swap a term expression
    if child.terms:
        idx = rng.randrange(len(child.terms))
        child.terms[idx].expr = rng.choice(pool)
    return child, "swap_term"


def apply_k_edits(
    parent: ProgramIR,
    ops: List[str],
    diagnostics: Dict[str, float],
    rng: random.Random,
    step_scale: float = 1.0,
) -> Tuple[ProgramIR, List[str]]:
    curr = parent
    trace = []
    for op in ops:
        curr, desc = mutate_program(curr, op, diagnostics, rng, step_scale=step_scale)
        trace.append(desc)
    return curr, trace
