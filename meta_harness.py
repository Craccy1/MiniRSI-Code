"""Self-Modifying Improver Harness (U_t -> U_{t+1}) for Minimal Code-RSI.

Each generation of the meta-improver U_t is rendered to an actual standalone
Python module (`improver_gen_t.py`), written to disk, hot-loaded via
`importlib.util`, and executed to drive inner-loop code evolution.
"""

import copy
import importlib.util
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List


OP_NAMES = [
    "tune_const",
    "add_term",
    "diag_branch",
    "raw_band_branch",
    "prune_simplify",
    "swap_term",
]


@dataclass
class HarnessSpec:
    name: str
    parent_strategy: str = "stepping_stone"  # "greedy" or "stepping_stone"
    lambda_temp: float = 1.8
    b_max: int = 3
    b_min: int = 1
    use_annealing: bool = True
    step_scale_init: float = 1.0
    noise_margin: float = 0.02
    beta0: float = 0.18
    beta1: float = 0.45
    max_ast_nodes: int = 115
    use_critic: bool = True
    op_weights: Dict[str, float] = field(default_factory=lambda: {
        "tune_const": 0.20,
        "add_term": 0.20,
        "diag_branch": 0.20,
        "raw_band_branch": 0.15,
        "prune_simplify": 0.15,
        "swap_term": 0.10,
    })

    def normalized_weights(self) -> Dict[str, float]:
        tot = sum(max(0.01, self.op_weights.get(k, 0.01)) for k in OP_NAMES)
        return {k: round(max(0.01, self.op_weights.get(k, 0.01)) / tot, 4) for k in OP_NAMES}

    def clone(self) -> "HarnessSpec":
        return copy.deepcopy(self)


def make_initial_harness(mode: str) -> HarnessSpec:
    """Create initial U_0 harness specification for each experimental condition."""
    if mode == "si_fixed":
        return HarnessSpec(
            name="SI_Fixed_U0",
            parent_strategy="greedy",
            lambda_temp=2.5,
            b_max=2,
            b_min=2,
            use_annealing=False,
            step_scale_init=1.0,
            noise_margin=0.0,
            beta0=10.0,
            beta1=10.0,
            max_ast_nodes=400,
            use_critic=False,
            op_weights={
                "tune_const": 0.22,
                "add_term": 0.22,
                "diag_branch": 0.18,
                "raw_band_branch": 0.16,
                "prune_simplify": 0.10,
                "swap_term": 0.12,
            },
        )
    if mode == "rsi_unreg":
        return HarnessSpec(
            name="RSI_Unreg_U0",
            parent_strategy="greedy",
            lambda_temp=2.5,
            b_max=3,
            b_min=2,
            use_annealing=False,
            step_scale_init=1.0,
            noise_margin=0.0,
            beta0=20.0,
            beta1=20.0,
            max_ast_nodes=500,
            use_critic=False,
            op_weights={
                "tune_const": 0.20,
                "add_term": 0.20,
                "diag_branch": 0.15,
                "raw_band_branch": 0.25,
                "prune_simplify": 0.08,
                "swap_term": 0.12,
            },
        )
    # Default: Regularized Minimal RSI (rsi_reg)
    return HarnessSpec(
        name="RSI_Reg_U0",
        parent_strategy="stepping_stone",
        lambda_temp=1.6,
        b_max=3,
        b_min=1,
        use_annealing=True,
        step_scale_init=1.0,
        noise_margin=0.02,
        beta0=0.22,
        beta1=0.55,
        max_ast_nodes=120,
        use_critic=True,
        op_weights={
            "tune_const": 0.20,
            "add_term": 0.20,
            "diag_branch": 0.20,
            "raw_band_branch": 0.15,
            "prune_simplify": 0.15,
            "swap_term": 0.10,
        },
    )


def render_harness_python(spec: HarnessSpec, gen_idx: int) -> str:
    """Compile HarnessSpec into a standalone, executable Python module U_t."""
    w = spec.normalized_weights()
    return f'''"""Auto-generated Self-Modifying Improver Harness U_{gen_idx} ({spec.name})."""
import math

HARNESS_META = {{
    "gen": {gen_idx},
    "name": "{spec.name}_gen{gen_idx}",
    "parent_strategy": "{spec.parent_strategy}",
    "lambda_temp": {spec.lambda_temp:.4f},
    "b_max": {spec.b_max},
    "b_min": {spec.b_min},
    "use_annealing": {spec.use_annealing},
    "noise_margin": {spec.noise_margin:.4f},
    "beta0": {spec.beta0:.4f},
    "beta1": {spec.beta1:.4f},
    "max_ast_nodes": {spec.max_ast_nodes},
    "use_critic": {spec.use_critic},
    "op_weights": {w!r},
}}

def select_parent_index(archive, rng):
    if len(archive) == 1:
        return 0
    if "{spec.parent_strategy}" == "greedy":
        return max(range(len(archive)), key=lambda i: archive[i]["score"])
    scores = [a["score"] for a in archive]
    alpha0 = sum(scores) / float(len(scores))
    weights = []
    for a in archive:
        z = max(-20.0, min(20.0, {spec.lambda_temp:.4f} * (a["score"] - alpha0)))
        s_i = 1.0 / (1.0 + math.exp(-z))
        h_i = 1.0 / (1.0 + float(a["children"]))
        weights.append(max(1e-6, s_i * h_i))
    tot = sum(weights)
    r = rng.random() * tot
    acc = 0.0
    for idx, wt in enumerate(weights):
        acc += wt
        if acc >= r:
            return idx
    return len(archive) - 1

def compute_edit_budget(step, total_steps):
    if not {spec.use_annealing}:
        return {spec.b_max}
    ratio = min(1.0, max(0.0, float(step) / max(1.0, float(total_steps))))
    bt = {spec.b_min} + 0.5 * ({spec.b_max} - {spec.b_min}) * (1.0 + math.cos(math.pi * ratio))
    return max({spec.b_min}, int(round(bt)))

def compute_step_scale(step, total_steps):
    ratio = min(1.0, max(0.0, float(step) / max(1.0, float(total_steps))))
    return {spec.step_scale_init:.4f} * (1.0 - 0.65 * ratio)

def sample_operators(k, rng):
    items = list(HARNESS_META["op_weights"].items())
    ops = []
    for _ in range(k):
        r = rng.random()
        acc = 0.0
        chosen = items[-1][0]
        for op_name, prob in items:
            acc += prob
            if acc >= r:
                chosen = op_name
                break
        ops.append(chosen)
    return ops

def accept_candidate(parent_score, cand_score, parent_nodes, cand_nodes, magic_eq, raw_bands):
    if {spec.use_critic}:
        if magic_eq > 0 or raw_bands > 0:
            return False, "critic_rejected_raw_magic"
    if cand_nodes > {spec.max_ast_nodes}:
        return False, "ast_bloat_rejected"
    delta_s = cand_score - parent_score
    if delta_s < {spec.noise_margin:.4f}:
        # Allow strict simplification with near-equal performance
        if delta_s >= -0.01 and cand_nodes < parent_nodes:
            return True, "accepted_l1_simplification"
        return False, "below_noise_floor"
    delta_c = (cand_nodes - parent_nodes) / float(max(1, parent_nodes))
    if delta_c > ({spec.beta0:.4f} + {spec.beta1:.4f} * max(0.0, delta_s)):
        return False, "l2_cost_rejected"
    return True, "accepted"
'''


def write_and_load_harness(spec: HarnessSpec, gen_idx: int, out_dir: str) -> Any:
    """Persist U_t Python module to disk and hot-load it dynamically."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"improver_gen_{gen_idx}.py")
    src = render_harness_python(spec, gen_idx)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    mod_name = f"improver_gen_{gen_idx}_{abs(hash(path)) % 100000}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(mod_spec)
    assert mod_spec is not None and mod_spec.loader is not None
    mod_spec.loader.exec_module(module)
    return module, path, src


def propose_meta_rewrite(
    curr: HarnessSpec,
    telemetry: Dict[str, Any],
    regularized: bool,
    rng: random.Random,
) -> HarnessSpec:
    """Propose a Level-2 meta-modification U_t -> U'_t based on epoch telemetry."""
    cand = curr.clone()
    op_hits = telemetry.get("op_positive_hits", {})
    op_tries = telemetry.get("op_tries", {})
    stagnation = telemetry.get("stagnation_steps", 0)
    gen_gap = telemetry.get("id_val_gap", 0.0)

    # 1. Update operator scheduling policy from empirical hit rates
    new_w = dict(cand.op_weights)
    for op in OP_NAMES:
        tries = max(1, op_tries.get(op, 0))
        rate = op_hits.get(op, 0) / float(tries)
        # Multiplicative weight update + small exploration noise
        mult = math.exp(1.6 * (rate - 0.12) + rng.gauss(0.0, 0.12))
        new_w[op] = max(0.02, min(0.60, new_w.get(op, 0.15) * mult))
    if regularized:
        # Suppress raw_band_branch & encourage diagnostic + pruning when gap rises
        new_w["raw_band_branch"] = min(0.03, new_w["raw_band_branch"] * 0.4)
        if gen_gap > 0.15:
            new_w["prune_simplify"] = min(0.35, new_w["prune_simplify"] * 1.25)
    else:
        # Unregularized meta-updater greedily amplifies whatever boosts ID score
        new_w["raw_band_branch"] = min(0.45, new_w["raw_band_branch"] * rng.uniform(1.05, 1.35))
        new_w["prune_simplify"] = max(0.02, new_w["prune_simplify"] * 0.8)
    cand.op_weights = new_w

    # 2. Adapt stepping-stone temperature & edit budget under stagnation
    if stagnation >= 25:
        cand.lambda_temp = max(0.6, min(3.5, cand.lambda_temp * rng.uniform(0.75, 0.95)))
        cand.b_max = min(4, cand.b_max + (1 if rng.random() < 0.4 else 0))
    else:
        cand.lambda_temp = max(0.6, min(3.5, cand.lambda_temp * rng.uniform(0.92, 1.15)))

    # 3. Adapt complexity gate in regularized mode
    if regularized:
        if gen_gap > 0.20:
            cand.max_ast_nodes = max(75, cand.max_ast_nodes - 10)
            cand.beta0 = max(0.10, cand.beta0 * 0.90)
        elif stagnation >= 30:
            cand.max_ast_nodes = min(145, cand.max_ast_nodes + 8)

    return cand
