"""Deterministic benchmark suites for Minimal Code-RSI experiments.

Provides:
1. Primary domain: Online Bin Packing (ID evolve, meta_val, and 3 held-out OOD suites).
2. Transfer domain: Online Multiprocessor Load Balancing (Makespan minimization)
   for evaluating zero-shot transfer of evolved meta-improver harnesses (U_T).
"""

import math
import random
from typing import Dict, List, Tuple


def _weibull_item(rng: random.Random, cap: int, k: float = 3.0, scale: float = 0.43) -> int:
    u = max(1e-9, 1.0 - rng.random())
    val = int(round(cap * scale * ((-math.log(u)) ** (1.0 / k))))
    return max(5, min(cap - 2, val))


def _gen_bin_instance(rng: random.Random, n_items: int, cap: int, mode: str) -> Tuple[int, List[int]]:
    items: List[int] = []
    if mode == "weibull_id":
        for _ in range(n_items):
            if rng.random() < 0.72:
                items.append(_weibull_item(rng, cap, k=3.2, scale=0.44))
            else:
                items.append(rng.randint(int(cap * 0.14), int(cap * 0.34)))
    elif mode == "ood_bimodal":
        for _ in range(n_items):
            if rng.random() < 0.45:
                items.append(rng.randint(int(cap * 0.52), int(cap * 0.78)))
            else:
                items.append(rng.randint(int(cap * 0.10), int(cap * 0.36)))
    elif mode == "ood_large":
        for _ in range(n_items):
            items.append(_weibull_item(rng, cap, k=2.6, scale=0.39))
    elif mode == "ood_uniform":
        for _ in range(n_items):
            items.append(rng.randint(int(cap * 0.15), int(cap * 0.68)))
    else:
        raise ValueError(f"Unknown bin packing mode: {mode}")
    return cap, items


def build_bin_packing_suites(master_seed: int = 2026) -> Dict[str, List[Tuple[int, List[int]]]]:
    """Build strictly isolated ID, Meta-Val, and 3 OOD Online Bin Packing suites."""
    suites: Dict[str, List[Tuple[int, List[int]]]] = {}
    specs = [
        ("evolve", 12, 120, 100, "weibull_id", 101),
        ("meta_val", 8, 120, 100, "weibull_id", 202),
        ("ood_bimodal", 15, 150, 100, "ood_bimodal", 303),
        ("ood_large", 15, 280, 150, "ood_large", 404),
        ("ood_uniform", 15, 160, 100, "ood_uniform", 505),
    ]
    for name, count, n_items, cap, mode, offset in specs:
        rng = random.Random(master_seed + offset)
        suites[name] = [_gen_bin_instance(rng, n_items, cap, mode) for _ in range(count)]
    return suites


def build_load_balancing_suites(master_seed: int = 2026) -> Dict[str, List[Tuple[int, List[int]]]]:
    """Build Online Multiprocessor Load Balancing (Makespan) suites for meta-transfer."""
    suites: Dict[str, List[Tuple[int, List[int]]]] = {}
    specs = [
        ("evolve", 12, 10, 120, "pareto", 701),
        ("ood_transfer", 18, 14, 220, "mixed", 802),
    ]
    for name, count, n_machines, n_jobs, mode, offset in specs:
        rng = random.Random(master_seed + offset)
        insts: List[Tuple[int, List[int]]] = []
        for _ in range(count):
            jobs: List[int] = []
            for _ in range(n_jobs):
                if mode == "pareto":
                    val = int(round(10.0 * (rng.paretovariate(2.2))))
                    jobs.append(max(5, min(180, val)))
                else:
                    if rng.random() < 0.35:
                        jobs.append(rng.randint(60, 160))
                    else:
                        jobs.append(rng.randint(8, 45))
            insts.append((n_machines, jobs))
        suites[name] = insts
    return suites


def l1_bin_lower_bound(cap: int, items: List[int]) -> int:
    return int(math.ceil(sum(items) / float(cap)))


def l1_makespan_lower_bound(n_machines: int, jobs: List[int]) -> float:
    return max(sum(jobs) / float(n_machines), float(max(jobs)))


# Textbook reference heuristics (Python source strings) for baseline comparison
REFERENCE_BIN_HEURISTICS: Dict[str, str] = {
    "First-Fit": (
        "def score_bin(item, rem, load, cap, n_bins, avg_rem):\n"
        "    return 0.0\n"
    ),
    "Best-Fit": (
        "def score_bin(item, rem, load, cap, n_bins, avg_rem):\n"
        "    return -float(rem - item)\n"
    ),
    "Worst-Fit": (
        "def score_bin(item, rem, load, cap, n_bins, avg_rem):\n"
        "    return float(rem - item)\n"
    ),
    "Exact-Or-Best-Fit": (
        "def score_bin(item, rem, load, cap, n_bins, avg_rem):\n"
        "    after = rem - item\n"
        "    if after == 0:\n"
        "        return 1000.0\n"
        "    return -float(after)\n"
    ),
}

REFERENCE_LB_HEURISTICS: Dict[str, str] = {
    "Greedy-Min-Load": (
        "def score_machine(job, m_load, max_load, avg_load, min_load, m_count):\n"
        "    return -float(m_load)\n"
    ),
    "Balanced-Count-Load": (
        "def score_machine(job, m_load, max_load, avg_load, min_load, m_count):\n"
        "    return -float(m_load) - 2.0 * float(m_count)\n"
    ),
}
