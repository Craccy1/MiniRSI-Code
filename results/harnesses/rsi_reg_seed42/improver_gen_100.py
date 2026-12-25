"""Auto-generated Self-Modifying Improver Harness U_100 (RSI_Reg_U0)."""
import math

HARNESS_META = {
    "gen": 100,
    "name": "RSI_Reg_U0_gen100",
    "parent_strategy": "stepping_stone",
    "lambda_temp": 1.2872,
    "b_max": 4,
    "b_min": 1,
    "use_annealing": True,
    "noise_margin": 0.0200,
    "beta0": 0.2200,
    "beta1": 0.5500,
    "max_ast_nodes": 128,
    "use_critic": True,
    "op_weights": {'tune_const': 0.2096, 'add_term': 0.2339, 'diag_branch': 0.2375, 'raw_band_branch': 0.0408, 'prune_simplify': 0.1533, 'swap_term': 0.1248},
}

def select_parent_index(archive, rng):
    if len(archive) == 1:
        return 0
    if "stepping_stone" == "greedy":
        return max(range(len(archive)), key=lambda i: archive[i]["score"])
    scores = [a["score"] for a in archive]
    alpha0 = sum(scores) / float(len(scores))
    weights = []
    for a in archive:
        z = max(-20.0, min(20.0, 1.2872 * (a["score"] - alpha0)))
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
    if not True:
        return 4
    ratio = min(1.0, max(0.0, float(step) / max(1.0, float(total_steps))))
    bt = 1 + 0.5 * (4 - 1) * (1.0 + math.cos(math.pi * ratio))
    return max(1, int(round(bt)))

def compute_step_scale(step, total_steps):
    ratio = min(1.0, max(0.0, float(step) / max(1.0, float(total_steps))))
    return 1.0000 * (1.0 - 0.65 * ratio)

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
    if True:
        if magic_eq > 0 or raw_bands > 0:
            return False, "critic_rejected_raw_magic"
    if cand_nodes > 128:
        return False, "ast_bloat_rejected"
    delta_s = cand_score - parent_score
    if delta_s < 0.0200:
        # Allow strict simplification with near-equal performance
        if delta_s >= -0.01 and cand_nodes < parent_nodes:
            return True, "accepted_l1_simplification"
        return False, "below_noise_floor"
    delta_c = (cand_nodes - parent_nodes) / float(max(1, parent_nodes))
    if delta_c > (0.2200 + 0.5500 * max(0.0, delta_s)):
        return False, "l2_cost_rejected"
    return True, "accepted"
