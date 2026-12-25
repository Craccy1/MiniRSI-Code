def score_bin(item, rem, load, cap, n_bins, avg_rem):
    after = rem - item
    after_r = after / float(cap)
    item_r = item / float(cap)
    load_r = load / float(cap)
    avg_r = avg_rem / float(cap)
    score = 0.0
    score += (0.4788) * (1.0 / (after_r + 0.05))
    score += (-0.7725) * (-(after_r ** 2))
    if abs(after - 10) <= 2:
        score += (-2.1660)
    if 0.038 <= after_r <= 0.174:
        score += (-2.0471)
    if after >= 17 and after <= 22 and item >= 20:
        score += (1.6843)
    if after == 0:
        score += (2.9954)
    return score
