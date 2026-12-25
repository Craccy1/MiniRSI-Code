def score_bin(item, rem, load, cap, n_bins, avg_rem):
    after = rem - item
    after_r = after / float(cap)
    item_r = item / float(cap)
    load_r = load / float(cap)
    avg_r = avg_rem / float(cap)
    score = 0.0
    score += (0.5994) * (1.0 / (after_r + 0.05))
    if 0.036 <= after_r <= 0.171:
        score += (-2.7123)
    return score
