def score_bin(item, rem, load, cap, n_bins, avg_rem):
    after = rem - item
    after_r = after / float(cap)
    item_r = item / float(cap)
    load_r = load / float(cap)
    avg_r = avg_rem / float(cap)
    score = 0.0
    score += (1.3255) * (-after_r)
    score += (0.8101) * (-(after_r * (1.0 - after_r)))
    score += (1.1145) * (1.0 / (after_r + 0.05))
    score += (0.8658) * (-(after_r ** 3))
    score += (0.9914) * (load_r * item_r)
    score += (-1.4080) * (-(after_r ** 2))
    score += (-1.2250) * (item_r / (rem / float(cap) + 0.05))
    if abs(after - 29) <= 3:
        score += (1.9548)
    if abs(after - 20) <= 2:
        score += (1.0439)
    if after == 0:
        score += (1.8385)
    if abs(after - 23) <= 2:
        score += (-2.4292)
    if abs(after - 3) <= 3:
        score += (2.0481)
    if after >= 27 and after <= 32 and item >= 23:
        score += (-2.1172)
    if 0.018 <= after_r <= 0.152:
        score += (-2.4568)
    if abs(after - 30) <= 1:
        score += (2.4376)
    if after == 0:
        score += (3.8341)
    if rem >= 45 and rem <= 55:
        score += (2.3201)
    if 0.024 <= after_r <= 0.126:
        score += (-1.2848)
    if abs(after - 12) <= 2:
        score += (-1.1249)
    if after >= 29 and after <= 33 and item >= 45:
        score += (1.9405)
    if 0.021 <= after_r <= 0.14:
        score += (-2.7128)
    if after == 0:
        score += (4.0355)
    if after >= 17 and after <= 20 and item >= 44:
        score += (-2.2701)
    return score
