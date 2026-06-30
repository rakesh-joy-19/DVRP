#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math


def variance(weights):
    n = len(weights)
    if n == 0:
        return 0.0
    mu = sum(weights) / n
    return sum((w - mu) ** 2 for w in weights) / n


def _make_vector(n, W, Q, num_carriers):
    if not (n <= W <= n * Q):
        raise ValueError(
            f"Infeasible total demand: need n <= W <= n*Q "
            f"({n} <= {W} <= {n * Q})."
        )

    surplus = W - n
    cap = Q - 1

    if surplus == 0:
        return [1] * n

    min_carriers = math.ceil(surplus / cap)
    k = max(min_carriers, min(num_carriers, n))
    k = max(k, 1)

    weights = [1] * n
    base = surplus // k
    rem = surplus - base * k
    for i in range(k):
        extra = base + (1 if i < rem else 0)
        weights[i] = 1 + min(extra, cap)

    placed = sum(weights) - n
    idx = 0
    while placed < surplus and idx < n:
        room = cap - (weights[idx] - 1)
        if room > 0:
            add = min(room, surplus - placed)
            weights[idx] += add
            placed += add
        idx += 1

    weights.sort(reverse=True)
    assert sum(weights) == W, (sum(weights), W)
    assert all(1 <= w <= Q for w in weights)
    return weights


def generate_demand_levels(n, W, Q, carrier_fractions=None):
    if carrier_fractions is None:
        carrier_fractions = [1.0, 0.75, 0.5, 0.3, 0.2, 0.1]

    seen = set()
    raw = []
    for frac in carrier_fractions:
        k = max(1, round(frac * n))
        vec = tuple(_make_vector(n, W, Q, k))
        if vec in seen:
            continue
        seen.add(vec)
        raw.append((vec, k))

    raw.sort(key=lambda t: variance(list(t[0])))

    mu = W / n
    bhatia_davis = (Q - mu) * (mu - 1)

    levels = []
    for i, (vec, k) in enumerate(raw):
        v = list(vec)
        s2 = variance(v)
        s = math.sqrt(s2)
        levels.append({
            "level": i,
            "weights": v,
            "sigma2": round(s2, 4),
            "sigma": round(s, 4),
            "cv": round(s / mu, 4) if mu else 0.0,
            "min_w": min(v),
            "max_w": max(v),
            "total_w": sum(v),
            "n_carriers": k,
        })
    return levels, round(bhatia_davis, 4)


if __name__ == "__main__":
    # quick self-test / demo
    N, TOTAL, CAP = 10, 30, 15
    levels, bd_max = generate_demand_levels(N, TOTAL, CAP)
    print(f"n={N}  W={TOTAL}  Q={CAP}  mu={TOTAL / N:.2f}  "
          f"Bhatia-Davis sigma2_max={bd_max}")
    print("-" * 70)
    for lvl in levels:
        print(f"L{lvl['level']}  sigma2={lvl['sigma2']:>7}  sigma={lvl['sigma']:>6}  "
              f"cv={lvl['cv']:>6}  min={lvl['min_w']:>2}  max={lvl['max_w']:>2}  "
              f"carriers={lvl['n_carriers']:>2}  w={lvl['weights']}")
