"""Simulated data with a known true effect, so estimates can be checked."""
import numpy as np
import pandas as pd


def ab_binary(n=10000, p_a=0.10, p_b=0.12, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"group": ["control"] * n + ["treatment"] * n,
                         "converted": np.r_[rng.binomial(1, p_a, n), rng.binomial(1, p_b, n)]})


def observational(n=3000, effect=2.0, seed=2):
    """Age and income drive both treatment uptake and the outcome (confounding)."""
    rng = np.random.default_rng(seed)
    age, income = rng.normal(0, 1, n), rng.normal(0, 1, n)
    t = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * age + 0.6 * income - 0.4))))
    y = 10 + effect * t + 1.5 * age + 2.0 * income + rng.normal(0, 1, n)
    return pd.DataFrame({"treated": t, "outcome": y, "age": age, "income": income})


def did(units=200, effect=3.0, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(units):
        g, base = int(u < units / 2), rng.normal(0, 2)
        for post in (0, 1):
            rows.append((u, g, post, 20 + base + 4 * g + 2 * post + effect * g * post + rng.normal()))
    return pd.DataFrame(rows, columns=["unit", "group", "post", "outcome"])


def panel(donors=15, periods=60, start=45, effect=-5.0, seed=4):
    """Factor model. unit_00 is treated and is a blend of three donors."""
    rng = np.random.default_rng(seed)
    f = np.cumsum(rng.normal(0.5, 1, (periods, 3)), axis=0)
    y = 50 + f @ rng.uniform(0, 1, (3, donors)) + rng.normal(0, .3, (periods, donors))
    target = y[:, :3] @ [0.5, 0.3, 0.2] + rng.normal(0, .3, periods)
    target[start:] += effect
    data = np.column_stack([target, y])
    return pd.DataFrame([(f"unit_{u:02d}", t, data[t, u]) for u in range(donors + 1)
                         for t in range(periods)], columns=["unit", "time", "outcome"])
