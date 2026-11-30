"""Mixture SPRT (Johari et al.): always-valid p-values, so repeated peeking is safe.

Uses a normal approximation with plug-in variance, so early looks with very small
samples are skipped (min_n).
"""
import numpy as np


def msprt(control, treatment, tau=None, alpha=0.05, looks=50, min_n=100):
    a, b = np.asarray(control, float), np.asarray(treatment, float)
    n = min(len(a), len(b))
    if n < min_n:
        raise ValueError(f"need at least {min_n} observations per group")
    if tau is None:
        # Prior scale for the effect: 0.1 standard deviations. Fix before launch in real use.
        tau = 0.1 * np.std(np.r_[a[:min_n], b[:min_n]], ddof=1)
    if tau <= 0:
        raise ValueError("outcome has no variation in the first observations; supply tau")
    p, path, stopped_at = 1.0, [], None
    for k in np.unique(np.linspace(min_n, n, looks).astype(int)):
        x, y = a[:k], b[:k]
        v = (x.var(ddof=1) + y.var(ddof=1)) / k
        if v > 0:
            diff = y.mean() - x.mean()
            log_lr = 0.5 * np.log(v / (v + tau**2)) + tau**2 * diff**2 / (2 * v * (v + tau**2))
            p = min(p, float(np.exp(-log_lr)))
        path.append({"n": int(k), "p_value": p})
        if p <= alpha and stopped_at is None:
            stopped_at = int(k)
    return {"p_value": p, "significant": p <= alpha, "first_significant_n": stopped_at,
            "path": path, "effect": float(b[:n].mean() - a[:n].mean()), "n": [n, n]}
