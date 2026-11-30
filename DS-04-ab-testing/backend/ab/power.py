"""Sample size and power for two-sided, two-sample tests (equal group sizes)."""
import math
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize


def _effect(metric, baseline, mde, std):
    if mde == 0:
        raise ValueError("mde must not be zero")
    if metric == "proportion":
        if not (0 < baseline < 1 and 0 < baseline + mde < 1):
            raise ValueError("baseline and baseline + mde must be between 0 and 1")
        return abs(proportion_effectsize(baseline + mde, baseline)), NormalIndPower()
    if std is None or std <= 0:
        raise ValueError("std must be positive for a mean metric")
    return abs(mde) / std, TTestIndPower()


def sample_size(metric, mde, baseline=0.0, std=None, alpha=0.05, power=0.8):
    es, solver = _effect(metric, baseline, mde, std)
    n = solver.solve_power(effect_size=es, alpha=alpha, power=power, ratio=1.0)
    return math.ceil(n)


def achieved_power(metric, mde, n_per_group, baseline=0.0, std=None, alpha=0.05):
    es, solver = _effect(metric, baseline, mde, std)
    return float(solver.power(es, n_per_group, alpha, ratio=1.0))
