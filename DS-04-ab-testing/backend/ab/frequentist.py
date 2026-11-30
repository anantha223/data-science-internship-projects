import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def _clean(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        raise ValueError("each group needs at least 2 observations")
    return x


def t_test(control, treatment, alpha=0.05):
    """Welch's t-test (does not assume equal variances)."""
    a, b = _clean(control), _clean(treatment)
    res = stats.ttest_ind(b, a, equal_var=False)
    ci = res.confidence_interval(1 - alpha)
    return {"control_mean": float(a.mean()), "treatment_mean": float(b.mean()),
            "effect": float(b.mean() - a.mean()), "ci": [float(ci.low), float(ci.high)],
            "p_value": float(res.pvalue), "n": [len(a), len(b)]}


def chi_square(control, treatment, alpha=0.05):
    """Chi-square test for 0/1 outcomes, with a Wald interval for the difference."""
    a, b = _clean(control), _clean(treatment)
    if not set(np.unique(np.r_[a, b])) <= {0.0, 1.0}:
        raise ValueError("chi-square needs a 0/1 outcome")
    table = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
    if (table.sum(axis=0) == 0).any():
        raise ValueError("outcome has only one value, so the test is undefined")
    chi2, p, _, expected = stats.chi2_contingency(table, correction=False)
    pa, pb = a.mean(), b.mean()
    se = np.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
    z = stats.norm.ppf(1 - alpha / 2)
    return {"control_mean": float(pa), "treatment_mean": float(pb), "effect": float(pb - pa),
            "ci": [float(pb - pa - z * se), float(pb - pa + z * se)], "p_value": float(p),
            "chi2": float(chi2), "low_expected_count": bool((expected < 5).any()),
            "n": [len(a), len(b)]}


def correct_pvalues(p_values, method="bh", alpha=0.05):
    name = {"bonferroni": "bonferroni", "bh": "fdr_bh"}[method]
    reject, adjusted, _, _ = multipletests(p_values, alpha=alpha, method=name)
    return {"adjusted": [float(p) for p in adjusted], "reject": [bool(r) for r in reject]}
