"""Observational methods. Each rests on assumptions the data alone cannot prove."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _smd(x, t, matched_c=None):
    sd = np.sqrt((x[t == 1].var(axis=0) + x[t == 0].var(axis=0)) / 2)
    other = x[t == 0] if matched_c is None else x[matched_c]
    return (x[t == 1].mean(axis=0) - other.mean(axis=0)) / np.where(sd == 0, 1, sd)


def psm(df, treatment, outcome, covariates, n_boot=200, seed=42):
    """1-nearest-neighbour propensity score matching (with replacement). Estimates the ATT."""
    d = df[[treatment, outcome, *covariates]].dropna()
    x = d[covariates].to_numpy(float)
    t, y = d[treatment].to_numpy(int), d[outcome].to_numpy(float)
    if set(np.unique(t)) != {0, 1}:
        raise ValueError("treatment column must contain both 0 and 1")

    def att(idx):
        xi, ti, yi = x[idx], t[idx], y[idx]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=2000))
        score = model.fit(xi, ti).predict_proba(xi)[:, 1]
        c, tr = np.where(ti == 0)[0], np.where(ti == 1)[0]
        nn = NearestNeighbors(n_neighbors=1).fit(score[c, None])
        match = c[nn.kneighbors(score[tr, None])[1][:, 0]]
        return float((yi[tr] - yi[match]).mean()), match

    everything = np.arange(len(d))
    effect, match = att(everything)
    rng = np.random.default_rng(seed)
    boots = []
    while len(boots) < n_boot:
        idx = rng.integers(0, len(d), len(d))
        if len(np.unique(t[idx])) == 2:
            boots.append(att(idx)[0])
    return {"effect": effect, "ci": [float(q) for q in np.quantile(boots, [.025, .975])],
            "naive_difference": float(y[t == 1].mean() - y[t == 0].mean()),
            "balance_before": dict(zip(covariates, _smd(x, t).round(3).tolist())),
            "balance_after": dict(zip(covariates, _smd(x, t, match).round(3).tolist())),
            "n": [int((t == 0).sum()), int((t == 1).sum())]}


def dowhy_estimate(df, treatment, outcome, covariates, seed=42):
    """DoWhy: identify the effect, estimate it by backdoor regression, then run a placebo test."""
    from dowhy import CausalModel
    d = df[[treatment, outcome, *covariates]].dropna().copy()
    model = CausalModel(d, treatment=treatment, outcome=outcome, common_causes=list(covariates))
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    est = model.estimate_effect(estimand, method_name="backdoor.linear_regression")
    np.random.seed(seed)
    refute = model.refute_estimate(estimand, est, method_name="placebo_treatment_refuter",
                                   placebo_type="permute", num_simulations=50)
    return {"effect": float(est.value), "placebo_effect": float(refute.new_effect)}


def econml_dml(df, treatment, outcome, covariates, seed=42):
    """EconML double machine learning. Average treatment effect with a 95% interval."""
    from econml.dml import LinearDML
    d = df[[treatment, outcome, *covariates]].dropna()
    x = d[list(covariates)].to_numpy(float)
    est = LinearDML(model_y=LinearRegression(), model_t=LogisticRegression(max_iter=2000),
                    discrete_treatment=True, cv=3, random_state=seed)
    est.fit(d[outcome].to_numpy(float), d[treatment].to_numpy(int), X=None, W=x)
    lo, hi = est.ate_interval()
    return {"effect": float(np.ravel(est.ate())[0]),
            "ci": [float(np.ravel(lo)[0]), float(np.ravel(hi)[0])]}


def diff_in_diff(df, group, post, outcome, unit=None):
    """2x2 difference-in-differences. Assumes parallel trends without treatment."""
    d = df[list(dict.fromkeys([c for c in (group, post, outcome, unit) if c]))].dropna()
    for col in (group, post):
        if set(d[col].unique()) != {0, 1}:
            raise ValueError(f"'{col}' must contain both 0 and 1")
    formula = f"Q('{outcome}') ~ Q('{group}') * Q('{post}')"
    model = smf.ols(formula, data=d)
    fit = (model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[unit])[0]})
           if unit else model.fit(cov_type="HC1"))
    term = f"Q('{group}'):Q('{post}')"
    means = d.groupby([group, post])[outcome].mean()
    return {"effect": float(fit.params[term]),
            "ci": [float(v) for v in fit.conf_int().loc[term]],
            "p_value": float(fit.pvalues[term]),
            "means": [{"group": int(g), "post": int(p), "mean": float(v)}
                      for (g, p), v in means.items()]}


def _weights(target, donors):
    k = donors.shape[1]
    scale = max(target.std(), 1e-9)
    res = minimize(lambda w: np.mean(((target - donors @ w) / scale) ** 2), np.full(k, 1 / k),
                   method="SLSQP", bounds=[(0, 1)] * k,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"maxiter": 1000, "ftol": 1e-12})
    if not res.success:
        raise ValueError(f"weight optimisation failed: {res.message}")
    return res.x


def synthetic_control(df, unit, time, outcome, treated_unit, treatment_time):
    """Synthetic control on pre-treatment outcomes, with an in-space placebo test."""
    wide = df.pivot(index=time, columns=unit, values=outcome).sort_index()
    wide.columns = wide.columns.astype(str)
    treated_unit = str(treated_unit)
    if treated_unit not in wide.columns:
        raise ValueError("treated unit not found")
    if wide.isna().any().any():
        raise ValueError("panel must be balanced with no missing values")
    pre = wide.index < treatment_time
    if pre.sum() < 2 or (~pre).sum() < 1 or wide.shape[1] < 3:
        raise ValueError("need 2+ pre periods, 1+ post period and 2+ donor units")

    def run(name, pool):
        w = _weights(wide.loc[pre, name].to_numpy(float), wide.loc[pre, pool].to_numpy(float))
        synth = wide[pool].to_numpy(float) @ w
        gap = wide[name].to_numpy(float) - synth
        ratio = np.sqrt(np.mean(gap[~pre] ** 2)) / max(np.sqrt(np.mean(gap[pre] ** 2)), 1e-9)
        return w, synth, gap, ratio

    donors = [c for c in wide.columns if c != treated_unit]
    w, synth, gap, ratio = run(treated_unit, donors)
    placebo = [run(u, [c for c in donors if c != u])[3] for u in donors]
    p = (1 + sum(r >= ratio for r in placebo)) / (1 + len(placebo))
    return {"effect": float(gap[~pre].mean()), "p_value": float(p),
            "pre_rmse": float(np.sqrt(np.mean(gap[pre] ** 2))),
            "weights": {u: round(float(v), 3) for u, v in zip(donors, w) if v > .001},
            "series": [{"time": t.item() if hasattr(t, "item") else t,
                        "actual": float(a), "synthetic": float(s)}
                       for t, a, s in zip(wide.index, wide[treated_unit], synth)]}
