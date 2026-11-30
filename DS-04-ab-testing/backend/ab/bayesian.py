"""Bayesian A/B analysis with PyMC."""
import numpy as np
import pymc as pm


def bayes_ab(control, treatment, draws=1000, seed=42):
    a, b = np.asarray(control, float), np.asarray(treatment, float)
    binary = set(np.unique(np.r_[a, b])) <= {0.0, 1.0}
    with pm.Model():
        if binary:
            p = pm.Beta("m", 1, 1, shape=2)
            pm.Binomial("y", n=np.array([len(a), len(b)]), p=p,
                        observed=np.array([int(a.sum()), int(b.sum())]))
        else:
            pooled = np.r_[a, b]
            mu0, sd = pooled.mean(), pooled.std(ddof=1)
            if sd == 0:
                raise ValueError("outcome has no variation")
            mu = pm.Normal("m", mu0, 10 * sd, shape=2)
            sigma = pm.HalfNormal("sigma", 2 * sd, shape=2)
            # Likelihood of the sample means (normal approximation for large samples).
            pm.Normal("ybar", mu, sigma / np.sqrt(np.array([len(a), len(b)])),
                      observed=np.array([a.mean(), b.mean()]))
            # Sample standard deviations inform sigma.
            pm.Normal("s", sigma, sigma / np.sqrt(2 * (np.array([len(a), len(b)]) - 1)),
                      observed=np.array([a.std(ddof=1), b.std(ddof=1)]))
        trace = pm.sample(draws, tune=1000, chains=2, cores=1, random_seed=seed,
                          progressbar=False, target_accept=0.9)
    m = trace.posterior["m"].values.reshape(-1, 2)
    diff = m[:, 1] - m[:, 0]
    return {"prob_b_beats_a": float((diff > 0).mean()), "effect": float(diff.mean()),
            "ci": [float(np.quantile(diff, .025)), float(np.quantile(diff, .975))],
            "expected_loss_if_ship_b": float(np.maximum(-diff, 0).mean()), "n": [len(a), len(b)]}
