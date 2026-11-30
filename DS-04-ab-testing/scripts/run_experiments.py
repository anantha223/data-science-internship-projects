"""Writes sample CSVs and results/results.json from simulated data."""
import json, pathlib, sys
import numpy as np
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "backend"))
from ab import causal, frequentist, sequential, simulate
from ab.bayesian import bayes_ab

data = {"ab": simulate.ab_binary(), "observational": simulate.observational(),
        "did": simulate.did(), "panel": simulate.panel()}
for name, df in data.items():
    df.to_csv(root / "sample_data" / f"{name}.csv", index=False)
ab = data["ab"]
a, b = (ab.loc[ab.group == g, "converted"].to_numpy() for g in ("control", "treatment"))
obs = (data["observational"], "treated", "outcome", ["age", "income"])
seq = sequential.msprt(a, b)
rng, trials = np.random.default_rng(10), 1000
naive = safe = 0
for _ in range(trials):
    x, y = rng.binomial(1, .1, 5000), rng.binomial(1, .1, 5000)
    naive += any(frequentist.chi_square(x[:k], y[:k])["p_value"] < .05 for k in range(500, 5001, 500))
    safe += sequential.msprt(x, y)["significant"]
syn = causal.synthetic_control(data["panel"], "unit", "time", "outcome", "unit_00", 45)
syn.pop("series")
seq.pop("path")
out = {"true_effects": {"ab": .02, "observational": 2, "did": 3, "synthetic_control": -5},
       "ttest": frequentist.t_test(a, b), "chisquare": frequentist.chi_square(a, b),
       "sequential": seq, "bayesian": bayes_ab(a, b), "psm": causal.psm(*obs),
       "dowhy": causal.dowhy_estimate(*obs), "econml": causal.econml_dml(*obs),
       "did": causal.diff_in_diff(data["did"], "group", "post", "outcome", "unit"),
       "synthetic_control": syn,
       "aa_false_positive_rate": {"trials": trials, "naive_peeking_10_looks": naive / trials,
                                  "msprt_50_looks": safe / trials}}
(root / "results" / "results.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
