import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ab import causal, frequentist, power, sequential, simulate
from main import app

client = TestClient(app)


def split(df):
    return (df.loc[df.group == "control", "converted"].to_numpy(),
            df.loc[df.group == "treatment", "converted"].to_numpy())


def test_sample_size_reaches_target_power():
    n = power.sample_size("proportion", mde=0.02, baseline=0.10)
    assert power.achieved_power("proportion", 0.02, n, baseline=0.10) >= 0.8
    assert power.sample_size("mean", mde=0.5, std=1) == 64


def test_bad_power_input():
    with pytest.raises(ValueError):
        power.sample_size("proportion", mde=0.5, baseline=0.9)


def test_frequentist_detects_real_effect():
    a, b = split(simulate.ab_binary())
    assert frequentist.t_test(a, b)["p_value"] < 0.05
    assert frequentist.chi_square(a, b)["p_value"] < 0.05


def test_corrections():
    p = [0.01, 0.02, 0.03, 0.04]
    assert frequentist.correct_pvalues(p, "bonferroni")["reject"] == [True, False, False, False]
    assert frequentist.correct_pvalues(p, "bh")["reject"] == [True] * 4


def test_sequential_controls_false_positives():
    rng = np.random.default_rng(0)
    hits = sum(sequential.msprt(rng.binomial(1, .1, 5000), rng.binomial(1, .1, 5000))["significant"]
               for _ in range(500))
    assert hits / 500 <= 0.07


def test_psm_removes_most_confounding():
    r = causal.psm(simulate.observational(), "treated", "outcome", ["age", "income"], n_boot=50)
    assert abs(r["effect"] - 2) < 0.5 < abs(r["naive_difference"] - 2)


@pytest.mark.parametrize("fn", [causal.dowhy_estimate, causal.econml_dml])
def test_library_estimators_recover_effect(fn):
    r = fn(simulate.observational(), "treated", "outcome", ["age", "income"])
    assert abs(r["effect"] - 2) < 0.2


def test_did():
    r = causal.diff_in_diff(simulate.did(), "group", "post", "outcome", "unit")
    assert abs(r["effect"] - 3) < 0.5


def test_synthetic_control():
    r = causal.synthetic_control(simulate.panel(), "unit", "time", "outcome", "unit_00", 45)
    assert abs(r["effect"] + 5) < 1


def test_bayesian():
    from ab.bayesian import bayes_ab
    r = bayes_ab(*split(simulate.ab_binary()))
    assert r["prob_b_beats_a"] > 0.95


def test_api_power_and_upload():
    assert client.post("/api/power", json={"metric": "mean", "mde": .5, "std": 1}).json() == {"n_per_group": 64}
    csv = simulate.ab_binary().to_csv(index=False)
    params = {"group": "group", "outcome": "converted", "control": "control", "treatment": "treatment"}
    r = client.post("/api/analyze", data={"method": "chisquare", "params": json.dumps(params)},
                    files={"file": ("ab.csv", csv)})
    assert r.status_code == 200 and "higher" in r.json()["conclusion"]


def test_api_rejects_bad_column():
    r = client.post("/api/analyze", data={"method": "did", "params": "{}"},
                    files={"file": ("x.csv", "a,b\n1,2\n")})
    assert r.status_code == 422
