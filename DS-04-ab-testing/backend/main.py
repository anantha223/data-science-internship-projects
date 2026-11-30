import io
import json

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ab import causal, frequentist, power, sequential
from ab.conclusions import conclude

MAX_BYTES, MAX_ROWS = 10_000_000, 200_000
app = FastAPI(title="A/B Testing and Causal Inference Tool")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])


class PowerIn(BaseModel):
    metric: str = Field(pattern="^(proportion|mean)$")
    mde: float
    baseline: float = 0.0
    std: float | None = None
    alpha: float = Field(0.05, gt=0, lt=1)
    power: float = Field(0.8, gt=0, lt=1)
    n_per_group: int | None = Field(None, ge=2)


class CorrectionIn(BaseModel):
    p_values: list[float] = Field(min_length=1)
    method: str = Field("bh", pattern="^(bh|bonferroni)$")
    alpha: float = Field(0.05, gt=0, lt=1)


@app.post("/api/power")
def power_endpoint(q: PowerIn):
    try:
        kw = dict(metric=q.metric, mde=q.mde, baseline=q.baseline, std=q.std, alpha=q.alpha)
        if q.n_per_group:
            return {"power": power.achieved_power(n_per_group=q.n_per_group, **kw)}
        return {"n_per_group": power.sample_size(power=q.power, **kw)}
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/correct")
def correct_endpoint(q: CorrectionIn):
    if any(not 0 <= p <= 1 for p in q.p_values):
        raise HTTPException(422, "p-values must be between 0 and 1")
    return frequentist.correct_pvalues(q.p_values, q.method, q.alpha)


def _need(params, key):
    if params.get(key) in (None, "", []):
        raise ValueError(f"missing setting: {key}")
    return params[key]


def run_method(method, df, params):
    def columns(*keys):
        names = [_need(params, k) for k in keys]
        for name in names:
            if name not in df.columns:
                raise ValueError(f"column not found: {name}")
        return names

    if method in ("ttest", "chisquare", "sequential", "bayesian"):
        g, y = columns("group", "outcome")
        labels = df[g].astype(str)
        a_name, b_name = str(_need(params, "control")), str(_need(params, "treatment"))
        a = pd.to_numeric(df.loc[labels == a_name, y]).dropna().to_numpy()
        b = pd.to_numeric(df.loc[labels == b_name, y]).dropna().to_numpy()
        if len(a) < 2 or len(b) < 2 or a_name == b_name:
            raise ValueError("check the control and treatment labels")
        if method == "bayesian":
            from ab.bayesian import bayes_ab
            return bayes_ab(a, b)
        fn = {"ttest": frequentist.t_test, "chisquare": frequentist.chi_square,
              "sequential": sequential.msprt}[method]
        return fn(a, b)
    if method == "did":
        g, post, y = columns("group", "post", "outcome")
        unit = params.get("unit") or None
        if unit and unit not in df.columns:
            raise ValueError(f"column not found: {unit}")
        return causal.diff_in_diff(df, g, post, y, unit)
    if method == "synthetic_control":
        u, t, y = columns("unit", "time", "outcome")
        return causal.synthetic_control(df, u, t, y, _need(params, "treated_unit"),
                                        float(_need(params, "treatment_time")))
    if method in ("psm", "dowhy", "econml"):
        t, y = columns("treatment_col", "outcome")
        covs = [c.strip() for c in str(_need(params, "covariates")).split(",") if c.strip()]
        if any(c not in df.columns for c in covs):
            raise ValueError("a covariate column was not found")
        fn = {"psm": causal.psm, "dowhy": causal.dowhy_estimate, "econml": causal.econml_dml}[method]
        return fn(df, t, y, covs)
    raise ValueError("unknown method")


@app.post("/api/analyze")
def analyze(method: str = Form(...), params: str = Form("{}"), file: UploadFile = File(...)):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "file is larger than 10 MB")
    try:
        df = pd.read_csv(io.BytesIO(raw))
        if len(df) > MAX_ROWS:
            raise ValueError(f"more than {MAX_ROWS} rows")
        result = run_method(method, df, json.loads(params))
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(422, str(e))
    if method == "dowhy":
        text = (f"DoWhy estimate: {result['effect']:.4g}. With shuffled (placebo) treatment it is "
                f"{result['placebo_effect']:.4g}, which should be near zero. This assumes no unmeasured confounding.")
    else:
        text = conclude("psm" if method == "econml" else method, result)
    return {"method": method, "result": result, "conclusion": text}
