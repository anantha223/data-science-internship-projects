import React, { useState } from "react";
import Chart from "./Charts.jsx";

const AB = { group: "group", outcome: "converted", control: "control", treatment: "treatment" };
const OBS = { treatment_col: "treated", outcome: "outcome", covariates: "age,income" };
const METHODS = {
  ttest: ["t-test", AB], chisquare: ["Chi-square", AB], sequential: ["Sequential (mSPRT)", AB],
  bayesian: ["Bayesian (PyMC)", AB], psm: ["Propensity score matching", OBS],
  dowhy: ["DoWhy regression + placebo", OBS], econml: ["EconML double ML", OBS],
  did: ["Difference-in-differences", { group: "group", post: "post", outcome: "outcome", unit: "unit" }],
  synthetic_control: ["Synthetic control", { unit: "unit", time: "time", outcome: "outcome", treated_unit: "unit_00", treatment_time: "45" }],
};

async function call(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
  return body;
}

function Power() {
  const [f, setF] = useState({ metric: "proportion", baseline: "0.10", mde: "0.02", std: "1", alpha: "0.05", power: "0.8" });
  const [out, setOut] = useState("");
  const submit = async (e) => {
    e.preventDefault();
    try {
      const body = { metric: f.metric, mde: +f.mde, baseline: +f.baseline, std: +f.std, alpha: +f.alpha, power: +f.power };
      const r = await call("/api/power", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      setOut(`You need ${r.n_per_group.toLocaleString()} users per group.`);
    } catch (err) { setOut(err.message); }
  };
  return (
    <section>
      <h2>1. Plan: sample size</h2>
      <form onSubmit={submit}>
        <label>Metric<select value={f.metric} onChange={(e) => setF({ ...f, metric: e.target.value })}>
          <option value="proportion">proportion</option><option value="mean">mean</option></select></label>
        {[f.metric === "proportion" ? "baseline" : "std", "mde", "alpha", "power"].map((k) => (
          <label key={k}>{k}<input value={f[k]} onChange={(e) => setF({ ...f, [k]: e.target.value })} /></label>))}
        <button>Calculate</button>
      </form>
      <p>{out}</p>
    </section>
  );
}

export default function App() {
  const [method, setMethod] = useState("chisquare");
  const [params, setParams] = useState(AB);
  const [file, setFile] = useState(null);
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const choose = (m) => { setMethod(m); setParams(METHODS[m][1]); setData(null); setError(""); };
  const run = async (e) => {
    e.preventDefault();
    if (!file) return setError("Choose a CSV file first.");
    setBusy(true); setError(""); setData(null);
    const form = new FormData();
    form.append("method", method); form.append("params", JSON.stringify(params)); form.append("file", file);
    try { setData(await call("/api/analyze", { method: "POST", body: form })); }
    catch (err) { setError(err.message); }
    setBusy(false);
  };

  return (
    <main>
      <h1>A/B Testing and Causal Inference Tool</h1>
      <Power />
      <section>
        <h2>2. Analyze: upload a CSV</h2>
        <form onSubmit={run}>
          <label>CSV file<input type="file" accept=".csv" onChange={(e) => setFile(e.target.files[0])} /></label>
          <label>Method<select value={method} onChange={(e) => choose(e.target.value)}>
            {Object.entries(METHODS).map(([k, [name]]) => <option key={k} value={k}>{name}</option>)}</select></label>
          <div>{Object.keys(params).map((k) => (
            <label key={k}>{k}<input value={params[k]} onChange={(e) => setParams({ ...params, [k]: e.target.value })} /></label>))}</div>
          <button disabled={busy}>{busy ? "Running..." : "Run analysis"}</button>
        </form>
        {error && <p className="error">{error}</p>}
        {data && (<div>
          <h3>Conclusion</h3><p className="conclusion">{data.conclusion}</p>
          <Chart method={data.method} r={data.result} />
          <details><summary>All numbers</summary><pre>{JSON.stringify(data.result, null, 2)}</pre></details>
        </div>)}
      </section>
    </main>
  );
}
