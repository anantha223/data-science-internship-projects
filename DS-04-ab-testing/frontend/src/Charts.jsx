import React from "react";
const fmt = (v) => Number(v).toPrecision(3);

function Bars({ items }) {
  const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-9);
  return (
    <svg viewBox={`0 0 600 ${items.length * 34}`} role="img" aria-label="Bar chart">
      {items.map((it, k) => (
        <g key={it.label} transform={`translate(0 ${k * 34})`}>
          <text x="0" y="20" fontSize="13">{it.label}</text>
          <rect x="190" y="6" height="20" fill="#2b59c3" width={(Math.abs(it.value) / max) * 330} />
          <text x={196 + (Math.abs(it.value) / max) * 330} y="20" fontSize="12">{fmt(it.value)}</text>
        </g>
      ))}
    </svg>
  );
}

function Lines({ series, names, xLabel }) {
  const all = series.flatMap((s) => s.values);
  const lo = Math.min(...all), hi = Math.max(...all), n = series[0].values.length;
  const pts = (v) => v.map((y, i) => `${50 + (i / Math.max(n - 1, 1)) * 530},${210 - ((y - lo) / (hi - lo || 1)) * 190}`).join(" ");
  return (
    <figure>
      <svg viewBox="0 0 600 240" role="img" aria-label="Line chart">
        <text x="0" y="24" fontSize="11">{fmt(hi)}</text>
        <text x="0" y="214" fontSize="11">{fmt(lo)}</text>
        {series.map((s, i) => (
          <polyline key={i} points={pts(s.values)} fill="none" strokeWidth="2"
            stroke={i ? "#d9622b" : "#2b59c3"} strokeDasharray={i ? "6 4" : ""} />
        ))}
        <text x="300" y="235" fontSize="12">{xLabel}</text>
      </svg>
      <figcaption>{names}</figcaption>
    </figure>
  );
}

export default function Chart({ method, r }) {
  if (method === "synthetic_control")
    return <Lines xLabel="time" names="Solid blue: actual. Dashed orange: synthetic."
      series={[{ values: r.series.map((p) => p.actual) }, { values: r.series.map((p) => p.synthetic) }]} />;
  if (method === "sequential")
    return <Lines xLabel="looks as sample grows" names="Always-valid p-value"
      series={[{ values: r.path.map((p) => p.p_value) }]} />;
  if (method === "did")
    return <Bars items={r.means.map((m) => ({ label: `${m.group ? "treated" : "control"} / ${m.post ? "after" : "before"}`, value: m.mean }))} />;
  if (r.control_mean !== undefined)
    return <Bars items={[{ label: "control mean", value: r.control_mean }, { label: "treatment mean", value: r.treatment_mean }]} />;
  if (method === "psm")
    return <Bars items={Object.keys(r.balance_before).flatMap((c) => [
      { label: `${c} imbalance before`, value: Math.abs(r.balance_before[c]) },
      { label: `${c} imbalance after`, value: Math.abs(r.balance_after[c]) }])} />;
  if (method === "bayesian")
    return <Bars items={[{ label: "P(treatment > control)", value: r.prob_b_beats_a }]} />;
  return null;
}
