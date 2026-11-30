# A/B Testing and Causal Inference Tool

Plan experiments, analyze them, and estimate effects from observational data.

## Architecture
```mermaid
flowchart LR
  U[User] --> R[React front end]
  R -->|JSON / CSV upload| F[FastAPI]
  F --> P[Power: statsmodels]
  F --> A[t-test, chi-square, mSPRT, PyMC]
  F --> C[PSM, DoWhy, EconML, DiD, synthetic control]
  F --> T[Plain-English conclusion] --> R
```

## Setup
Backend (terminal 1):
```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Front end (terminal 2):
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173 and upload a file from `sample_data/`. Interactive API docs: http://localhost:8000/docs.

Tests: `cd backend && python -m pytest`. Reproduce results: `python scripts/run_experiments.py`.

## Features
| Feature | Implementation |
|---|---|
| Sample size and power | statsmodels, equal groups, two-sided |
| Tests | Welch t-test, chi-square |
| Multiple testing | Bonferroni, Benjamini-Hochberg (API only, no screen) |
| Safe peeking | Mixture sequential probability ratio test (mSPRT) |
| Bayesian | PyMC |
| Observational | Propensity matching (own code with scikit-learn), DoWhy regression with placebo check, EconML LinearDML, difference-in-differences (statsmodels) |
| Synthetic control | Constrained least squares (SciPy) with placebo test |

## API
| Endpoint | Input | Output |
|---|---|---|
| `POST /api/power` | JSON: `metric` (proportion/mean), `mde` (absolute), `baseline` or `std`, `alpha`, `power`; optional `n_per_group` | `n_per_group`, or `power` |
| `POST /api/correct` | JSON: `p_values`, `method` (bh/bonferroni), `alpha` | `adjusted`, `reject` |
| `POST /api/analyze` | multipart: `file` (CSV, max 10 MB and 200,000 rows), `method`, `params` (JSON string) | `result`, `conclusion` |

Methods and parameters:
- `ttest`, `chisquare`, `sequential`, `bayesian`: `group`, `outcome`, `control`, `treatment`
- `psm`, `dowhy`, `econml`: `treatment_col` (0/1), `outcome`, `covariates` (comma-separated, numeric)
- `did`: `group` (0/1), `post` (0/1), `outcome`, optional `unit` for clustered errors
- `synthetic_control`: `unit`, `time` (numeric), `outcome`, `treated_unit`, `treatment_time` (first treated period)

## Data
All data is **simulated** (`backend/ab/simulate.py`), so the true effect is known.

| File | Columns |
|---|---|
| `ab.csv` | group, converted |
| `observational.csv` | treated, outcome, age, income |
| `did.csv` | unit, group, post, outcome |
| `panel.csv` | unit, time, outcome (`unit_00` treated from time 45) |

## Results
Test log: `results/test_output.txt`. Full numbers: `results/results.json`. One seeded dataset per method.

| Method | True effect | Estimate |
|---|---|---|
| t-test / chi-square | 0.02 | 0.0147 |
| Bayesian | 0.02 | 0.0147 |
| PSM (naive difference: 4.02) | 2 | 1.988 |
| DoWhy | 2 | 1.993 |
| EconML | 2 | 2.000 |
| Difference-in-differences | 3 | 3.133 |
| Synthetic control | -5 | -4.943 |

A/A simulation (1000 experiments with no real difference):
- Repeated chi-square tests at 10 looks: **16.7%** false positives
- mSPRT at 50 looks: **1.9%** (target: at most 5%)

## Challenges and limitations
- Synthetic control was sensitive to the pre-treatment length. With 30 periods (20 before treatment), the estimate was about -6.2 against a true -5. The simulation now uses 60 periods (45 before), which gives the result above. Short histories need caution.
- The synthetic control placebo p-value cannot go below 1/16 with 15 donors, so it cannot reach 0.05 here.
- The PSM bootstrap interval is approximate; the standard bootstrap is not theoretically valid for nearest-neighbour matching. No caliper is applied, so check overlap and balance.
- The simulated confounders match the model form, which favours the observational methods. Real data will be harder.
- mSPRT uses a normal approximation. Set its prior scale before launch; the default is estimated from the first observations. The A/B arms are compared at equal sample sizes, in file order.
- Bayesian analysis of non-binary outcomes uses a large-sample approximation. The app does not report MCMC diagnostics.
- Not deployed; no authentication or rate limiting. Run locally.

## Screenshots
![Chi-square](screenshots/chisquare.png)
![Propensity score matching](screenshots/psm.png)
![Synthetic control](screenshots/synthetic_control.png)

## Next steps
Test on public real datasets, add overlap plots and MCMC diagnostics, then deploy.
