def conclude(method, r):
    """Turn numbers into a careful plain-English sentence."""
    if method == "bayesian":
        return (f"Given the model and priors, the probability that treatment beats control is "
                f"{r['prob_b_beats_a']:.1%}. Estimated difference: {r['effect']:.4g} "
                f"(95% credible interval {r['ci'][0]:.4g} to {r['ci'][1]:.4g}).")
    if method == "sequential":
        verdict = ("There is statistically significant evidence of a difference. You may stop."
                   if r["significant"] else
                   "Not enough evidence yet. Keep collecting data; this does not show the groups are equal.")
        return f"{verdict} Always-valid p-value: {r['p_value']:.4g}."
    if method == "synthetic_control":
        return (f"After treatment, the treated unit differed from its synthetic version by "
                f"{r['effect']:.4g} on average (placebo p = {r['p_value']:.3f}). Check that the "
                f"lines match closely before treatment (pre-period RMSE {r['pre_rmse']:.3g}).")
    ci = f"95% interval {r['ci'][0]:.4g} to {r['ci'][1]:.4g}"
    if method in ("ttest", "chisquare"):
        if r["p_value"] < 0.05:
            way = "higher" if r["effect"] > 0 else "lower"
            return f"Treatment is {way} than control by {abs(r['effect']):.4g} ({ci}; p = {r['p_value']:.4g})."
        return (f"No statistically significant difference was detected (p = {r['p_value']:.4g}; {ci}). "
                "This does not prove the groups are the same.")
    caveat = ("This assumes both groups would have followed parallel trends." if method == "did"
              else "This assumes the listed covariates capture all confounding.")
    clear = "" if r["ci"][0] > 0 or r["ci"][1] < 0 else " The interval includes zero, so the direction is uncertain."
    return f"Estimated effect: {r['effect']:.4g} ({ci}).{clear} {caveat}"
