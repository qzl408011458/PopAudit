"""Graded evidence (2026-12-02; manuscript Sec. 4.5 Eqs. (33)-(34), Sec. 5.3, App. A.4, Supp. S3.6):
Layer-2 evidence as a goodness-of-fit tail probability.

Null H0: the scenario deviation of each audited share is historically typical, i.e. the
standardized residuals z_{a,c} are N(0,1).  Two nulls:
  * 'indep'  : z_{a,c} iid N(0,1)  (the independent-normal comparison of Supplementary S3.6)
               -> sum_c z^2 ~ chi2(|C_a|)
  * 'constr' : Eq. (33), used for every p_2 and Pr_0 in the paper: the deviations of attribute a
               sum to zero (shares sum to one); with d ~ N(0, diag(sigma^2)) conditioned on 1'd = 0,
               Cov(z) = I - u u', u = sigma/||sigma||, so sum_c z^2 ~ chi2(|C_a| - 1) exactly.
chi_H = sum_a X_a / (2|C_a|), X_a independent chi2 -> a sum of independent Gammas
(shape k_a/2, scale 1/|C_a|).  Tail P(chi_H >= x) by Lugannani-Rice saddlepoint
(checked against Monte Carlo).  Observed statistic = ensemble mean chi_H (Layer-2 gate statistic).
Reads only existing audit outputs; writes CSVs next to this script.
"""
import glob, os, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[4])); import popaudit_paths as _PA  # release path bootstrap (see popaudit_paths.py)

BASE = _PA.R("/main_experiments/audits_v3")
OUT = os.path.dirname(os.path.abspath(__file__))
cert = pd.read_csv(f"{BASE}/PAPER_xstate_v3/xstate_certificate_all.csv")

def comps(state, year):
    # positive-target components of the scenario (identical across priors); take bn's
    t = pd.read_csv(f"{BASE}/layer2_bn_{state}_{year}/layer2_target_summary.csv")
    t = t[t.target_m > 0]
    return t

def gamma_params(t, constrained):
    k = t.groupby("attr").size()           # |C_a|
    shapes = ((k - 1) if constrained else k) / 2.0
    scales = 1.0 / k
    return shapes.values.astype(float), scales.values.astype(float)

def K(tt, a, s):   return np.sum(-a * np.log1p(-s * tt))
def K1(tt, a, s):  return np.sum(a * s / (1 - s * tt))
def K2(tt, a, s):  return np.sum(a * s**2 / (1 - s * tt)**2)

def sf_saddle(x, a, s):
    mean = np.sum(a * s)
    if abs(x - mean) < 1e-6 * mean:
        x = mean * (1 + 1e-6)
    tmax = 1.0 / s.max()
    th = brentq(lambda t: K1(t, a, s) - x, -1e6, tmax * (1 - 1e-12))
    w = np.sign(th) * np.sqrt(2 * (th * x - K(th, a, s)))
    u = th * np.sqrt(K2(th, a, s))
    # Lugannani-Rice, in log space for tiny tails
    if w > 8:
        logp = norm.logsf(w) + np.log(abs(1 + norm.pdf(w) / norm.sf(w) * (1 / u - 1 / w)))
        return float(np.exp(logp)), float(logp / np.log(10))
    p = norm.sf(w) + norm.pdf(w) * (1 / u - 1 / w)
    return float(p), float(np.log10(max(p, 1e-300)))

def sf_mc(x, a, s, n=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    tot = np.zeros(n)
    for ai, si in zip(a, s):
        tot += rng.gamma(ai, si, n)
    return float((tot >= x).mean())

# --- sanity: recompute chi_bar from per-realization shares for a few cases
def chi_bar_recompute(model, state, year):
    t = pd.read_csv(f"{BASE}/layer2_{model}_{state}_{year}/layer2_target_summary.csv")
    t = t[t.target_m > 0]
    pr = pd.read_csv(f"{BASE}/layer2_{model}_{state}_{year}/layer2_per_realization_weights.csv")
    kk = t.groupby("attr").size()
    chis = []
    for _, row in pr.iterrows():
        z = (row[t.target].values.astype(float) - t.target_m.values) / t.sigma.values
        chis.append(sum((z[(t.attr == a).values] ** 2).sum() / (2 * kk[a]) for a in kk.index))
    return float(np.mean(chis))

rows_scen, rows_case = [], []
for (st, yr), g in cert.groupby(["state", "year"]):
    t = comps(st, yr)
    nC = len(t)
    res = {"state": st, "year": yr, "n_components": nC}
    for lab, con in [("indep", False), ("constr", True)]:
        a, s = gamma_params(t, con)
        res[f"mean_{lab}"] = float(np.sum(a * s))
        res[f"sd_{lab}"] = float(np.sqrt(np.sum(a * s * s)))
        p5, _ = sf_saddle(5.0, a, s)
        res[f"alpha_kappa5_{lab}"] = p5
        res[f"alpha_kappa5_{lab}_mc"] = sf_mc(5.0, a, s)
    rows_scen.append(res)
    for _, c in g.iterrows():
        x = float(c.L2_chi_H)
        r = {"state": st, "year": yr, "model": c.model, "chi_bar": x, "cutoff": c.L2_cutoff,
             "L2_accept": c.L2_accept, "first_fail": c.first_fail, "VALID": c.VALID,
             "r2_ratio": (x - (c.L2_cutoff - 5.0)) / 5.0}
        for lab, con in [("indep", False), ("constr", True)]:
            a, s = gamma_params(t, con)
            p, lp = sf_saddle(x, a, s)
            r[f"p2_{lab}"] = p; r[f"log10p2_{lab}"] = lp
        rows_case.append(r)

scen = pd.DataFrame(rows_scen); case = pd.DataFrame(rows_case)
scen.to_csv(f"{OUT}/layer2_null_by_scenario.csv", index=False)
case.to_csv(f"{OUT}/layer2_pvalues_by_case.csv", index=False)

# checks
chk = []
for m, st, yr in [("bn", "CA", 2018), ("ttvae", "OH", 2021), ("flowsyn", "TX", 2024), ("tabddpm", "CA", 2024)]:
    rc = chi_bar_recompute(m, st, yr)
    cv = float(cert[(cert.model == m) & (cert.state == st) & (cert.year == yr)].L2_chi_H.iloc[0])
    chk.append((m, st, yr, round(rc, 4), cv))
# saddlepoint vs MC at moderate tails
t = comps("OH", 2021); a, s = gamma_params(t, True)
sv = [(x, sf_saddle(x, a, s)[0], sf_mc(x, a, s, 4_000_000, 1)) for x in (4.0, 5.0, 5.81, 6.5)]
print("chi_bar recompute vs certificate:", chk)
print("saddle vs MC (OH 2021, constrained):", [(x, f"{p:.3e}", f"{q:.3e}") for x, p, q in sv])
print(scen.round(4).to_string())
