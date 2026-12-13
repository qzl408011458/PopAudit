"""Graded evidence (2026-12-02; manuscript Sec. 4.5 Eqs. (31) and (35), Sec. 5.3, Sec. 6.1-6.2, App. A.4 checks,
Supp. S3.7): per-case calibrated quantities from the real-sample null.
Layer 1 (per prior-state): Monte Carlo p vs the n=40k two-stage null, real-data-equivalent
sample size n_eq (two-stage mean curve, log-log interpolation), checkpoint percentiles,
n equivalent of the Layer-1 tolerances.
Layer 2 (per case): Delta chi = chi_bar - E[chi_null(40k)], relative Monte Carlo p,
scenario baseline chi of the weighted 2013 population and its absolute p (constrained null),
excess surprisal log2(p_ref / p_prior)."""
import os, sys, numpy as np, pandas as pd
OUT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OUT)
import importlib.util
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[4])); import popaudit_paths as _PA  # release path bootstrap (see popaudit_paths.py)
spec = importlib.util.spec_from_file_location("l2p", f"{OUT}/layer2_pvalues.py")
AUD = _PA.R("/main_experiments/audits_v3")
null = pd.read_csv(f"{OUT}/calib_null_draws.csv"); cp = pd.read_csv(f"{OUT}/calib_checkpoints.csv")
cert = pd.read_csv(f"{AUD}/PAPER_xstate_v3/xstate_certificate_all.csv")
name = {"semapop_vae": "SemaPop-VAE+", "ttvae": "TTVAE", "bn": "BN", "wgan_zcr": "WGAN-GP-ZCR", "ctgan": "CTGAN",
        "flowsyn": "FlowSyn", "borysov": "Borysov-VAE", "tabddpm": "TabDDPM", "tvae": "TVAE"}
two = null[null["mode"] == "two"]; one = null[null["mode"] == "one"]
curve = two.groupby(["state", "n"]).mean(numeric_only=True).reset_index()
curve_sd = two.groupby(["state", "n"]).std(numeric_only=True).reset_index()
curve.to_csv(f"{OUT}/calib_curve_mean.csv", index=False); curve_sd.to_csv(f"{OUT}/calib_curve_sd.csv", index=False)

def n_eq(st, col, x):
    c = curve[curve.state == st].sort_values("n"); n = c.n.values.astype(float); y = c[col].values
    if x >= y[0]: return f"<{int(n[0])}", np.nan
    if x <= y[-1]: return f">{int(n[-1])}", np.nan
    ln, ly = np.log(n), np.log(y)
    v = float(np.exp(np.interp(-np.log(x), -ly, ln)))   # y decreasing in n
    return f"{v:.0f}", v

def mc_p(st, col, x, upper=True, n=40000, df=two):
    z = df[(df.state == st) & (df.n == n)][col].values
    return (1 + (z >= x).sum()) / (len(z) + 1) if upper else (1 + (z <= x).sum()) / (len(z) + 1)

# ---- Layer 1
L1 = []
for (m, st), g in cert.groupby(["model", "state"]):
    c = g.iloc[0]
    r = {"prior": name[m], "state": st, "L1_accept": c.L1_accept, "D_marg": c.L1_marg, "D_dep": c.L1_dep}
    for k, col in [("marg", "D_marg"), ("dep", "D_dep")]:
        s, v = n_eq(st, col, r[col]); r[f"n_eq_{k}"] = s; r[f"n_eq_{k}_num"] = v
        r[f"p_{k}_vs_40k"] = mc_p(st, col, r[col])
        ref = curve[(curve.state == st) & (curve.n == 40000)][col].iloc[0]; r[f"ratio_{k}_vs_40k"] = r[col] / ref
    L1.append(r)
L1 = pd.DataFrame(L1); L1.to_csv(f"{OUT}/calib_layer1_by_pair.csv", index=False)
tol = []
for st in ["CA", "OH", "TX"]:
    tol.append({"state": st, "n_at_kappa_marg_0.05": n_eq(st, "D_marg", 0.05)[0], "n_at_kappa_dep_0.10": n_eq(st, "D_dep", 0.10)[0],
                **{f"E_{col}_40k": curve[(curve.state == st) & (curve.n == 40000)][col].iloc[0] for col in ["D_marg", "D_dep"]},
                **{f"sd_{col}_40k": curve_sd[(curve_sd.state == st) & (curve_sd.n == 40000)][col].iloc[0] for col in ["D_marg", "D_dep"]}})
tol = pd.DataFrame(tol); tol.to_csv(f"{OUT}/calib_layer1_tolerance_equivalents.csv", index=False)
# checkpoints: real splits against the one-stage null of the same size
ck = []
for _, r in cp.iterrows():
    if r.split in ("train", "val", "train+val"):
        z = one[(one.state == r.state) & (one.n == r.n)]
        ck.append({"state": r.state, "split": r.split, "n": r.n, **{f"{col}": r[col] for col in ["D_marg", "D_dep"]},
                   **{f"pct_{col}": float((z[col] <= r[col]).mean()) for col in ["D_marg", "D_dep", "chi_2018", "chi_2021", "chi_2024"]}})
ck = pd.DataFrame(ck); ck.to_csv(f"{OUT}/calib_checkpoint_percentiles.csv", index=False)

# ---- Layer 2
l2p = importlib.util.module_from_spec(spec)
src = open(f"{OUT}/layer2_pvalues.py").read().split("# --- sanity")[0]   # functions only
exec(src, l2p.__dict__)
L2 = []
for _, c in cert.iterrows():
    st, y, x = c.state, int(c.year), float(c.L2_chi_H); col = f"chi_{y}"
    z = two[(two.state == st) & (two.n == 40000)][col].values
    pop = float(cp[(cp.state == st) & (cp.split == "weighted_2013_population")][col].iloc[0])
    t = l2p.comps(st, y); a, s = l2p.gamma_params(t, True)
    p_prior = l2p.sf_saddle(x, a, s); p_ref = l2p.sf_saddle(float(z.mean()), a, s); p_pop = l2p.sf_saddle(pop, a, s)
    L2.append({"prior": name[c.model], "state": st, "year": y, "first_fail": c.first_fail, "VALID": c.VALID,
               "chi_bar": x, "chi_pop2013": pop, "chi_real40k_mean": z.mean(), "chi_real40k_sd": z.std(ddof=1),
               "dchi": x - z.mean(), "dchi_sd_units": (x - z.mean()) / z.std(ddof=1),
               "p_rel_upper": (1 + (z >= x).sum()) / (len(z) + 1),
               "log10p_prior": p_prior[1], "log10p_ref": p_ref[1], "log10p_pop2013": p_pop[1],
               "excess_bits": (p_ref[1] - p_prior[1]) * np.log2(10)})
L2 = pd.DataFrame(L2); L2.to_csv(f"{OUT}/calib_layer2_by_case.csv", index=False)
pd.set_option("display.width", 250)
print(curve.round(4).to_string(index=False)); print(tol.to_string(index=False)); print(ck.round(3).to_string(index=False))
print(L1.round(4).to_string(index=False))
print(L2.sort_values(["year", "state", "chi_bar"]).round(3).to_string(index=False))
