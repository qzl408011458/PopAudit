"""95% interval of n_eq,g and e_g (2026-12-02; manuscript App. A.4, the brackets of Table E1).
The interval of n_eq is the set of n at which the prior's discrepancy lies inside the central 95% band of
the two-stage real-sample null at n (log-log interpolation of the 2.5% and 97.5% quantile curves).
lo = 0 means below the smallest size n = 100 (e_g printed as > 400 = 40,000/100)."""
import os, numpy as np, pandas as pd
OUT = os.path.dirname(os.path.abspath(__file__))
null = pd.read_csv(f"{OUT}/calib_null_draws.csv"); two = null[null["mode"] == "two"]
L1 = pd.read_csv(f"{OUT}/calib_layer1_by_pair.csv")
q = two.groupby(["state", "n"]).quantile([0.025, 0.975], numeric_only=True).reset_index().rename(columns={"level_2": "q"})
def inv(st, col, qq, x):
    c = q[(q.state == st) & (q.q == qq)].sort_values("n"); n = c.n.values.astype(float); y = c[col].values
    if x >= y[0]: return 0.0
    if x <= y[-1]: return np.inf
    return float(np.exp(np.interp(-np.log(x), -np.log(y), np.log(n))))
rows = []
for _, r in L1.iterrows():
    for k, col in [("marg", "D_marg"), ("dep", "D_dep")]:
        lo = inv(r.state, col, 0.025, r[col]); hi = inv(r.state, col, 0.975, r[col])
        rows.append({"prior": r.prior, "state": r.state, "kind": k, "n_eq": r[f"n_eq_{k}_num"], "lo": lo, "hi": hi,
                     "rel_lo": lo / r[f"n_eq_{k}_num"] - 1, "rel_hi": hi / r[f"n_eq_{k}_num"] - 1})
d = pd.DataFrame(rows); d.to_csv(f"{OUT}/calib_layer1_neq_interval.csv", index=False)
print(d.round(3).to_string(index=False))
print("median rel half-widths:", d.groupby("kind")[["rel_lo", "rel_hi"]].median().round(3).to_dict())
