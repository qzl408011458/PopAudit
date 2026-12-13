"""Scenario-local horizon-aware budget scale v(H) (manuscript Eq. volatility-budget, revision 2026-11-30).

    v(H) = ||sigma(H)||_2 / ||sigma(H0)||_2 - 1,      H0 = 5 (reference horizon of B0)

for each audited scenario S_H = (state, year).  sigma(H) is the scenario's own Layer-2 scale
(layer2_target_summary.csv, column `sigma`; identical for every prior of the scenario), and
sigma(H0) is manuscript Eq. (sigma-scale) re-evaluated at H0 for the SAME scenario:
same categories, same historical drift/volatility (backward window from the 2013 base year),
same scenario-reference sampling term and floor:

    sigma_{a,c}(H0) = max{ floor_a, mu_a*H0*|mean_delta| + lambda_a*sqrt(H0)*sd_delta + beta_a*sampling_se },
    mu_a = lambda_a = beta_a = 1 (tab:sigma-calibration).

Replaces the portfolio mean of exp_ii_vH.csv (mean of ||sigma(H)||_2 over Layer-1-passing cases,
relative to 2018), which made a scenario's budget depend on the other audited scenarios.
Guards: (1) Eq. (sigma-scale) at the scenario's own H reproduces the logged sigma; (2) sigma is
identical across the priors of a scenario.
Output: exp_ii_vS.csv (state, year, H, H0, n_components, norm_H, norm_H0, v_H).
"""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
AUD = HERE.parent
H0 = 5
MU = LAM = BETA = 1.0
STATES, YEARS = ("CA", "OH", "TX"), (2018, 2021, 2024)
MODELS = ("bn", "borysov", "ctgan", "flowsyn", "semapop_vae", "tabddpm", "ttvae", "tvae", "wgan_zcr")


def sigma_at(t: pd.DataFrame, H: float) -> np.ndarray:
    raw = (MU * H * t["historical_mean_delta"].abs()
           + LAM * np.sqrt(H) * t["historical_sd_delta"]
           + BETA * t["historical_sampling_se"])
    return np.maximum(t["historical_sigma_floor"].to_numpy(float), raw.to_numpy(float))


rows = []
for st in STATES:
    for y in YEARS:
        tabs = {m: pd.read_csv(AUD / f"layer2_{m}_{st}_{y}" / "layer2_target_summary.csv")
                for m in MODELS if (AUD / f"layer2_{m}_{st}_{y}" / "layer2_target_summary.csv").exists()}
        ref = next(iter(tabs.values()))
        for m, t in tabs.items():                       # guard 2: prior-independent sigma
            assert list(t["target"]) == list(ref["target"]), (st, y, m)
            assert np.allclose(t["sigma"], ref["sigma"], rtol=0, atol=1e-12), (st, y, m)
        H = float(ref["historical_projection_horizon"].iloc[0])
        assert H == y - 2013, (st, y, H)
        assert np.allclose(sigma_at(ref, H), ref["sigma"], rtol=0, atol=1e-12), (st, y)   # guard 1
        nH = float(np.sqrt(np.sum(ref["sigma"].to_numpy(float) ** 2)))
        n0 = float(np.sqrt(np.sum(sigma_at(ref, H0) ** 2)))
        rows.append({"state": st, "year": y, "H": int(H), "H0": H0, "n_components": len(ref),
                     "norm_H": nH, "norm_H0": n0, "v_H": nH / n0 - 1.0})

out = pd.DataFrame(rows)
out.to_csv(HERE / "exp_ii_vS.csv", index=False)
print(out.round(4).to_string(index=False))
