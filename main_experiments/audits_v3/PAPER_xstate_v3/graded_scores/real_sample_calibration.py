"""Reference realizations of the graded evidence (2026-12-02; manuscript Sec. 4.5, App. A.4, Sec. 5.4 E1):
calibrate Layer 1 and Layer 2 against real 2013 samples.

Design (Supplementary S4.1): the train/val/test splits are independent PWGTP-proportional draws
with replacement from the weighted 2013 PUMS.  The full weighted 2013 PUMS person file
(data/pums_states/<S>/historical/person_level_<S>_2013.csv) is resampled in the same way:
  one-stage  : n records ~ PWGTP                         (a real sample of size n; checkpoints)
  two-stage  : n records ~ PWGTP, then N_gen records drawn with replacement from them, averaged
               over K' inner draws  (a "perfect memorizer" of an n-record training sample,
               sampled at the audit size N_gen = N_ref; comparable with a prior's realizations)
Each draw is compared with the FIXED audit reference (testdata_pers.csv):
  Layer 1: D_marg = mean TV over the 7 audit attributes, D_dep = mean TV over the 13 pairs
  Layer 2: chi_H against each scenario (2018/2021/2024) with the audit's targets and sigma
Outputs (CSV, next to this script): calib_null_draws.csv (one row per draw) and calib_checkpoints.csv
(the real splits, the pooled 2013 resample and the weighted 2013 population); the printout is
real_sample_calibration.log.  The per-case quantities (n_eq, Monte Carlo p, Delta chi, s_2) come from
calib_analyze.py.  Every task has its own seed (1000, 1001, ...), so the draws do not depend on the number
of worker processes (POPAUDIT_WORKERS, default 48; every worker loads the state files).
"""
import os, sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[4])); import popaudit_paths as _PA  # release path bootstrap (see popaudit_paths.py)
AUD = _PA.R("/main_experiments/audits_v3")
OUT = os.path.dirname(os.path.abspath(__file__))
ATTRS = ["Age_Group", "Household_Size", "Number_of_children", "Number_of_cars_of_household",
         "Employment_status", "Household_Income_Class", "Commute_Mode"]
PAIRS = [("Household_Size", "Number_of_children"), ("Household_Size", "Number_of_cars_of_household"),
         ("Number_of_children", "Number_of_cars_of_household"), ("Age_Group", "Employment_status"),
         ("Age_Group", "Household_Income_Class"), ("Age_Group", "Commute_Mode"),
         ("Household_Size", "Household_Income_Class"), ("Number_of_children", "Household_Income_Class"),
         ("Number_of_cars_of_household", "Household_Income_Class"), ("Number_of_cars_of_household", "Commute_Mode"),
         ("Employment_status", "Household_Income_Class"), ("Employment_status", "Commute_Mode"),
         ("Household_Income_Class", "Commute_Mode")]
AGE_BINS = [0, 18, 35, 50, 65, 200]; AGE_LABELS = ["0-17", "18-34", "35-49", "50-64", "65+"]
YEARS = [2018, 2021, 2024]
SIZES = [100, 250, 500, 1000, 2500, 5000, 10000, 20000, 40000, 80000, 160000]
B_CURVE, B_MAIN, KIN = 200, 1000, 5

def prep(path, weight=False):
    cols = ["Age"] + ATTRS[1:] + (["PWGTP"] if weight else [])
    df = pd.read_csv(path, usecols=cols, engine="c", low_memory=False)
    age = pd.to_numeric(df["Age"], errors="coerce")
    df["Age_Group"] = pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=False, include_lowest=True).astype(object)
    for c in ATTRS:
        df[c] = df[c].astype(str)
    return df

class State:
    def __init__(self, st):
        d = f"{_PA.DATA}/pums_states/{st}"
        self.src = prep(f"{d}/historical/person_level_{st}_2013.csv", weight=True)
        self.ref = prep(f"{d}/testdata_pers.csv")
        self.train = prep(f"{d}/traindata_pers.csv"); self.val = prep(f"{d}/valdata_pers.csv")
        self.pooled = prep(f"{d}/person_level_2013_{st}.csv")
        frames = [self.src, self.ref, self.train, self.val, self.pooled]
        tgt = {y: pd.read_csv(f"{AUD}/layer2_bn_{st}_{y}/layer2_target_summary.csv") for y in YEARS}
        extra = {a: set() for a in ATTRS}
        for t in tgt.values():
            for a, v in zip(t.attr, t.value):
                extra[a].add(str(v))
        self.cats = {a: sorted(set().union(*[set(f[a]) for f in frames]) | extra[a]) for a in ATTRS}
        self.k = {a: len(self.cats[a]) for a in ATTRS}
        enc = lambda f: np.stack([pd.Categorical(f[a], categories=self.cats[a]).codes for a in ATTRS], 1).astype(np.int64)
        self.C_src, self.C_ref = enc(self.src), enc(self.ref)
        self.C_train, self.C_val, self.C_pool = enc(self.train), enc(self.val), enc(self.pooled)
        w = self.src.PWGTP.values.astype(float); self.cdf = np.cumsum(w) / w.sum()
        self.N_ref = len(self.ref)
        self.ref_stats = self.tables(self.C_ref)
        self.l2 = {}
        for y in YEARS:
            t = tgt[y]; t = t[t.target_m > 0]
            ai = t.attr.map(ATTRS.index).values
            ci = np.array([self.cats[a].index(str(v)) for a, v in zip(t.attr, t.value)])
            kk = t.groupby("attr").size()
            self.l2[y] = (ai, ci, t.target_m.values, t.sigma.values, np.array([1 / (2 * kk[a]) for a in t.attr]))

    def tables(self, C, idx=None):
        X = C if idx is None else C[idx]; n = len(X); out = []
        for j, a in enumerate(ATTRS):
            out.append(np.bincount(X[:, j], minlength=self.k[a]) / n)
        for a, b in PAIRS:
            ja, jb = ATTRS.index(a), ATTRS.index(b)
            out.append(np.bincount(X[:, ja] * self.k[b] + X[:, jb], minlength=self.k[a] * self.k[b]) / n)
        return out

    def stats(self, tabs):
        tv = [0.5 * np.abs(p - q).sum() for p, q in zip(tabs, self.ref_stats)]
        res = {"D_marg": float(np.mean(tv[:7])), "D_dep": float(np.mean(tv[7:]))}
        for y in YEARS:
            ai, ci, m, s, wt = self.l2[y]
            sh = np.array([tabs[a][c] for a, c in zip(ai, ci)])
            res[f"chi_{y}"] = float((wt * ((sh - m) / s) ** 2).sum())
        return res

    def draw(self, rng, n):
        return np.searchsorted(self.cdf, rng.random(n))

_S = {}
def get_state(st):
    if st not in _S: _S[st] = State(st)
    return _S[st]

def task(args):
    st, mode, n, B, seed = args
    S = get_state(st); rng = np.random.default_rng(seed); rows = []
    for b in range(B):
        idx1 = S.draw(rng, n)
        if mode == "one":
            r = S.stats(S.tables(S.C_src, idx1))
        else:
            acc = None
            for _ in range(KIN):
                idx2 = idx1[rng.integers(0, n, S.N_ref)]
                r1 = S.stats(S.tables(S.C_src, idx2))
                acc = r1 if acc is None else {k: acc[k] + r1[k] for k in acc}
            r = {k: v / KIN for k, v in acc.items()}
        rows.append({"state": st, "mode": mode, "n": n, **r})
    return rows

def checkpoints(st):
    S = get_state(st); rows = []
    for lab, C in [("train", S.C_train), ("val", S.C_val), ("train+val", np.vstack([S.C_train, S.C_val])),
                   ("pooled_2013_resample", S.C_pool)]:
        rows.append({"state": st, "split": lab, "n": len(C), **S.stats(S.tables(C))})
    # weighted 2013 population itself (the base-year truth of the design)
    w = S.src.PWGTP.values.astype(float); tabs = []
    for j, a in enumerate(ATTRS):
        tabs.append(np.bincount(S.C_src[:, j], weights=w, minlength=S.k[a]) / w.sum())
    for a, b in PAIRS:
        ja, jb = ATTRS.index(a), ATTRS.index(b)
        tabs.append(np.bincount(S.C_src[:, ja] * S.k[b] + S.C_src[:, jb], weights=w, minlength=S.k[a] * S.k[b]) / w.sum())
    rows.append({"state": st, "split": "weighted_2013_population", "n": len(S.src), **S.stats(tabs)})
    return rows

if __name__ == "__main__":
    tasks, seed = [], 1000
    CH = 50
    for st in ["CA", "OH", "TX"]:
        for n in SIZES:
            B = B_MAIN if n == 40000 else B_CURVE
            for start in range(0, B, CH):
                tasks.append((st, "two", n, min(CH, B - start), seed)); seed += 1
        for n in [10000, 40000, 50000]:
            for start in range(0, B_CURVE, CH):
                tasks.append((st, "one", n, CH, seed)); seed += 1
    with ProcessPoolExecutor(max_workers=int(os.environ.get("POPAUDIT_WORKERS", "48"))) as ex:
        cps = list(ex.map(checkpoints, ["CA", "OH", "TX"]))
        res = list(ex.map(task, tasks, chunksize=1))
    null = pd.DataFrame([r for rr in res for r in rr]); null.to_csv(f"{OUT}/calib_null_draws.csv", index=False)
    cp = pd.DataFrame([r for rr in cps for r in rr]); cp.to_csv(f"{OUT}/calib_checkpoints.csv", index=False)
    print(null.groupby(["state", "mode", "n"]).agg(["mean", "std"]).round(4).to_string())
    print(cp.round(4).to_string())
