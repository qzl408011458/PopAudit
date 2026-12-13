"""Bodies of Table 3 (tab:graded-evidence) and Table E1 (tab:graded-pairs) and the in-text numbers of the
graded evidence (manuscript Sec. 4.5, 5.3, 6.1, 6.2, App. A.4, E; Supp. S3.6, S3.7, S5).

Reads the outputs of layer2_pvalues.py, calib_analyze.py and calib_neq_interval.py in this folder:
calib_layer1_by_pair.csv, calib_layer1_neq_interval.csv, calib_layer2_by_case.csv, calib_curve_mean.csv,
calib_checkpoint_percentiles.csv, calib_layer1_tolerance_equivalents.csv and layer2_null_by_scenario.csv.
Writes tab_graded_evidence_body.tex (Table 3) and tab_graded_pairs_body.tex (Table E1) next to this script;
captions and column headers are in the manuscript.  Prints the in-text numbers and writes the same lines to
make_graded_tables.log.

Definitions (Eqs. (31)-(35)):
  e_g = n_tr / n_eq,g with n_tr = 40,000; its 95% interval is [n_tr/hi, n_tr/lo] from
  calib_layer1_neq_interval.csv, and an infinite upper limit (lo = 0, below the smallest size n = 100) is
  printed as ">400" (= n_tr/100).
  e_g threshold = n_tr / n at which the mean reference curve (calib_curve_mean.csv, log-log interpolation)
  equals kappa_1,marg = 0.05 or kappa_1,dep = 0.10.
  s_2 = excess_bits of calib_layer2_by_case.csv; Delta chi_H = dchi.
  s_2 threshold = -log2 Pr_0(chi_H >= 5) + log2 p_2^ref (alpha_kappa5_constr; log10p_ref * log2(10)).
  Table 3: geometric mean over CA, OH, TX for e_g and its thresholds, arithmetic mean for s_2 and its
  thresholds.  Groups from L1_accept (pass or fail Layer 1 in every state), in a fixed row order.
  Rounding: two significant digits, integers from 10 on.
Usage: python make_graded_tables.py      [REPO]
"""
import os
import numpy as np
import pandas as pd

G = os.path.dirname(os.path.abspath(__file__))
N_TR = 40000
ST = ["CA", "OH", "TX"]
YR = [2018, 2021, 2024]
LOG2_10 = np.log2(10)
KAPPA = {"marg": ("D_marg", 0.05), "dep": ("D_dep", 0.10)}
ORDER = ["TTVAE", "SemaPop-VAE+", "BN", "TabDDPM", "WGAN-GP-ZCR", "FlowSyn", "CTGAN", "Borysov-VAE", "TVAE"]

L1 = pd.read_csv(f"{G}/calib_layer1_by_pair.csv")
IV = pd.read_csv(f"{G}/calib_layer1_neq_interval.csv")
L2 = pd.read_csv(f"{G}/calib_layer2_by_case.csv")
NS = pd.read_csv(f"{G}/layer2_null_by_scenario.csv")
CV = pd.read_csv(f"{G}/calib_curve_mean.csv")
CP = pd.read_csv(f"{G}/calib_checkpoint_percentiles.csv")
TE = pd.read_csv(f"{G}/calib_layer1_tolerance_equivalents.csv")

acc = L1.groupby("prior").L1_accept.agg(["all", "any"])
PASS = [p for p in ORDER if acc.loc[p, "all"]]
FAIL = [p for p in ORDER if not acc.loc[p, "any"]]
assert len(PASS) + len(FAIL) == len(ORDER) == L1.prior.nunique(), "a prior passes Layer 1 in some states only"


# ---------------------------------------------------------------- formatting (as typeset in the manuscript)
def sig2(v):
    """two significant digits, integers from 10 on; an infinite value is the censored upper limit"""
    if not np.isfinite(v):
        return "$>$400"
    return f"{v:.0f}" if v >= 9.95 else f"{v:.1f}" if v >= 0.995 else f"{v:.2f}"


def num(v, d=1, plus=False):
    s = f"{v:+.{d}f}" if plus else f"{v:.{d}f}"
    if not plus and float(s) == 0:
        s = f"{0:.{d}f}"
    return s.replace("-", "$-$").replace("+", "$+$")


# ---------------------------------------------------------------- quantities
def n_at(st, col, x):
    """n at which the mean reference curve of `col` equals x (log-log interpolation; the curve decreases in n)"""
    c = CV[CV.state == st].sort_values("n")
    return float(np.exp(np.interp(-np.log(x), -np.log(c[col].values), np.log(c.n.values.astype(float)))))


def e_pt(p, st, k):
    return N_TR / L1[(L1.prior == p) & (L1.state == st)].iloc[0][f"n_eq_{k}_num"]


def e_iv(p, st, k):
    r = IV[(IV.prior == p) & (IV.state == st) & (IV.kind == k)].iloc[0]
    return N_TR / r.hi, (N_TR / r.lo if r.lo > 0 else np.inf)


def s2(p, st, y):
    r = L2[(L2.prior == p) & (L2.state == st) & (L2.year == y)].iloc[0]
    return float(r.excess_bits), float(r.dchi)


def thr_e(st, k):
    return N_TR / n_at(st, *KAPPA[k])


def log10p_ref(st, y):
    return float(L2[(L2.state == st) & (L2.year == y)].log10p_ref.iloc[0])


def alpha5(st, y):
    return float(NS[(NS.state == st) & (NS.year == y)].alpha_kappa5_constr.iloc[0])


def thr_s2(st, y):
    return -np.log2(alpha5(st, y)) + log10p_ref(st, y) * LOG2_10


def gm(v):
    return float(np.exp(np.mean(np.log(v))))


# ---------------------------------------------------------------- Table E1 (tab:graded-pairs)
b = []
for lab, grp in [("Pass", PASS), ("Fail", FAIL)]:
    b.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{lab} Layer~1 in every state}}}}\\\\")
    for p in grp:
        for i, st in enumerate(ST):
            c = [f"{sig2(e_pt(p, st, k))} [{sig2(e_iv(p, st, k)[0])}, {sig2(e_iv(p, st, k)[1])}]" for k in ["marg", "dep"]]
            c += [f"{num(s2(p, st, y)[0])} ({num(s2(p, st, y)[1], 2, True)})" for y in YR]
            b.append(f"\\texttt{{{p}}} & {st} & " + " & ".join(c) + (" \\\\*" if i < len(ST) - 1 else " \\\\"))
        b.append("\\addlinespace[1pt]")
b.pop()
b.append("\\midrule")
for st in ST:
    c = [sig2(thr_e(st, "marg")), sig2(thr_e(st, "dep"))] + [num(thr_s2(st, y)) for y in YR]
    b.append(f"\\textit{{Threshold}} & {st} & " + " & ".join(c) + " \\\\")
with open(f"{G}/tab_graded_pairs_body.tex", "w") as fh:
    fh.write("\n".join(b) + "\n")

# ---------------------------------------------------------------- Table 3 (tab:graded-evidence)
t = []
for lab, grp in [("Pass", PASS), ("Fail", FAIL)]:
    t.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{lab} Layer~1 in every state}}}}\\\\")
    for p in grp:
        c = [sig2(gm([e_pt(p, st, k) for st in ST])) for k in ["marg", "dep"]]
        c += [num(np.mean([s2(p, st, y)[0] for st in ST])) for y in YR]
        t.append(f"\\quad\\texttt{{{p}}} & " + " & ".join(c) + " \\\\")
t.append("\\midrule")
c = [sig2(gm([thr_e(st, k) for st in ST])) for k in ["marg", "dep"]] + [num(np.mean([thr_s2(st, y) for st in ST])) for y in YR]
t.append("Threshold & " + " & ".join(c) + " \\\\")
with open(f"{G}/tab_graded_evidence_body.tex", "w") as fh:
    fh.write("\n".join(t) + "\n")

# ---------------------------------------------------------------- in-text numbers
out = []
say = out.append
say("wrote tab_graded_evidence_body.tex (Table 3) and tab_graded_pairs_body.tex (Table E1)")
say(f"Layer-1 groups: pass in every state {PASS}; fail in every state {FAIL}")

a = NS.alpha_kappa5_constr
say("Sec. 4.5, 5.3, Supp. S3.6 (Eq. 33 null, constr): Pr_0(chi_H >= 5) = %.4f to %.4f, i.e. the %.2fth to %.2fth "
    "percentile; surprisal of kappa_2 = %.2f to %.2f bits"
    % (a.min(), a.max(), 100 * (1 - a.max()), 100 * (1 - a.min()), -np.log2(a.max()), -np.log2(a.min())))
say("Supp. S3.6 constrained null: mean %.2f to %.2f, sd %.2f to %.2f; components %d to %d"
    % (NS.mean_constr.min(), NS.mean_constr.max(), NS.sd_constr.min(), NS.sd_constr.max(),
       NS.n_components.min(), NS.n_components.max()))
ai = NS.alpha_kappa5_indep
say("Supp. S3.6 independent-normal comparison: mean %.2f to %.2f, sd %.2f to %.2f, kappa_2 = 5 at the %.1fth to "
    "%.1fth percentile" % (NS.mean_indep.min(), NS.mean_indep.max(), NS.sd_indep.min(), NS.sd_indep.max(),
                            100 * (1 - ai.max()), 100 * (1 - ai.min())))
rel = (NS.alpha_kappa5_constr_mc / NS.alpha_kappa5_constr - 1).abs().max()
say("saddlepoint vs Monte Carlo (2 million draws), Pr_0(chi_H >= 5), constr: max relative difference %.3f" % rel)

say("Sec. 5.3 tolerances as real training samples: kappa_1,marg = 0.05 at %s records, kappa_1,dep = 0.10 at %s"
    % ({s: round(n_at(s, *KAPPA["marg"])) for s in ST}, {s: round(n_at(s, *KAPPA["dep"])) for s in ST}))
say("  (calib_layer1_tolerance_equivalents.csv: marg %s, dep %s)"
    % (TE.set_index("state")["n_at_kappa_marg_0.05"].to_dict(), TE.set_index("state")["n_at_kappa_dep_0.10"].to_dict()))
say("Sec. 5.3 / Table E1 e_g thresholds per state: marg %s, dep %s; Table 3 averages %s / %s"
    % ({s: sig2(thr_e(s, "marg")) for s in ST}, {s: sig2(thr_e(s, "dep")) for s in ST},
       sig2(gm([thr_e(s, "marg") for s in ST])), sig2(gm([thr_e(s, "dep") for s in ST]))))

CLOSEST = ["TTVAE", "SemaPop-VAE+", "BN"]          # the priors closest to real data, as named in Sec. 6.1
for p in CLOSEST:
    say("Sec. 6.1 average ratios (Table 3, e_g) of %s: marg %s, dep %s"
        % (p, sig2(gm([e_pt(p, s, "marg") for s in ST])), sig2(gm([e_pt(p, s, "dep") for s in ST]))))
others = [p for p in PASS if p not in CLOSEST]
ratios = [gm([e_pt(p, s, k) for s in ST]) for p in others for k in ["marg", "dep"]]
say("Sec. 6.1 average ratios of the other Layer-1-passing priors %s: %s to %s" % (others, sig2(min(ratios)), sig2(max(ratios))))

sc = pd.DataFrame([{"state": s, "year": y, "bits": -log10p_ref(s, y) * LOG2_10} for s in ST for y in YR])
say("Sec. 6.1 scenario surprisal of real 2013 data (bits, -log2 p_2^ref): "
    + "; ".join(f"{y}: {g.bits.min():.2f} to {g.bits.max():.2f}" for y, g in sc.groupby("year")))
say("Sec. 6.1 Ohio TabDDPM: 2018 threshold %s, s_2 %s; 2024 threshold %s, s_2 %s"
    % (num(thr_s2("OH", 2018)), num(s2("TabDDPM", "OH", 2018)[0]), num(thr_s2("OH", 2024)), num(s2("TabDDPM", "OH", 2024)[0])))
say("Table E1 examples: TabDDPM OH e_g,marg %s [%s, %s]; TTVAE CA e_g,marg %s [%s, %s]"
    % ((sig2(e_pt("TabDDPM", "OH", "marg")),) + tuple(sig2(v) for v in e_iv("TabDDPM", "OH", "marg"))
       + (sig2(e_pt("TTVAE", "CA", "marg")),) + tuple(sig2(v) for v in e_iv("TTVAE", "CA", "marg"))))

nmax = L1[["n_eq_marg_num", "n_eq_dep_num"]].max().max()
say("Sec. 6.2 largest real-data-equivalent size n_tr/e_g = n_eq: %.0f records" % nmax)
bn = L1[L1.prior == "BN"]
say("Supp. S5 BN n_eq: marginal %.0f to %.0f, dependency %.0f to %.0f records"
    % (bn.n_eq_marg_num.min(), bn.n_eq_marg_num.max(), bn.n_eq_dep_num.min(), bn.n_eq_dep_num.max()))

ref21 = L2[L2.year == 2021].drop_duplicates("state").set_index("state").chi_real40k_mean
say("Supp. S3.7 chi_H^ref in 2021: " + ", ".join(f"{s} {ref21[s]:.2f}" for s in ST))

pcols = ["pct_D_marg", "pct_D_dep"]
say("App. A.4 split checks: percentiles of the train/val/train+val discrepancies %.3f to %.3f"
    % (CP[pcols].min().min(), CP[pcols].max().max()))
tt = L1[L1.prior == "TTVAE"][["p_marg_vs_40k", "p_dep_vs_40k"]]
say("App. A.4 TTVAE positive control: Monte Carlo p-values against the 1,000 draws at n_tr: %.3f to %.3f"
    % (tt.min().min(), tt.max().max()))
cens = int((IV.lo == 0).sum())
say("App. A.4 censored upper limits of e_g (>400): %d of %d intervals" % (cens, len(IV)))

with open(f"{G}/make_graded_tables.log", "w") as fh:
    fh.write("\n".join(out) + "\n")
print("\n".join(out))
