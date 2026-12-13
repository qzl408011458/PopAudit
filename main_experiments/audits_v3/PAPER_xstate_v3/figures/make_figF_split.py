"""
Split of Figure F (figF_comparison_sensitivity) into two single-panel figures (2026-12-13):
  figF1_reduced_protocols  -> not in the paper (the counts 23/79/54 are the Accepted cases column of Table 5,
                              tab:baseline-counts, Section 6.5)
  figF2_kappa2_sensitivity -> Figure 4 (fig:kappa2-sensitivity), Section 6.4 (valid cases against the Layer-2
                              threshold kappa_2)
Reads the certificate, the per-case Layer-2 target summaries and sensitivity/sensitivity_kappa2_curve.csv
(step 11 of regen_after_g1fix.sh); not run by regen_after_g1fix.sh, step 08b of regen_from_release.sh.
Data, counts and plotting choices are those of figF() in make_figures_v3.py; only the layout changes
(one panel per figure, no panel titles, since the captions carry the description).
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[4])); import popaudit_paths as _PA
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

BASE = Path(_PA.R("/main_experiments/audits_v3")); V3 = BASE/"PAPER_xstate_v3"; FIG = V3/"figures"
CGREEN = "#55a868"
plt.rcParams.update({"font.size":10,"axes.titlesize":11,"axes.grid":False})

d = pd.read_csv(V3/"xstate_certificate_all.csv")
d = d[d.L1_loaded & d.year.notna()].copy(); d["year"]=d.year.astype(int).astype(str)
for _c in ["L1_accept","L2_accept","L3_accept","VALID"]: d[_c]=d[_c].astype(bool)
N_CELLS = len(d)
def l2dir(s,m,y): return BASE/f"layer2_{m}_{s}_{y}"
def save(fig,name): fig.savefig(FIG/"png"/f"{name}.png",dpi=150,bbox_inches="tight"); fig.savefig(FIG/"pdf"/f"{name}.pdf",bbox_inches="tight"); plt.close(fig); print("  wrote",name)
def style(a):
    for sp in ["top","right"]: a.spines[sp].set_visible(False)

# ---- counts, as in figF()
def srmse(r):
    t=pd.read_csv(l2dir(r.state,r.model,r.year)/"layer2_target_summary.csv")
    p,q=t.prior_mean.values,t.target_m.values
    return float(np.sqrt(np.mean((p-q)**2))/(q.mean()+1e-12))
d2=d.copy(); d2["srmse"]=d2.apply(srmse,axis=1)
counts=[int(d.VALID.sum()), int((d2.srmse<=0.30).sum()), int(d.L1_accept.sum())]
s=pd.read_csv(V3/"sensitivity"/"sensitivity_kappa2_curve.csv").sort_values("k2")
k2s=[float(k) for k in s.k2]; vv=[int(n) for n in s.n_valid_total]
d["eta2"]=d.L2_cutoff-5.0; L3=d.L3_accept.fillna(False).astype(bool)
L1=(d.L1_marg<=0.05)&(d.L1_dep<=0.10)&((1-d.L1_support)<=0.30)&(d.L1_invalid<=0.005)
vin=[int((L1&(d.L2_chi_H<=(k2+d.eta2))&L3).sum()) for k2 in k2s]
print(f"cells={N_CELLS}; accepted audit/SRMSE/structural = {counts}")
print(f"kappa_2 curve {dict(zip(k2s,vv))}; inline recount {'MATCH' if vv==vin else 'MISMATCH '+str(vin)}")

# ---- F1: reduced protocols (not in the paper; counts as in Table 5)
fig,ax=plt.subplots(figsize=(5.0,3.4))
PLBL=["Proposed\nthree-layer audit","SRMSE-style marginal\nrule (≤0.30)","Structural-only\nLayer-1 scorecard"]
ax.bar(PLBL,counts,color=[CGREEN,"#7f8c99","#a6a6a6"],width=0.6)
for i,v in enumerate(counts): ax.text(i,v+0.8,str(v),ha="center",fontweight="bold")
ax.set_ylabel(f"Accepted cases (of {N_CELLS})"); ax.tick_params(axis="x",labelsize=8.5); ax.set_ylim(0,N_CELLS+3)
style(ax); save(fig,"figF1_reduced_protocols")

# ---- F2: kappa_2 sensitivity (Figure 4, Section 6.4)
fig,ax2=plt.subplots(figsize=(5.0,3.4))
ax2.plot(k2s,vv,"o-",color="#1f77b4"); ax2.axvline(5.0,color="k",ls="--")
ax2.set_xscale("log"); ax2.xaxis.set_major_locator(FixedLocator(k2s)); ax2.xaxis.set_minor_locator(NullLocator())
ax2.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}"))
ib=k2s.index(5.0)
ax2.text(5.0*1.04,vv[ib]-6,"baseline\n$\\kappa_2$=5.0",fontsize=8.5)
ax2.set_xlabel("$\\kappa_2$ (log scale)"); ax2.set_ylabel("Number of valid cases"); ax2.set_ylim(0,max(vv)+5)
for i,(x,y) in enumerate(zip(k2s,vv)):
    dx,ha=(0.985,"right") if i==ib else (1.0,"center")
    ax2.text(x*dx,y+1.0,str(y),ha=ha,fontsize=8.5)
style(ax2); save(fig,"figF2_kappa2_sensitivity")
