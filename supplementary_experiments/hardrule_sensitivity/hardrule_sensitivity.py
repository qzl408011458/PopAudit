"""Layer 1 under extended hard-rule sets (Supplementary S4.2, Table S13; main Sec. 7.2).

The seven rules of R_hard (layer1.py) are extended by constraints implied by the coding of Table B1, all of
which hold in every 2013 split and every scenario reference:
  ESR    employment status 'Under_16' exactly for persons under 16 (both directions)
  SCH    studenthood 'Under_3' exactly for persons under 3 (both directions)
  JWTR   a commute mode other than 'No_Commute' only for persons at work
  ESRm   two-year margin: 'Under_16' at age 18 or older, or another status under 14
  SCHm   two-year margin: 'Under_3' at age 5 or older, or another status under 1
For each audited prior-state pair (training seed 42, K = 50 realizations) the invalid mass is recomputed per
realization. A case is valid when its other Layer 1 components pass, its invalid mass is at most 0.005, and it
passes Layers 2 and 3 (unchanged, read from the certificate). The selected prior per scenario is the valid
case with the smallest post-projection residual D (tableE_decision_dA.csv), deployed when D <= B0 = 0.30.

Outputs (next to this file): hardrule_reference_check.csv (violation counts in the references, all zero),
hardrule_invalid_mass.csv (per prior-state pair and rule set: mean, min, max over realizations),
hardrule_sensitivity.csv (Table S13 rows) and, via `| tee`, hardrule_sensitivity.log. Read-only otherwise.
Usage: python hardrule_sensitivity.py | tee hardrule_sensitivity.log
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2])); import popaudit_paths as _PA  # release path bootstrap (see popaudit_paths.py)
import glob
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = _PA.R('')
sys.path.insert(0, ROOT)
import layer1 as L1  # noqa: E402

FINAL = _PA.S('/hpo_v3/final')
V3 = _PA.R('/main_experiments/audits_v3/PAPER_xstate_v3')
DATA = _PA.R('/data/pums_states')
OUT = Path(__file__).resolve().parent
TOL, B0 = 0.005, 0.30
STUDY = {'semapop_vae': 'semapop_vae_{st}_train', 'ttvae': 'ttvae_{st}', 'bn': 'bn_pgmpy_{st}',
         'wgan_zcr': 'wgan_zcr_{st}', 'ctgan': 'ctgan_{st}', 'flowsyn': 'flowsyn_{st}', 'borysov': 'borysov_{st}',
         'tabddpm': 'tabddpm_{st}_valsrmse', 'tvae': 'tvae_ref_{st}'}
RULES7 = [L1.rule_age_reasonable_pums, L1.rule_household_size_positive, L1.rule_children_nonnegative,
          L1.rule_cars_reasonable_pums, L1.rule_children_household_consistency, L1.rule_child_not_employed,
          L1.rule_child_not_married]
AT_WORK = ['Civilian_Employed_At_Work', 'Armed_Forces_At_Work']
# rule sets of Table S13, as unions of the components computed in violations()
RULE_SETS = {
    'R7 (main analysis)': ['R7'],
    'R7 + JWTR': ['R7', 'JWTR'],
    'R7 + ESRm + JWTR': ['R7', 'ESRm', 'JWTR'],
    'R7 + ESR': ['R7', 'ESR'],
    'R7 + ESRm + SCHm': ['R7', 'ESRm', 'SCHm'],
    'R7 + ESR + SCH + JWTR': ['R7', 'ESR', 'SCH', 'JWTR'],
    'R7 + ESR (aged 16+ coded under 16 only)': ['R7', 'ESR16'],
}


def violations(df):
    df = df.reset_index(drop=True)
    ok7 = np.ones(len(df), bool)
    for r in RULES7:
        ok7 &= r(df).to_numpy()
    age = pd.to_numeric(df['Age'], errors='coerce').to_numpy()
    esr = df['Employment_status'].astype(str).to_numpy()
    sch = df['Studenthood_status'].astype(str).to_numpy()
    cm = df['Commute_Mode'].astype(str).to_numpy()
    u16, u3 = esr == 'Under_16', sch == 'Under_3'
    return {
        'R7': ~ok7,
        'ESR': ((age >= 16) & u16) | ((age < 16) & ~u16),
        'ESR16': (age >= 16) & u16,
        'ESRm': ((age >= 18) & u16) | ((age < 14) & ~u16),
        'SCH': ((age >= 3) & u3) | ((age < 3) & ~u3),
        'SCHm': ((age >= 5) & u3) | ((age < 1) & ~u3),
        'JWTR': (cm != 'No_Commute') & ~np.isin(esr, AT_WORK),
    }


def invalid_by_set(df):
    v = violations(df)
    return {name: float(np.logical_or.reduce([v[c] for c in comps]).mean()) for name, comps in RULE_SETS.items()}


def run_pair(args):
    model, st = args
    d = f"{FINAL}/{STUDY[model].format(st=st)}"
    ens = glob.glob(f"{d}/*_final_s42/generated_ensembles")
    assert len(ens) == 1, d
    files = sorted(glob.glob(f"{ens[0]}/final_generated_samples_*.csv"))
    assert len(files) == 50, (model, st, len(files))
    rows = [invalid_by_set(pd.read_csv(f)) for f in files]
    out = []
    for name in RULE_SETS:
        x = np.array([r[name] for r in rows])
        out.append({'model': model, 'state': st, 'rule_set': name, 'invalid_mean': x.mean(),
                    'invalid_min': x.min(), 'invalid_max': x.max()})
    return out


def reference_check():
    rows = []
    cols = ['Age', 'Household_Size', 'Number_of_children', 'Number_of_cars_of_household', 'Marital_status',
            'Employment_status', 'Studenthood_status', 'Commute_Mode']
    for st in ('CA', 'TX', 'OH'):
        for name in ('traindata_pers.csv', 'valdata_pers.csv', 'testdata_pers.csv',
                     f'reference_2018_{st}.csv', f'reference_2021_{st}.csv', f'reference_2024_{st}.csv'):
            v = violations(pd.read_csv(f"{DATA}/{st}/{name}", usecols=cols))
            rows.append({'file': f'{st}/{name}', 'n': len(v['R7'])} | {k: int(a.sum()) for k, a in v.items()})
    return pd.DataFrame(rows)


def main():
    with Pool(28) as pool:
        ref = pool.apply_async(reference_check)
        inv = pd.DataFrame([r for rs in pool.map(run_pair, [(m, s) for m in STUDY for s in ('CA', 'TX', 'OH')])
                            for r in rs])
        ref = ref.get()
    ref.to_csv(OUT / 'hardrule_reference_check.csv', index=False)
    inv.to_csv(OUT / 'hardrule_invalid_mass.csv', index=False)
    print('violations in the 2013 splits and scenario references (all must be zero):',
          int(ref.drop(columns=['file', 'n']).to_numpy().sum()))

    cert = pd.read_csv(f"{V3}/xstate_certificate_all.csv")
    cert['other_l1_ok'] = cert.L1_accept | (cert.L1_failed.fillna('') == 'invalid_mass')
    dA = pd.read_csv(f"{V3}/figures/tables/tableE_decision_dA.csv")[['state', 'model', 'year', 'd_A']]
    base = inv[inv.rule_set == 'R7 (main analysis)'].merge(
        cert.drop_duplicates(['model', 'state'])[['model', 'state', 'L1_invalid']], on=['model', 'state'])
    print('max |recomputed - certificate| invalid mass under the seven rules:',
          f"{(base.invalid_mean - base.L1_invalid).abs().max():.2e}")

    table, main_dec = [], None
    for name in RULE_SETS:
        m = cert.merge(inv[inv.rule_set == name][['model', 'state', 'invalid_mean']], on=['model', 'state'])
        m['l1'] = m.other_l1_ok & (m.invalid_mean <= TOL)
        m['valid'] = m.l1 & m.L2_accept & m.L3_accept
        v = m[m.valid].merge(dA, on=['state', 'model', 'year'])
        dec = {}
        for (st, y), _ in m.groupby(['state', 'year']):
            g = v[(v.state == st) & (v.year == y)]
            dec[f'{st} {y}'] = ('none admissible', '', np.nan) if g.empty else \
                (g.loc[g.d_A.idxmin(), 'model'], 'deploy' if g.d_A.min() <= B0 else 'defer', g.d_A.min())
        if main_dec is None:
            main_dec = dec
        table.append({'rule_set': name,
                      'priors_passing_layer1': ' '.join(sorted(m[m.l1].model.unique())),
                      'valid_cases': int(m.valid.sum()),
                      'selected_priors_changed': sum(dec[k][0] != main_dec[k][0] for k in dec),
                      'decisions_changed': sum(dec[k][1] != main_dec[k][1] for k in dec),
                      'n_deployed': sum(x[1] == 'deploy' for x in dec.values()),
                      'per_scenario': '; '.join(f"{k}: {x[0]} {x[1]} {x[2]:.3f}" if x[1] else f"{k}: {x[0]}"
                                                for k, x in dec.items())})
    tab = pd.DataFrame(table)
    tab.to_csv(OUT / 'hardrule_sensitivity.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_colwidth', 90)
    print(tab.drop(columns='per_scenario').to_string(index=False))
    print(inv.pivot_table(index=['model', 'state'], columns='rule_set', values='invalid_mean').round(4).to_string())


if __name__ == '__main__':
    main()
