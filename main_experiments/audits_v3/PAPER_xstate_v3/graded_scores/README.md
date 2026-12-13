# Graded evidence against a real-data reference

Scripts and outputs behind Sec. 4.5 (graded evidence), Table 3 (tab:graded-evidence), Table E1 (tab:graded-pairs),
Appendix A.4 (app:graded-computation), the tail probability of kappa_2 in Sec. 5.3 and Supplementary S3.6, and
chi_H^ref in Supplementary S3.7. The graded quantities change no gate, certificate entry or deployment decision.
Labels as in `main_experiments/README.md`. Run from this folder in the order below; steps 1 and 3-5 are part of
`main_experiments/audits_v3/regen_from_release.sh` (steps G1, G3-G5).

| step | script | reads | writes | needs |
|---|---|---|---|---|
| 1 | `layer2_pvalues.py` | `../xstate_certificate_all.csv`, `../../layer2_bn_<ST>_<Y>/layer2_target_summary.csv` | `layer2_null_by_scenario.csv`, `layer2_pvalues_by_case.csv` | [REPO] |
| 2 | `real_sample_calibration.py` | `data/pums_states/<ST>/historical/person_level_<ST>_2013.csv` (weighted 2013 PUMS person file), `testdata_pers.csv` (X_ref), `traindata_pers.csv`, `valdata_pers.csv`, `person_level_2013_<ST>.csv`; target summaries | `calib_null_draws.csv`, `calib_checkpoints.csv` (printout `real_sample_calibration.log`) | [RAW] |
| 3 | `calib_analyze.py` | `calib_null_draws.csv`, `calib_checkpoints.csv`, certificate, Layer-2 target summaries (uses the functions of `layer2_pvalues.py`) | `calib_curve_mean.csv`, `calib_curve_sd.csv`, `calib_layer1_by_pair.csv`, `calib_layer1_tolerance_equivalents.csv`, `calib_checkpoint_percentiles.csv`, `calib_layer2_by_case.csv` | [REPO] |
| 4 | `calib_neq_interval.py` | `calib_null_draws.csv`, `calib_layer1_by_pair.csv` | `calib_layer1_neq_interval.csv` | [REPO] |
| 5 | `make_graded_tables.py` | outputs of steps 1, 3, 4 | `tab_graded_evidence_body.tex`, `tab_graded_pairs_body.tex`; prints the in-text numbers (`make_graded_tables.log`) | [REPO] |

The Layer-2 targets and scales are read from the BN run because the positive-target components of a scenario do
not depend on the prior. Step 1 also recomputes chi_bar from `layer2_per_realization_weights.csv` of four cases
and checks the saddlepoint against Monte Carlo (printed). Step 2 uses one seed per task (1000, 1001, ...), so its
draws do not depend on the number of worker processes (`POPAUDIT_WORKERS`, default 48; every worker loads the
state files). The files that step 2 reads come from `data_prep/build_state_slices.py` and
`data_prep/pums_states/<ST>/sample_and_split.py` (processed state datasets, available on request).

## Manuscript item -> script -> output

| manuscript item | script | output (columns) | needs |
|---|---|---|---|
| Sec. 4.5 Eq. (33) null and Eq. (34) p_2; App. A.4 saddlepoint | `layer2_pvalues.py` | `layer2_pvalues_by_case.csv` (`p2_constr`, `log10p2_constr`) | [REPO] |
| Sec. 5.3 and Supp. S3.6: Pr_0(chi_H >= 5) of 0.0036 to 0.0039 (99.6th percentile); null mean 3.04-3.07, sd 0.61-0.62; independent-normal comparison 3.50, 0.66-0.67, 97.8th-98.0th percentile; Sec. 6.1 surprisal of kappa_2 (about 8 bits, -log2 `alpha_kappa5_constr`) | `layer2_pvalues.py` | `layer2_null_by_scenario.csv` (`alpha_kappa5_constr`, `mean_constr`, `sd_constr`; `*_indep`) | [REPO] |
| Sec. 4.5 reference realizations; Sec. 5.4 E1; App. A.4 resampling design (eleven sizes 100-160,000, 1,000 draws at n_tr = 40,000 and 200 at each other size, five inner realizations per draw) | `real_sample_calibration.py` | `calib_null_draws.csv` (mode `two`), `calib_checkpoints.csv` | [RAW] |
| Sec. 4.5 Eq. (31) n_eq,g; Sec. 6.2 n_tr/e_g at most about 49,000 | `calib_analyze.py` | `calib_layer1_by_pair.csv` (`n_eq_{marg,dep}_num`), `calib_curve_mean.csv` | [REPO] |
| Sec. 5.3 tolerances as real samples of 240-260 and 280-330 records (e_g at most about 160 and 130) | `calib_analyze.py` | `calib_layer1_tolerance_equivalents.csv` | [REPO] |
| App. A.4 checks: splits between the 17th and 96th percentiles; TTVAE Monte Carlo p-values 0.14 to 0.66 (also Supp. S5) | `calib_analyze.py` | `calib_checkpoint_percentiles.csv` (`pct_D_marg`, `pct_D_dep`); `calib_layer1_by_pair.csv` (`p_marg_vs_40k`, `p_dep_vs_40k`, TTVAE rows) | [REPO] |
| Sec. 4.5 Eq. (35) chi_H^ref, p_2^ref, s_2, Delta chi_H; Sec. 6.1 scenario surprisal (below one bit in 2018, 13-41 bits in 2021, 4-7 bits in 2024); Supp. S3.7 chi_H^ref 10.41/5.93/6.99 | `calib_analyze.py` | `calib_layer2_by_case.csv` (`chi_real40k_mean`, `log10p_ref`, `excess_bits`, `dchi`) | [REPO] |
| App. A.4 95% interval of n_eq,g and e_g, ">400" censoring | `calib_neq_interval.py` | `calib_layer1_neq_interval.csv` (`lo`, `hi` in records; `lo` = 0: below the smallest size) | [REPO] |
| Table 3 (tab:graded-evidence); Sec. 6.1 average ratios 14 to 82 and thresholds 161/132 | `make_graded_tables.py` | `tab_graded_evidence_body.tex` | [REPO] |
| Table E1 (tab:graded-pairs); Sec. 6.1 Ohio TabDDPM example (8.0/5.9 and 3.7/4.2 bits); App. E opening; Supp. S5 BN real-data-equivalent sizes | `make_graded_tables.py` | `tab_graded_pairs_body.tex` | [REPO] |

## Definitions in make_graded_tables.py

e_g = n_tr / n_eq,g with n_tr = 40,000 (Eq. 32); interval [n_tr/hi, n_tr/lo], an infinite upper limit printed as
">400" (= n_tr/100). e_g threshold = n_tr / n at which the mean reference curve equals kappa_1,marg = 0.05 or
kappa_1,dep = 0.10. s_2 threshold = -log2 Pr_0(chi_H >= 5) + log2 p_2^ref. Table 3: geometric mean over CA, OH,
TX for e_g and its thresholds, arithmetic mean for s_2 and its thresholds. Groups from `L1_accept`. Rounding: two
significant digits, integers from 10. The script writes the table bodies; captions and headers are in the
manuscript.

## Notes

- `indep` columns are the independent-normal comparison of Supp. S3.6; every p-value in the manuscript uses
  `constr`. `_mc` columns: Monte Carlo check of the saddlepoint (2 million draws).
- Not reported in the manuscript: `p2_indep`, `r2_ratio`, `chi_pop2013`, `log10p_pop2013`, `dchi_sd_units`,
  `p_rel_upper`, `ratio_*_vs_40k`, `calib_curve_sd.csv`, the one-stage draws at n = 10,000, 40,000 and 50,000
  (mode `one`) except as the checkpoint null.
- The `pooled_2013_resample` rows of `calib_checkpoints.csv` give chi_2021 = 10.34/5.90/7.06, the
  observed-sample values of Supp. S3.7 (`supplementary_experiments/oracle_2013_reference/`).
- A reference draw averages five inner realizations, whereas a candidate's statistic averages K = 50, so the
  spread of the reference draws is slightly wider; the TTVAE p-values and the Table E1 intervals are slightly
  conservative.
- `sf_saddle` overflows for chi_H above about 150; the largest ensemble mean among the 81 cases is 34.1.
- The certificate column `L1_failed` names only the first failed Layer-1 check (`invalid_mass` for all nine
  rejected pairs). Which pairs also exceed the marginal or dependency tolerance (Sec. 6.2, Table E1) follows from
  `L1_marg` and `L1_dep` of the certificate, or from the e_g columns of Table E1 against their thresholds.
- The authors' row files `tab3E_pass.tex`, `tab3E_fail.tex`, `tab3E_thr.txt` and `tabS15E_rows.tex` (written by
  hand before this script existed; "S15" is an earlier table number) contain the same rows as the two
  `*_body.tex` files and are not shipped. Exploratory effect-size scripts of the same folder (Cohen's w,
  Cramer's V, training-split floor) do not enter the paper and are left out of the release.
- Release check: from the shipped inputs, steps 1, 3 and 4 reproduce the shipped CSVs byte for byte, and step 5
  reproduces the bodies of Tables 3 and E1 as typeset. For step 2, the first draw of two OH tasks and the OH
  checkpoints were recomputed and matched.
