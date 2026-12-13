# Main-text experiments

This folder holds the audit of the 81 prior-state-horizon cases (Sections 4.5 and 5-6, Appendices A, B and E):
the audit drivers, the decision certificate, the per-case outputs, the graded evidence against real 2013 data,
and the scripts and outputs behind the main-text tables and figures (see Known limitations for the tables that
were typed by hand).

```
run_audit_v3.py                 runs Layers 1-3 for the 81 cases (--extras: diagnostic rows)
rerun_l1_paper.py, rerun_audit_new.py   Layer-1 and Layer-2/3 drivers called by run_audit_v3.py
l1_invalid_fix_shadow.py        independent re-implementation of the seven hard rules (check of audit/layer1.py)
decision_certificate_xstate_v3.py   gates, first failed gate, certificate tables (R_2^MA: code diagnostic, not in the paper)
audits_v3/
  layer1_paper_<prior>_<ST>/, layer2_<prior>_<ST>_<Y>/, layer3_paperW_<prior>_<ST>_<Y>/   per-case outputs
  PAPER_xstate_v3/              certificate, budget and decision tables, figures, sensitivity, ablations
  PAPER_xstate_v3/graded_scores/  graded evidence against real 2013 data (Sec. 4.5, App. A.4, Tables 3 and E1)
  PAPER_xstate_v3_extras/       certificate of the diagnostic rows (App. B, Supplementary S4.1, Table S11)
  bn_pgmpy_compare/             BN backend comparison (diagnostic, not reported in the paper)
  regen_after_g1fix.sh          the authors' driver for the main-text artifacts (steps 01-22)
  regen_from_release.sh         the steps that run from this repository alone (also Figure 4 and the graded evidence)
  regen_logs_g1fix/             logs of the authors' last full run (numbers printed by each step)
tables/                         Table 4 and Supplementary Table S10 (.tex), written here by their generators
figures/fig_framework_flow.tex  TikZ source of Figure A1
```

Labels: [REPO] runs from this repository alone; [PW] needs the Layer-3 projected weights and the processed
scenario references; [ENS] needs the generated ensembles or the r* cells7 inputs of Layer 3; [CKPT] needs
checkpoints; [RAW] needs raw or processed PUMS files. The large inputs are available on request (see the top-level README).

## Pipeline

| step | command | needs |
|---|---|---|
| 1. Data: PUMS processing, state slices, splits, personas | `bash data_prep/run_data_chain.sh` (see `data_prep/README.md`) | [RAW], GPU for personas |
| 2. Priors: search, 3-seed training, K = 50 ensembles | `bash hpo/run_all.sh search`, then `finalize` (see `hpo/README.md`) | GPU, data |
| 3. Audit Layers 1-3, 81 cases | `python main_experiments/run_audit_v3.py [--extras]` | [ENS] [RAW] |
| 4. Certificate | `cd main_experiments && python decision_certificate_xstate_v3.py [--extras]` | [REPO] |
| 5. Tables and figures | `bash main_experiments/audits_v3/regen_after_g1fix.sh`; then `python main_experiments/audits_v3/PAPER_xstate_v3/figures/make_figF_split.py` (Figure 4) | [PW] [ENS] for some steps |
| 5'. Everything that runs from this repository | `bash main_experiments/audits_v3/regen_from_release.sh` | [REPO] |
| 6. Graded evidence | `cd main_experiments/audits_v3/PAPER_xstate_v3/graded_scores`; `python layer2_pvalues.py`; `python real_sample_calibration.py`; `python calib_analyze.py`; `python calib_neq_interval.py`; `python make_graded_tables.py` (see `graded_scores/README.md`) | [RAW] for `real_sample_calibration.py`, else [REPO] |

Notes:

- **Audit (step 3).** `run_audit_v3.py --l23-only` re-runs Layer 2, the r* cells7 inputs and Layer 3 and
  reuses Layer 1. `audit/layer1.py` implements the seven hard rules of Supplementary S4.2, so a fresh Layer-1 run
  reproduces every value of the shipped `layer1_ensemble_summary.json` (the fresh file also has
  `rule_child_not_employed_std`, lacks the provenance key `invalid_rules_note`, and orders keys
  differently). `l1_invalid_fix_shadow.py` writes `audits_v3_l1fix/`, identical for all 51 pairs. In every
  `layer1_paper_*` folder the summary and per-realization CSVs were regenerated with the released
  `audit/layer1.py`; the certificate reads only the JSON. The primary BN row is audited under the tag `bn` (study
  `bn_pgmpy_<ST>`); the `--extras` run audits the same study again as `bn_pgmpy`, so `layer*_bn_*` and
  `layer*_bn_pgmpy_*` are identical. Both are shipped: the certificate reads the first, `kappa_null_sim.py`
  the second. `layer3_projected_weight_files.json` in each `layer3_paperW_*` folder lists the projected-weight
  files, which are not shipped ([PW]).
- **Order (step 5).** In `regen_after_g1fix.sh`, step 11 runs before step 08 (`make_figures_v3.py` also draws
  `figF_comparison_sensitivity`, an earlier combined figure that is not in the paper, from the sweep) and step 09
  must run after step 08: `make_figures_v3.py` writes the pre-projection
  `tableE_decision_dA.csv` and `figE_decision.*`, and step 09 replaces them with the post-projection
  versions used in the paper. Without projected weights, use `regen_from_release.sh`, which keeps the
  shipped post-projection files. `bn_pgmpy_compare/compare_bn.py` (log 23),
  `PAPER_xstate_v3/headline_numbers.py` (log 24), `PAPER_xstate_v3/build_vS_v3.py` (the v(H) of Eq. (43) in
  `exp_ii_vS.csv`, read by step 09; run it before step 09 when the Layer-2 outputs change),
  `PAPER_xstate_v3/figures/make_figF_split.py` (Figure 4, after step 11; it also writes
  `figF1_reduced_protocols`, which is not in the paper) and the scripts in `PAPER_xstate_v3/graded_scores/` run
  outside this driver. `regen_from_release.sh` runs all of them except `compare_bn.py` and
  `real_sample_calibration.py` (steps 01e, 08b and G1, G3-G5).
- **Release check.** The authors ran `regen_from_release.sh` on a clean copy of the repository. Every
  regenerated table, CSV, PNG and LaTeX file was byte-identical to the shipped one; the PDFs differed only
  in their creation date and `sensitivity_flips.csv` only in row order. From the ensembles and projected
  weights they also re-ran Layer 1 for all 51 pairs, Layers 2-3 for 18 cases and steps 09 and 12; all
  outputs matched. Steps 01e, 08b and G1, G3-G5 were checked in the same way when they were added.
- **Headline log.** Only the `NEW` sections of `regen_logs_g1fix/24_headline_dump.log` belong to the paper.
  The `OLD` sections compare with outputs before the correction of the reference data (JWTRNS crosswalk,
  constant-dollar income) and of D (category union) and cannot be reproduced here.
  `PAPER_xstate_v3/headline_numbers.py` prints the `NEW` part.
- **Logs and file names.** `regen_logs_g1fix/12_transfer_figures.log` names `fig_cor1_marginal_transfer`; the
  figure was later renamed `fig_prop3_marginal_transfer` (Proposition 3) without other changes.
  `regen_logs_g1fix/` predates the scenario-local v(H) of Eq. (43): the `v_H` and `gamma_min` columns printed in
  `09_figE_postproj.log` and `24_headline_dump.log` are the pooled values of `exp_ii_vH.csv` (California 2024:
  0.8207 and 0.0839, against 0.873 and 0.079 in the shipped `exp_ii_scenario_budget_post.csv`); every other
  entry of these logs is unchanged.

## Item -> script -> output

Paths are relative to `main_experiments/audits_v3/` unless they start with a top-level folder or are
files at the repository root. A bare file name refers to a script or file named with its full path in an
earlier row. "Step NN" refers to `regen_after_g1fix.sh`; `G` is `PAPER_xstate_v3/graded_scores/`, whose README
lists the columns behind each number.

| manuscript item | script | output | needs |
|---|---|---|---|
| Sec. 5.2 PUMS processing; Supp. S4.1 constant-2013-dollar income, JWTRNS crosswalk | `_pums_proc.py`, `data_prep/run_data_chain.sh` | `data/pums*/person_level_merged_compact_*.csv` | [RAW] |
| Supp. S4.1 Ohio 2024 income example (42.4 / 28.2 / 22.4 %) | `supplementary_experiments/income_deflation/check/raw_shares.py`, `income_deflation/code/relabel.py` | `income_deflation/check/raw_shares.{csv,log}`, `income_deflation/results/income_shares_by_definition.csv` | [RAW] |
| Sec. 5.2-5.3, App. B datasets and splits | `data_prep/build_state_slices.py`, `data_prep/pums_states/<ST>/sample_and_split.py` | `data/pums_states/<ST>/...` | [RAW] |
| Sec. 5.3, App. B priors, HPO, training, personas | `hpo/`, `training/train_*.py`, `data_prep/pums_states/<ST>/run_persona_*.py`, `run_emb_*.py` | `hpo/records/` | GPU |
| Sec. 5.3 common settings (alpha, kappa1, kappa2, tau, B0); App. A.2 settings of sigma(H) (window 2009-2013, mu = lambda = beta = 1, floor 0.005) | `main_experiments/decision_certificate_xstate_v3.py`, `main_experiments/rerun_audit_new.py` | constants | - |
| Sec. 5.3 invalid-mass gap (at most 0.0049 or at least 0.0079) | certificate (`L1_invalid`) | `PAPER_xstate_v3/xstate_certificate_all.csv` | [REPO] |
| Sec. 4.5 and 5.3 Pr_0(chi_H >= kappa_2) = 0.0036-0.0039 under Eq. (33); App. A.4 saddlepoint (p_2); Supp. S3.6 null mean 3.04-3.07 and sd 0.61-0.62 | `G/layer2_pvalues.py` (G1) | `G/layer2_null_by_scenario.csv` (`*_constr` columns), `G/layer2_pvalues_by_case.csv` (`p2_constr`, `log10p2_constr`) | [REPO] |
| Sec. 4.5 and 5.4 (E1) reference realizations; App. A.4 resampling design (11 sizes from 100 to 160,000 records; 1,000 draws at 40,000 and 200 elsewhere; five realizations per draw) | `G/real_sample_calibration.py` | `G/calib_null_draws.csv`, `G/calib_checkpoints.csv`, `G/real_sample_calibration.log` | [RAW] |
| App. A.4 checks: splits between the 17th and 96th percentiles; TTVAE positive control (p = 0.14 to 0.66) | `G/calib_analyze.py` (G3) | `G/calib_checkpoint_percentiles.csv`, `G/calib_layer1_by_pair.csv` (`p_marg_vs_40k`, `p_dep_vs_40k`) | [REPO] |
| Sec. 5.3 tolerances in real-data units (240-260 and 280-330 records; e_g about 160 and 130) | `G/calib_analyze.py` (G3) | `G/calib_layer1_tolerance_equivalents.csv`, `G/calib_curve_mean.csv` | [REPO] |
| Sec. 4.5 Eqs. (31)-(35) for every case and pair: n_eq,g, e_g, s_2, Delta chi_H; p_2^ref (App. A.4 saddlepoint at chi_H^ref) | `G/calib_analyze.py` (G3, with the functions of `G/layer2_pvalues.py`), `G/calib_neq_interval.py` (G4) | `G/calib_layer1_by_pair.csv`, `G/calib_layer1_neq_interval.csv` (95% intervals), `G/calib_layer2_by_case.csv` (p_2^ref: `log10p_ref`) | [REPO] |
| Table 3 (tab:graded-evidence); Sec. 6.1 average ratios and thresholds (161, 132), scenario surprisal (below one bit in 2018, 13-41 bits in 2021, 4-7 bits in 2024) | `G/make_graded_tables.py` (G5) | `G/tab_graded_evidence_body.tex`, `G/make_graded_tables.log` | [REPO] |
| Table E1 (tab:graded-pairs) with the 95% intervals of e_g and the ">400" censoring; Sec. 6.1 Ohio TabDDPM example; Sec. 6.2 n_tr/e_g at most about 49,000 | `G/make_graded_tables.py` (G5) | `G/tab_graded_pairs_body.tex`, `G/make_graded_tables.log` | [REPO] |
| Sec. 6, all Layer 1-3 numbers | `main_experiments/run_audit_v3.py` | `layer1_paper_*`, `layer2_*`, `layer3_paperW_*` | [ENS] [RAW] |
| Decision certificate (Sec. 4.9) | `main_experiments/decision_certificate_xstate_v3.py` (steps 01/02) | `PAPER_xstate_v3/xstate_{certificate_all,valid_only,model_by_gate,per_model_robustness}.csv` | [REPO] |
| Sec. 6.1 counts (`tab_horizon_validity.tex` is an intermediate table that the manuscript does not print) | `PAPER_xstate_v3/figures/make_paper_tables_v3.py` (step 07) | `PAPER_xstate_v3/figures/tables/tab_horizon_validity.tex` (the script says "cells" where the manuscript says "cases") | [REPO] |
| Figure 1 (fig:admission) | `PAPER_xstate_v3/figures/make_figures_v3.py` (step 08) | `PAPER_xstate_v3/figures/pdf/figA_admission.pdf` | [REPO] |
| Sec. 6.2 and App. E Layer-1 rejections (invalid mass; the three violated hard rules) | certificate (`first_fail`, `L1_*`), `layer1_ensemble_summary.json` (`rule_*_mean`) | certificate | [REPO] |
| Table E2 (tab:chiH_decomposition), Sec. 6.2 attribute shares of chi_H | `make_paper_tables_v3.py` | `PAPER_xstate_v3/figures/tables/tab_chiH_decomposition.tex` | [REPO] |
| Figure 2 (fig:l2-commute) and WFH shares | `PAPER_xstate_v3/ablation_l2/make_L2_commute_figure.py` (step 20) | `PAPER_xstate_v3/figures/pdf/fig_L2_wfh_unprojectable.pdf`; numbers in `regen_logs_g1fix/20_commute_figure.log` | [PW] |
| Table E3 (tab:l3-diagnostics), Sec. 6.2 Layer 3 of the valid cases, displacement, horizon contrast | `PAPER_xstate_v3/headline_numbers.py` (ranges per period); certificate (`L2_chi_H`, `L3_KL`, `L3_nESS`; Ohio 2018 row) | `regen_logs_g1fix/24_headline_dump.log`, `PAPER_xstate_v3/xstate_valid_only.csv` | [REPO] |
| Sec. 7.1 chi_H vs SRMSE_J (Supp. S3.2, Figure S2) | `PAPER_xstate_v3/ablation_l2/run_ensemble_table.py` (16), `make_L2_semantics_figure.py` (17) | `PAPER_xstate_v3/ablation_l2/ensemble_results.csv`, `PAPER_xstate_v3/figures/pdf/fig_L2_abnormality_vs_drift.pdf` | [PW] [ENS]; figure [REPO] |
| Sec. 7.1 projection stability of the never-admitted priors (Supp. S3.3, Table S3) | `make_paper_tables_v3.py` | `PAPER_xstate_v3/figures/tables/tab_layer3_diagnostics.tex` | [REPO] |
| Sec. 7.1 counterfactual work-from-home surge (nESS about 0.11; Supp. S3.3, Figure S3(b)) | `PAPER_xstate_v3/l3_counterfactual_telework.py` (05/06) | `PAPER_xstate_v3/l3_counterfactual/*/l3_counterfactual_curve.csv` | [ENS] [RAW] |
| Sec. 4.6-4.7 residual D = d_A(Q*, S_H) over all categories, including those with target share zero (D = d_A,ref + mu_out/2, mu_out = projected mass on those categories); the certificate column `R_2_MA` is a code diagnostic not reported in the paper | `PAPER_xstate_v3/figures/make_figE_postproj.py` (09) + `PAPER_xstate_v3/dA_union.py` | `PAPER_xstate_v3/figures/tables/tableE_decision_dA.csv` | [PW] |
| Figure 3 (fig:certificate) | `make_figures_v3.py` (08), then `make_figE_postproj.py` (09) | `PAPER_xstate_v3/figures/pdf/figE_decision.pdf` | [PW] |
| Table 4 (tab:selected-prior-budget), Sec. 6.3 | `make_figE_postproj.py` (09), with v(H) from `PAPER_xstate_v3/exp_ii_vS.csv` | `main_experiments/tables/tab_selected_prior_budget_v3.tex`, `PAPER_xstate_v3/exp_ii_scenario_budget_post.csv` | [PW] |
| Sec. 4.7 Eq. (43) scale growth v(H) of each scenario (H0 = 5); Sec. 6.3 gamma_min; Supp. Table S12, last two columns | `PAPER_xstate_v3/build_vS_v3.py` (step 01e of `regen_from_release.sh`), read by `make_figE_postproj.py` (09) | `PAPER_xstate_v3/exp_ii_vS.csv` (`norm_H0`, `v_H`) | [REPO] |
| Sec. 7.1 marginal transfer (at most 13.1% of D; Supp. S3.5, Figure S4) and Supp. S1 (Figure S1) | `PAPER_xstate_v3/figures/make_transfer_figures_v3.py` (12) | `PAPER_xstate_v3/figures/tables/{tableG,tableH}_*.csv`, `PAPER_xstate_v3/figures/tables/transfer_stats.json` | [PW] |
| Table E4 (tab:certificate-checks), Sec. 6.3 work-from-home shortfall of the selected priors | `supplementary_experiments/projection_budget_rule/projection_budget_rule.py` (columns `wfh_target`, `wfh_post`, `z_wfh_post`); displacement sqrt(1/nESS - 1) from the certificate (`L3_nESS`); `headline_numbers.py` prints the shares | `supplementary_experiments/projection_budget_rule/projection_budget_cases.csv`, `24_headline_dump.log` | [PW]; from the shipped CSVs [REPO] |
| Sec. 6.4 tau_a paragraph; Sec. 7.1 (tau about 0.54) | `supplementary_experiments/tau_ladder/` | see Supplementary Table S5 | [ENS] [PW] |
| Sec. 5.4 E4 sweep and Sec. 6.4 (kappa_2 grid: 23, 31 and 33 valid cases at 5, 6 and 7; B0 ladder); Supp. S3.6 fine kappa_2 and invalid-mass ladders; Supp. S3.6 independent-normal null (Monte Carlo check of G1) | `PAPER_xstate_v3/sensitivity/sensitivity_sweep.py` (11), `PAPER_xstate_v3/sensitivity/kappa_recheck.py` (10), `PAPER_xstate_v3/sensitivity/kappa_null_sim.py` (10b) | `PAPER_xstate_v3/sensitivity/*.csv`, `kappa_recheck.md` (Chinese headings; English copy `kappa_recheck_EN.md`) | [REPO] |
| Figure 4 (fig:kappa2-sensitivity), Sec. 6.4 | `PAPER_xstate_v3/figures/make_figF_split.py` (after step 11; step 08b of `regen_from_release.sh`) | `PAPER_xstate_v3/figures/pdf/figF2_kappa2_sensitivity.pdf` (the script also writes `figF1_reduced_protocols`, which is not in the paper) | [REPO] |
| Sec. 6.5, Table 5 (tab:baseline-counts), first three rows (scenario-only and projection-and-budget rows: see `supplementary_experiments/README.md`) | `PAPER_xstate_v3/baselines/baseline_reproduction.py` (01d), `make_figures_v3.py` (its `figF()` writes `tableF_comparison.csv`) | `PAPER_xstate_v3/baselines/baseline_comparison.csv`, `PAPER_xstate_v3/figures/tables/tableF_comparison.csv` | [REPO] |
| Sec. 6.5 bound of 68 of 81 cases for horizon-invariant rules; Sec. 7.1 no SRMSE cutoff reproduces the audit (Supp. S2, Table S1) | `supplementary_experiments/srmse_threshold/threshold_sweep.py` | `supplementary_experiments/srmse_threshold/threshold_sweep.{csv,log}` | [REPO] |
| Sec. 7.2 sigma, seed and hard-rule sensitivity | Supplementary S3.7, S3.8, S4.2 | see `supplementary_experiments/README.md` | - |
| App. B, Table B1 taxi footnote | `supplementary_experiments/jwtrns_coding/verify_crosswalk.py` | `jwtrns_coding/results/footprint_taxi.csv` | [RAW] |
| App. B BN configuration | `hpo/spaces.py` (BDeu, equivalent sample size 66.6383, maximum in-degree 4), `training/train_bn_pgmpy.py` | `hpo/records/final/bn_pgmpy_<ST>/` | - |
| (diagnostic, not in the paper) BN backend comparison | certificate `--extras`, `bn_pgmpy_compare/compare_bn.py` | `PAPER_xstate_v3_extras/`, `bn_pgmpy_compare/` | [REPO]; D part [PW] |
| Figure A1 (fig:framework-flow) | `main_experiments/figures/fig_framework_flow.tex` (standalone TikZ; `pdflatex` gives `fig_framework_flow.pdf`) | - | - |
| Tables 1, 2, D1 | static | - | - |

## Known limitations

- Some numbers are read from the shipped outputs and printed by no script: the Appendix A allowance
  values (computed inline by `dkw_critical` in the certificate), the per-rule breakdown of the Layer-1
  rejections and the invalid-mass ratios (certificate and `layer1_ensemble_summary.json`), the commute
  constraint binding in the 2024 scenarios (`attribute_projected_losses_json`), the observed category
  counts of Table B1 and the effective sizes N_gen nESS of Sec. 6.2. Tables E3 and E4 were typed from the
  certificate, `headline_numbers.py` and `projection_budget_cases.csv`.
- The certificate column `L1_failed` names only the first failed Layer-1 check (`invalid_mass` for all nine
  rejected pairs); which pairs also exceed the marginal or dependency tolerance (Sec. 6.2, App. E) follows from
  `L1_marg` and `L1_dep`.
- Table 5 was typed by hand from the shipped CSVs, and the caption of Table 4 was edited by hand after
  generation. Tables E2 (transposed), S2 and S3 relabel the generated tables (attribute names, row order,
  headers); the values are unchanged.
- `PAPER_xstate_v3/exp_ii_vH.csv` (step 01b, `rebuild_lever_data.py`) is the v(H) of an earlier revision, one
  value per horizon pooled over the states (0.8207 at H = 11, against 0.873 for California 2024 under Eq. (43)).
  No number in the paper uses it. It is still read by `build_budget_table_v3.py` (step 01c; the pre-projection
  `exp_ii_scenario_budget.csv`, not in the paper), printed by `headline_numbers.py`, and used for the gamma_min
  columns of `supplementary_experiments/jwtrns_coding/analyze_jw.py` and
  `supplementary_experiments/ensemble_size/a10_D_compare.py`, which the paper does not report. Table 4 and every
  other gamma_min of the paper use `exp_ii_vS.csv` (see `supplementary_experiments/README.md` for S3.7 and S3.8).
- Numbers marked [PW] can be checked against the shipped tables and logs but not regenerated without the
  projected weights.
- `kappa_recheck.py` prints Chinese strings; they are code and were left unchanged so that outputs stay
  identical.
