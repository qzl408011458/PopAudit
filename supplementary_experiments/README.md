# Supplementary experiments

One folder per analysis of the Supplementary Material, with the scripts next to their results. Items of
the Supplementary Material that come from the main pipeline (S1, S3.1-S3.5, the S3.6 null scale, gate, kappa
and B0 sweeps, the real-data reference of S3.7 and S5, Tables S9-S11 and the upper block of Table S12) are
produced in `main_experiments/`, `hpo/` and
`audit/`, `training/` and the shared modules at the root; the table at the end lists them too.

Labels: [REPO] runs from this repository alone; [PW] needs the Layer-3 projected weights and the processed
scenario references; [ENS] needs the generated ensembles or the r* cells7 inputs of Layer 3; [CKPT] needs
checkpoints; [RAW] needs raw or processed PUMS files. The large inputs are available on request (see the top-level README). Most
analyses are shadow runs: they call the production audit code with only the output root (and the one
setting under study) changed, and never write into `main_experiments/`. Run the scripts from their own
folder unless a usage line says otherwise.

| folder | Supplementary item |
|---|---|
| `srmse_threshold/` | S2, Table S1 |
| `scenario_only_ablation/` | S2 scenario-only rule; Table 5 (tab:baseline-counts), Sec. 6.5 |
| `projection_budget_rule/` | S2 projection-and-budget rule; Table 5 (tab:baseline-counts), Sec. 6.5; empirical check of Proposition 4 (Sec. 4.8); work-from-home shares of Table E4 (Sec. 6.3); home-worker age composition (Sec. 7.2) |
| `tau_ladder/` | S3.6, Table S5; Sec. 6.4 tau_a paragraph, Sec. 7.1 |
| `ensemble_size/` | S3.6 ensemble size and the selected realization; Sec. 7.1 |
| `oracle_2013_reference/` | S3.7 observed 2013 sample as a benchmark; S5 |
| `sigma_sensitivity/` | S3.7, Table S6; Sec. 7.2 |
| `seed_robustness/` | S3.8, Table S7; Sec. 5.3 and App. B (TTVAE record reuse), Sec. 7.2 |
| `truncated_priors/` | S3.9, Table S8; Sec. 3.1, 7.1; S4.2 hard-rule check |
| `household_gq/`, `income_deflation/`, `jwtrns_coding/` | S4.1 harmonization checks |
| `iid_reference/`, `household_disjoint/` | S4.1 splits, fresh reference sample, household-disjoint references |
| `if1_metric_check/` | S4.1 HPO criterion (IF1) |
| `sigma_calibration/` | S4.2, Table S12 lower block |
| `hardrule_sensitivity/` | S4.2, Table S13 (tab:hardrule-sensitivity); Sec. 7.2 |

## Analyses

**srmse_threshold** (S2, Table S1; Sec. 6.5, 7.1). Sweeps the thresholds of the marginal-only (SRMSE) and structural-only
reduced protocols over the 81 cases. `python threshold_sweep.py` [REPO] writes `threshold_sweep.csv`,
`per_case_srmse.csv` and `threshold_sweep.log`.

**scenario_only_ablation** (S2 scenario-only rule; Table 5, tab:baseline-counts; Sec. 6.5). Admits a case
when it passes the Layer-2 gate alone, ignoring Layers 1 and 3, and compares this and the other reduced
protocols with the audit on the 81 cases (Layer 2 is evaluated for the 27 Layer-1 rejections too).
`python a27_l2_only.py` [REPO] reads the certificate, `baselines/baseline_comparison.csv` and the per-case
Layer-2 summaries in `main_experiments/audits_v3/` and writes `a27_protocol_summary.csv` (accepted counts per
protocol and horizon, agreement with the audit), `a27_l1_rejections_l2.csv` (the Layer-1 rejections and
their Layer-2 verdicts) and `a27_l2_only.log`.

**projection_budget_rule** (S2 projection-and-budget rule; Table 5, tab:baseline-counts; Sec. 6.5; empirical
check of Proposition 4, Sec. 4.8; Table E4; Sec. 7.2). Skips the admission gates: in each scenario it selects, among the candidates
whose Layer-3 projection is feasible, the one with the smallest post-projection residual D and deploys it if
D <= B0 = 0.30. Nothing is re-solved: it reads the Layer-3 outputs of all 81 cases (the cases rejected at Layer 1
or 2 were projected as diagnostic stress tests, S3.3) and D over all categories (`dA_union.py`).
`python projection_budget_rule.py | tee projection_budget_rule.log` [PW] writes `projection_budget_cases.csv`
(per case: D, acceptance by the rule, the commute-mode work-from-home residual before and after projection in units
of sigma(H), and the age composition of the projected home workers against the realized one),
`projection_budget_scenarios.csv` (audit and rule decisions per scenario) and `projection_budget_summary.csv`
(accepted cases by first failed gate and horizon).

**hardrule_sensitivity** (S4.2, Table S13; Sec. 7.2). Recomputes the Layer-1 invalid mass of all 27 prior-state
pairs (seed 42, all 50 realizations) when the seven rules of `audit/layer1.py` are extended by constraints implied by
the coding of Table B1 (employment status under 16 and studenthood under 3, each exact or with a two-year margin,
and commute mode only at work), checks that the 2013 splits and scenario references violate none of them, and re-derives
the valid cases, selected priors and scenario decisions with Layers 2 and 3 unchanged.
`python hardrule_sensitivity.py | tee hardrule_sensitivity.log` [ENS] [RAW] writes `hardrule_reference_check.csv`,
`hardrule_invalid_mass.csv` and `hardrule_sensitivity.csv` (the six rows of Table S13 plus the aged-16+-only
variant behind the S4.2 text).

**tau_ladder** (S3.6, Table S5). Re-projects the 10 valid 2024 cases over a grid of Layer-3 tolerances tau
and records D, nESS, R_3 and feasibility. `bash launch.sh` runs `tau_ladder.py` for every case
(`launch_loose.sh` / `tau_loose.py`: tau > 1); `python collect.py`, `python collect_loose.py`, then
`python make_table.py` write `tau_ladder_all.csv`, `tau_*.csv`, `tab_tau_ladder.tex` and
`figS_tau_ladder_D.pdf` (not in the paper). Runs [ENS] [PW]; table [REPO].

**ensemble_size** (S3.6 "Ensemble size and the selected realization"; Sec. 7.1). Checks K = 50 and the hand-off
of r* to Layer 3. `python a10_subsample.py` [REPO] recomputes the Layer-1 and Layer-2 gates (with the
gates of `main_experiments/decision_certificate_xstate_v3.py`) on 200 random sub-ensembles of K = 10 and
K = 25 per case from the shipped per-realization statistics, with Layer 3 held at its verdict, and writes
`a10_subsample_case.csv`, `a10_subsample_validcounts.csv`, `a10_spread_all81.csv` (spread of chi_H^(r)
over the 50 realizations) and `a10_subsample.log`. `python a10_l3_median.py med,rstar` re-runs Layer 3
and D for the 23 valid cases at the median-chi_H realization (the 25th of 50) and, as a pipeline check, at
r*; it writes `a10_l3_med_rstar.csv` and `a10_l3.log` (and `l3_*/`, `cells7_*/`, not shipped) [ENS] [RAW].
`python a10_D_compare.py` [REPO, from the shipped `a10_l3_med_rstar.csv`] compares D and re-selects the
prior and the decision per scenario: `a10_D_med_vs_rstar.csv`, `a10_scenario_decision_med_vs_rstar.csv`,
`a10_D_compare.log`.

**oracle_2013_reference** (S3.7, observed 2013 sample as a benchmark; S5). Audits the
observed 2013 base-year sample (`full`: `person_level_2013_<ST>.csv`; `test`: the 2013 test split) in place
of a prior, as one realization through the production Layer-2 and Layer-3 command lines, in all nine
scenarios. `python run_oracle.py` [RAW] writes `ens/` and `runs/` (Layer-2/3 outputs with projected
weights, not shipped) and `run_oracle.log`; `python validate.py` [ENS] [PW] feeds the r* realization of
three real cases through the same single-realization path and checks it against their main-experiment
Layer-2/3 outputs and D (`validation_single_realization_path.csv`) and that sigma(H) equals the
production scale; `python collect.py` [PW] writes `a9_oracle_all.csv` (chi_H, Layer-3 diagnostics, D and
R_2^MA per variant and scenario), `a9_production_context.csv` (valid count, selected prior and D-dagger per
scenario) and `a9_oracle_table.csv` (the two merged); `python per_attr.py` [PW] writes
`a9_D_per_attribute.csv`. `collect.py` and `per_attr.py` read `runs/` from `run_oracle.py`.

**sigma_sensitivity** (S3.7, Table S6, exact admission thresholds; Sec. 7.2). Varies the historical-uncertainty
scale sigma(H) one setting at a time and re-runs Layers 2-3 for the 54 Layer-1-passing cases with copies
of the audit code in `code/`. `sigma_sens.py --variant <v> --stage all` (or the fast path `l2_fast.py`
plus `l3_all_g1fix.py`), `ladder.py`, `boundary_search.py` and `l2check.py` (thresholds), then
`analyze.py` and `make_table.py`; `verify_fast_vs_script.py` checks the fast path. Outputs in `results/`,
logs in `logs_g1fix/`. Layer 2 [REPO]; Layer 3 and D [ENS] [PW]. `analyze.py` gives each specification the
scenario-local v(H) of main Eq. (43) under its own sigma(H0) (the gamma_min range of S3.7);
`logs_g1fix/analyze_vS_2026-11-30.log` is its printout. `logs_g1fix/analyze.log` is the printout of the earlier
run with the pooled v(H); it differs only in v(H), gamma_min and the v(H) checks at its end.

**seed_robustness** (S3.8, Table S7). Regenerates the K = 50 ensembles of five priors with training seeds
142 and 242 and audits them. Generation: `cmds/*.sh` (built by `build_cmds.py`), `launch_*.sh`,
`ttvae_gen_only.py`, `tabddpm_gen_*.py`, `code/train_ttvae_CA_bigbatch.py` (run with
`PYTHONPATH=$POPAUDIT_ROOT`). Audit: `audit_seed.py --seed 142` (and `g1fix_audit_*.sh`), then
`cert_seed.py` (gamma_min with the v(H) of main Eq. (43) from
`main_experiments/audits_v3/PAPER_xstate_v3/exp_ii_vS.csv`), `analyze_seeds.py`, `make_seed_table.py`.
Outputs in `results/`. Runs [CKPT] [ENS] [PW]; table [REPO]. `verify/ttvae_records.py` (all states, all 50
realizations, the figures of main Sec. 5.3, App. B and S3.8) and `verify/ttvae_ca_records.py` (California,
realizations 0 and 17) measure TTVAE record reuse across seeds [ENS] [RAW].

**truncated_priors** (S3.9, Table S8). Drops the records that break a hard rule from the three
Layer-1-rejected priors and audits the truncated priors. `scripts/filter_ensembles.py`,
`run_filtered_audit.py` (shadow copies of the drivers in `scripts/`), `summarize_filtered.py`;
`verify_ens_g1fix.py` also scores the splits and references against the seven rules (S4.2). Outputs in
`certificate/` and `diag/` [ENS] [PW].

**household_gq** (S4.1). Group-quarters share of the scenario references:
`python supplementary_experiments/household_gq/household_gq_share.py` [RAW]. This is a release helper
derived from the authors' verification script, so it has no entry in `_PRODUCTION_LAYOUT`.

**income_deflation** (S4.1, including the Ohio 2024 example). Household income classes under nominal,
survey-year and constant-2013 dollars. `code/extract_hh.py`, `code/relabel.py`; independent check
`check/raw_shares.py`. Outputs `results/income_shares_by_definition.csv`, `check/raw_shares.{csv,log}`
[RAW].

**jwtrns_coding** (S4.1; Table B1 footnote). Checks the Census JWTRNS crosswalk in the references and
audits two light-rail alternatives. `verify_crosswalk.py`, `build_refs.py`, `run_jw.py --variant ...`,
`analyze_jw.py`, `taxi_contrib.py`. Outputs in `results/` [RAW] [ENS] [PW].

**iid_reference** (S4.1 splits and fresh reference sample). Reproduces the 2013 resample and the split
design (`code/reproduce_resample.py`, `verify_design.py`, `overlap_tv.py`,
`independence/code/independence_test.py`), draws a fresh reference sample (`make_fresh_test.py`,
`make_fresh_ref.py`) and re-runs Layer 1 and base-year fidelity against it (`run_l1_iid.py`,
`control_check_iid.py`, `fidelity_iid.py`). `code/compare_iid_g1fix.py` and
`check_scenario_refs_g1fix.py` give the valid count, selected priors and decisions, with outputs in
`corrected/`; they replace `compare_iid.py`, which computed D before the category-union correction.
[RAW] [ENS] [CKPT] [PW].

**household_disjoint** (S4.1, "removing the overlapping records would not give a valid reference sample").
Layer 1 against household-disjoint, IPW and placebo references. See `household_disjoint/README.md`;
current comparison `code/compare_l1_disjoint_g1fix.py`, outputs in `corrected/`. [RAW] [ENS] [CKPT].

**if1_metric_check** (S4.1 HPO criterion). Exact-tuple IF1 and its rank agreement with the HPO criterion.
`if1_check.py`, `if1_leakfree.py`; independent re-computation `check/verify_if1.py` [RAW] [ENS].

**sigma_calibration** (S4.2, Table S12). `python sigma_lower_block.py` recomputes the lower block from
the shipped Layer-2 outputs [REPO]; the upper block is the defaults of `audit/layer2_historical_sigma.py` and
`main_experiments/rerun_audit_new.py`. The last two columns of the lower block (the norm of sigma(H0) and v(H))
are the columns `norm_H0` and `v_H` of `main_experiments/audits_v3/PAPER_xstate_v3/exp_ii_vS.csv`, written by
`build_vS_v3.py` of the same folder (main Eq. (43)) [REPO].

## Item -> script -> output

Paths are relative to `supplementary_experiments/` unless they start with another top-level folder.
`V3` stands for `main_experiments/audits_v3/PAPER_xstate_v3`.

| item | script | output | needs |
|---|---|---|---|
| S1 Figure S1 (fig:joint-transfer) | `V3/figures/make_transfer_figures_v3.py` | `fig_appB_joint_transfer.pdf`, `tableH_joint_transfer.csv`, `transfer_stats.json` | [PW] |
| S2 scenario-only rule; Table 5 (tab:baseline-counts) scenario-only row | `scenario_only_ablation/a27_l2_only.py` | `scenario_only_ablation/a27_protocol_summary.csv`, `a27_l1_rejections_l2.csv`, `a27_l2_only.log` | [REPO] |
| S2 projection-and-budget rule; Table 5 (tab:baseline-counts) projection-and-budget row; Sec. 4.8 Proposition 4 (empirical check); Table E4 work-from-home shares; Sec. 7.2 home-worker age composition | `projection_budget_rule/projection_budget_rule.py` | `projection_budget_rule/projection_budget_{cases,scenarios,summary}.csv`, `projection_budget_rule.log` | [PW] |
| S2 Table S1 (tab:srmse-sweep) | `srmse_threshold/threshold_sweep.py` | `srmse_threshold/threshold_sweep.csv`, `per_case_srmse.csv`, `threshold_sweep.log` | [REPO] |
| S3.1 Table S2 (tab:layerwise_outcomes) | `V3/figures/make_paper_tables_v3.py` | `V3/figures/tables/tab_layerwise_outcomes.tex` | [REPO] |
| S3.2 Figure S2 (fig:l2-abnormality); Sec. 7.1 (the chi_H decomposition is main Table E2, see `main_experiments/README.md`) | `V3/ablation_l2/run_ensemble_table.py`, `make_L2_semantics_figure.py` | `V3/ablation_l2/ensemble_results.csv`, `V3/figures/pdf/fig_L2_abnormality_vs_drift.pdf` | figure [REPO]; SRMSE_J [ENS] [PW] |
| S3.3 Table S3 (tab:layer3_diagnostics), Figure S3 (fig:l3-stress); Sec. 7.1 | `make_paper_tables_v3.py`; `V3/l3_stress_case.py`, `l3_counterfactual_telework.py`, `make_figures_v3.py` | `tab_layer3_diagnostics.tex`; `V3/l3_stress/`, `V3/l3_counterfactual/`, `figD_L3_stress.pdf` | [REPO]; curves [ENS] |
| S3.4 Table S4 (tab:wfh-age-tx) | `V3/ablation_l2/make_wfh_age_tables.py` (step 21 of `regen_after_g1fix.sh`) | `V3/ablation_l2/wfh_age_{TX,OH,CA}_2024.{tex,csv}` | [PW] [RAW] |
| S3.5 Figure S4 (fig:lipschitz-transfer); Sec. 7.1 | `make_transfer_figures_v3.py` | `fig_prop3_marginal_transfer.pdf`, `tableG_marginal_transfer.csv` | [PW] |
| S3.6 null scale (sum-to-one null: mean 3.04-3.07, sd 0.61-0.62, Pr_0 0.0036-0.0039, 99.6th percentile; independent-normal null: 3.50, sd 0.66-0.67, 97.8th-98.0th percentile), gate sweep, kappa_2 and invalid-mass ladders, B0 ladder | `V3/graded_scores/layer2_pvalues.py` (exact values; `kappa_null_sim.py` is a Monte Carlo check of the independent-normal null); `V3/sensitivity/sensitivity_sweep.py`, `kappa_recheck.py` | `V3/graded_scores/layer2_null_by_scenario.csv`; `V3/sensitivity/*.csv`, `kappa_recheck.md` | [REPO] |
| S3.6 Table S5 (tab:tau-ladder) | `tau_ladder/*` | `tau_ladder/tab_tau_ladder.tex`, `tau_*.csv`, `figS_tau_ladder_D.pdf` | runs [ENS] [PW]; table [REPO] |
| S3.6 ensemble size (K = 10, 25 sub-ensembles); Sec. 7.1 | `ensemble_size/a10_subsample.py` | `ensemble_size/a10_subsample_{case,validcounts}.csv`, `a10_spread_all81.csv`, `a10_subsample.log` | [REPO] |
| S3.6 median realization instead of r*; Sec. 7.1 | `ensemble_size/a10_l3_median.py med,rstar`, `a10_D_compare.py` | `ensemble_size/a10_l3_med_rstar.csv`, `a10_D_med_vs_rstar.csv`, `a10_scenario_decision_med_vs_rstar.csv`, `*.log` | Layer 3 [ENS] [RAW]; comparison [REPO] |
| S3.7 observed 2013 sample as a benchmark; S5 | `oracle_2013_reference/run_oracle.py`, `validate.py`, `collect.py`, `per_attr.py` | `oracle_2013_reference/a9_oracle_table.csv`, `a9_oracle_all.csv`, `a9_production_context.csv`, `a9_D_per_attribute.csv`, `validation_single_realization_path.csv`, `run_oracle.log` | runs [RAW]; validation [ENS] [PW]; collection [PW] |
| S3.7 real-data reference chi_H^ref (10.41, 5.93, 6.99 in 2021) | `V3/graded_scores/calib_analyze.py` (see `main_experiments/README.md`) | `V3/graded_scores/calib_layer2_by_case.csv` (`chi_real40k_mean`) | [REPO]; draws [RAW] |
| S3.7 Table S6 (tab:sigma-sensitivity), exact thresholds; Sec. 7.2 | `sigma_sensitivity/*` | `sigma_sensitivity/results/*` | Layer 2 [REPO]; Layer 3 / D [ENS] [PW] |
| S3.8 Table S7 (tab:seed-robustness); Sec. 7.2 | `seed_robustness/*` | `seed_robustness/results/*` | [CKPT] [ENS] [PW]; table [REPO] |
| Sec. 5.3, App. B, S3.8 TTVAE record reuse across seeds | `seed_robustness/verify/ttvae_records.py` (all 50 realizations), `ttvae_ca_records.py` | `seed_robustness/verify/ttvae_records.log`, `ttvae_ca_records.log` | [ENS] [RAW] |
| S3.9 Table S8 (tab:truncated-priors); Sec. 7.1 | `truncated_priors/scripts/*` | `truncated_priors/certificate/*.csv`, `truncated_priors/diag/*.csv` | [ENS] [PW] |
| S4.1 household / group quarters | `household_gq/household_gq_share.py` | `household_gq/household_gq_share.log` | [RAW] |
| S4.1 income in constant dollars | `_pums_proc.py`; `income_deflation/code/relabel.py`, `extract_hh.py` | `income_deflation/results/income_shares_by_definition.csv` | [RAW] |
| S4.1 commute-mode coding (JWTRNS) | `jwtrns_coding/*.py` | `jwtrns_coding/results/*.csv` | [RAW] [ENS] [PW] |
| S4.1 splits and overlap rates (observed and expected under independent draws) | `iid_reference/code/reproduce_resample.py`, `verify_design.py`, `overlap_tv.py`; `iid_reference/independence/code/independence_test.py` | `iid_reference/out/*`, `iid_reference/results/overlap.csv`, `marginal_tv_fresh_vs_prod.csv`, `iid_reference/independence/out/*`, `iid_reference/logs/*` | [RAW] |
| S4.1 fresh reference sample: Layer-1 statistics and base-year fidelity | `iid_reference/code/make_fresh_test.py`, `run_l1_iid.py` (uses `household_disjoint/code/rerun_l1_paper_disjoint.py`), `control_check_iid.py`, `fidelity_iid.py` | `iid_reference/results/{l1_compare,l1_marginal_attr_compare,control_reproduction,fidelity_*}.csv` | [RAW] [ENS] [CKPT] |
| S4.1 fresh reference sample: valid count, selected priors, decisions | `iid_reference/code/compare_iid_g1fix.py`, `check_scenario_refs_g1fix.py` | `iid_reference/corrected/results/{certificate_L1_fresh,l1_headline,selected_priors}.csv`, `iid_reference/corrected/*.log`, `scenario_refs_check.json` | [RAW] [ENS] [PW] |
| S4.1 household-disjoint, IPW and placebo references | `household_disjoint/code/*` | `household_disjoint/results/*`, `refs/*.csv`, `corrected/` | [RAW] [ENS] [CKPT] |
| S4.1 hyper-parameter search (IF1, rank agreement) | `hpo/`, `if1_metric_check/if1_check.py`, `if1_leakfree.py`, `check/verify_if1.py` | `if1_metric_check/*.csv` | [RAW] [ENS] |
| S4.1 diagnostic rows | `hpo/fidelity_table.py`, certificate `--extras` | `main_experiments/audits_v3/PAPER_xstate_v3_extras/xstate_certificate_all.csv` | [REPO] |
| Table S9 (tab:hpo-budget-v3) | `python -m hpo.finalize --budget-table-only` (or `bash hpo/run_all.sh budget`) | `hpo/records/budget_table.csv` | [REPO] |
| Table S10 (tab:fidelity-v3); S5 | `hpo/fidelity_table_tex.py` | `main_experiments/tables/tab_fidelity_v3.tex` | [REPO] |
| S4.1 (hyper-parameter search) and S5 real-sample SRMSE (about 0.022, 0.015 to 0.030 across draws) | `iid_reference/code/fidelity_iid.py`, `household_disjoint/code/fidelity_disjoint.py` | `iid_reference/results/fidelity_yardsticks.csv` (rows `oracle_prodtest`, column `srmse_1_orig`), `household_disjoint/results/fidelity_oracle_floor.csv`; `fidelity_table_tex.py` prints it as a fixed string in the caption of `tab_fidelity_v3.tex` (the Supplementary Material moved it to the S4.1 text) | [RAW] |
| Table S11 (tab:condition-source-v3) | inputs: `hpo/records/final/{semapop_vae_<ST>_train_mu,ttvae_<ST>_prior}/aggregate.json`, `PAPER_xstate_v3_extras/xstate_certificate_all.csv` (no generator) | - | [REPO] |
| S4.2 and App. A.1 hard validity rules | `audit/layer1.py`, `main_experiments/l1_invalid_fix_shadow.py`, `truncated_priors/scripts/verify_ens_g1fix.py` | `truncated_priors/diag/reference_rule_violations.csv` | [RAW] for the reference check |
| Table S12 (tab:sigma-calibration) | upper block: defaults of `audit/layer2_historical_sigma.py` / `main_experiments/rerun_audit_new.py`; lower block: `sigma_calibration/sigma_lower_block.py`, last two columns (norm of sigma(H0), v(H)): `V3/build_vS_v3.py` | `sigma_calibration/sigma_lower_block.csv`; `V3/exp_ii_vS.csv` (`norm_H0`, `v_H`) | [REPO] |
| Table S13 (tab:hardrule-sensitivity); S4.2 extended hard rules; Sec. 7.2 | `hardrule_sensitivity/hardrule_sensitivity.py` | `hardrule_sensitivity/hardrule_{reference_check,invalid_mass,sensitivity}.csv`, `hardrule_sensitivity.log` | [ENS] [RAW] |

The authors also re-ran, from the ensembles and projected weights, the S4.1 fresh-reference and
household-disjoint collectors and the Table S9 budget step before release; all outputs matched the
shipped ones.

## Known limitations

- Some numbers are read from the shipped outputs and printed by no script: "SRMSE_J monotone in all 18
  pairs" and its 0.97-3.35 range (`ensemble_results.csv`), the 5/18/8 crossing counts of S3.2, the
  work-from-home share at tau* (tau runs), the commute term 4.43 of S3.7, and the HPO facts of the SemaPop-VAE+ item
  of S4.1 (trials #16/#17, extra trials). These come from the Optuna databases in `hpo/records/studies/`, which also
  hold the per-prior search details that S4.1 summarizes only briefly.
- Tables S9 and S11 were typed by hand from the shipped CSVs. Table S10 was retyped from `tab_fidelity_v3.tex`, with
  the columns reordered to CA, OH, TX and the rows and caption edited; the values are unchanged. Table S7 relabels
  `seed_robustness/results/seed_robustness_table.tex` (heading of block A; the gamma_min values of California 2024
  on a row of their own); the values are unchanged.
- `jwtrns_coding/analyze_jw.py` and `ensemble_size/a10_D_compare.py` still compute gamma_min with the pooled v(H)
  of an earlier revision (`V3/exp_ii_vH.csv`, one value per horizon). These columns (`gamma_min` of
  `jw_scenarios.csv`, `gmin_*` of `a10_scenario_decision_med_vs_rstar.csv`) are not reported in the paper; the
  residuals, selected priors and decisions of both scripts do not depend on v(H).
- `sigma_sensitivity/code/make_figE_postproj.py` writes its LaTeX table to the same file as step 09 of
  `regen_after_g1fix.sh` (`main_experiments/tables/tab_selected_prior_budget_v3.tex`). The authors ran
  step 09 after it; do the same.
- `seed_robustness/cmds/*.sh` pass `--sample-batch 32768` for TabDDPM. The audited CA/TX seed runs
  regenerated the ensembles at 4096 with `tabddpm_gen_shard.py` (see `g1fix_audit_*.sh`,
  `launch_*_gen.sh`).
- `iid_reference/` (`verify_design.py`, `make_fresh_ref.py`, the independence test) and
  `income_deflation/` (`extract_hh.py`, `raw_shares.py`) read the raw 2013 state files
  `data/pums13/{person,housing}_2013_<ST>_full.csv`, which no shipped script produces (available on
  request).
- The logs were written in the authors' working tree, so they show its folder names (for example
  `audits_v3_referee/tau` for `tau_ladder/`); `popaudit_paths.py` lists the mapping.
