# Script-to-table/figure map

Each table and figure is listed with the script that produces its numbers and the output file that holds them. Paths are relative to the repository root. PQC-OAV (CIC-PQC_OAV v1) scripts are in `cic_audit/scripts/` and write to `cic_audit/results/`; testbed scripts are in `testbed/scripts/` and write to `testbed/results/<run>/`. `sh reproduce_all.sh` reruns everything except traffic generation and ClientHello capture. Figures: `figures_data/make_figures.py` (writes PDFs, PNGs and figure-source CSVs).

## Main manuscript

| Item | Content | Script | Output file(s) |
|---|---|---|---|
| Table 1 | Claims, evidence, status, prior work | summary of the rows below | — |
| Table 2 | Dataset page vs release | `documentation_check.py` | `indep/DOC_page_vs_release.csv` |
| Table 3 | Scenarios and claim classes | `audit_records.py`, `documentation_check.py` | `AUDIT_scenarios.csv`, `AUDIT_rule_coverage.csv`, `indep/DOC_taxonomy.csv` |
| Table 4 | Notation | — | — |
| Fig. 1 | Study design | `figures_data/make_figures.py` | `fig1_study_design.pdf` |
| Fig. 2 | Two-questions map | `ident_audit.py`; `figures_data/make_figures.py` | `IA_table.csv`, `figure_two_questions.csv` |
| Text, Sect. 5.1 | Single- and two-frame identities, cross-family deltas | `byte_accounting.py`; `independent_record_check.py` | `AUDIT_byte_accounting.csv`; `indep/INDEP_single_frame.csv`, `INDEP_two_record.csv`, `INDEP_cross_family_deltas.csv`, `INDEP_record_checks.txt` |
| Table 5 | Established / inferred / unknown | as Sect. 5.1, `audit_records.py` | `AUDIT_hybrid_vs_rsa.csv`, `AUDIT_cic_loss_indicators.csv` |
| Fig. 3 | Frame-level bytes | `byte_accounting.py`; `figures_data/make_figures.py` | `figure_frame_bytes.csv` |
| Text, Sect. 5.2 | Hybrid PKI vs RSA; capture dates; coincident rows | `independent_record_check.py` | `indep/INDEP_record_checks.txt` |
| Text, Sect. 5.4 | Record-supported layer | `record_supported_labels.py` | `RECORD_layer_summary.csv` (the layer itself, `RECORD_supported_labels.csv`, is rebuilt by the script and not redistributed) |
| Text, Sect. 6 | Derivative | `junaid_derivative_audit.py` | `junaid/JUNAID_*.csv` |
| Table 6 | Testbed hypotheses | `tb_analysis.py` (run1, run2) | `TB_H1H2_c2st.csv`, `TB_holdouts.csv`, `TB_H4_cic_rule.csv`, `TB_H5_summary.csv` |
| Fig. 4a | Loss sweeps | `loss_sweep.py`, `loss_rate_fit.py` (hs1–hs3 pooled; hs4) | `hs_pooled3/LOSS_sweep_pooled.csv`, `hs_pooled3/LOSS_rate_fit.csv`, `hs4/LOSS_sweep.csv`, `hs4_fit/LOSS_rate_fit.csv` |
| Fig. 4b | Mixture model | `loss_mixture.py` | `hs_pooled3/LOSS_mixture_profile.csv`, `LOSS_mixture_summary.csv` |
| Table 7 | ClientHello lengths per client stack | `client_hellos.py`, `client_hellos_extract.py` | `testbed/data/ch1/CH_summary.csv`, `CH_clienthellos.csv` |
| Table 8 | Transfer verdicts per stack | `transfer_clients.py`; PT: `transfer_cic.py` | `ch1/TRANSFER_clients.csv`, `TRANSFER_clients_counts.csv`; `hs1/TRANSFER_cic_to_testbed.csv` |
| Fig. 5 | Transfer scores vs thresholds | `transfer_clients.py`, `transfer_cic.py`; `figures_data/make_figures.py` | `ch1/TRANSFER_clients_raw.csv`, `hs1/TRANSFER_margins.csv`, `figure_transfer_scores.csv` |
| Table 9 | Per-scenario recall | `repeated_splits.py`, `per_scenario_recall.py` | `TABLE_per_scenario_recall.csv` |
| Text, Sect. 9.1 | Observable share; predefined split; prevalence | `ceiling_per_split.py`, `predefined_diagnostic.py` | `AUDIT_ceiling_per_split.csv`, `AUDIT_predefined_per_scenario.csv`, `RS_summary.csv` |
| Fig. 6 | Operating envelope | `repeated_splits.py`; `figures_data/make_figures.py` | `RS_envelope_raw.csv`, `figure6_operating_envelope.csv` |
| Table 10 | Two-sample tests (tuned learners, 1,000 permutations) | `ident_audit.py`, `c2st_grouped.py`, `c2st_strengthen.py` | `IA_table.csv`, `AUDIT_c2st_grouped.json`, `c2st_extended/C2ST_tuned.csv`, `c2st_extended/C2ST_perm1000.csv` |
| Table 11 | G1 false alarms | `generalisation_v2.py`, `generalisation_tables.py`, `g1_extended.py` | `TABLE_G1_false_alarms.csv`, `G1_extended_summary.csv` |
| Text, Sect. 9.3 | SHAP (XGBoost, log-odds), G2, rules | `predefined_diagnostic.py`, `generalisation_tables.py`, `audit_records.py` | `D_shap_global_mean_abs.csv`, `TABLE_G2_kem_cic.csv`, `AUDIT_rule_coverage.csv` |
| Table 12 | Checklist | — | — |
| Text, Sect. 10.1 | Checklist on the NetFlow data | `checklist_second_dataset.py` | `junaid/CHECKLIST_nf_ids2018.csv` |

## Supplementary material

| Item | Content | Script | Output file(s) |
|---|---|---|---|
| Table S1 | Literature limitations | literature | — |
| Table S2 | Hashes | `documentation_check.py` | `indep/DOC_hashes.txt` |
| Table S3 | Raw record fields | `independent_record_check.py` (field inventory) | — |
| Table S4 | Observable share per split | `ceiling_per_split.py` | `TABLE_ceiling_ten_splits.csv` |
| Table S5 | Fingerprint-rounding sensitivity | `fingerprint_sensitivity.py`, `fingerprint_split_sensitivity.py` | `AUDIT_fingerprint_split_sensitivity_summary.csv` |
| Table S6 | Tuned vs default XGBoost, per scenario | `c2st_strengthen.py tuning` | `c2st_extended/XGB_tuning_per_scenario.csv` |
| Table S7 | Permutation tests and Holm | `c2st_strengthen.py perm` | `c2st_extended/C2ST_perm1000.csv` |
| Table S8 | Power | `c2st_strengthen.py power` | `c2st_extended/C2ST_power.csv` |
| Table S9 | Look-alike rule sensitivity | `c2st_strengthen.py lookalike` | `c2st_extended/LOOKALIKE_sensitivity.csv` |
| Table S10 | C2ST against every legitimate family | `c2st_strengthen.py lookalike` | `c2st_extended/C2ST_all_families.csv` |
| Tables S11–S12 | G1, all ten families | `g1_extended.py` | `G1_extended_summary.csv` |
| Table S13 | Feature sets | `repeated_splits.py` | `RS_summary.csv` |
| Table S14 | Generalisation per model | `generalisation_tables.py` | `TABLE_generalisation.csv`, `TABLE_generalisation_per_model.csv` |
| Table S15 | Rule predicates | `common.py` (`rule_flag`) | — |
| Table S16, Fig. S1 | Frame-level byte accounting | `byte_accounting.py` | `AUDIT_byte_accounting.csv`, `AUDIT_byte_values.csv` |
| Table S17 | Main-run loss indicators | `audit_loss.py` | `run1/AUDIT_loss_indicators_run1.csv`, `run2/…` |
| Table S18 | Handshake-only sweeps | `loss_sweep.py` | `hs_pooled3/LOSS_sweep_pooled.csv`, `hs4/LOSS_sweep.csv` |
| Table S19 | Mixture profile | `loss_mixture.py` | `hs_pooled3/LOSS_mixture_profile.csv` |
| Fig. S2 | C2ST, PQC-OAV vs testbed | `figures_data/make_figures.py` | — |
| Fig. S3 | Planned H3 comparison | `figures_data/make_figures.py` | `figureS3_h3_comparison.csv` |
| Table S20 | Whole-key-exchange holdout | `tb_explore.py` | `run1/TBX_H3b_kem_all_out.csv` |
| Table S21 | Replication | `compare_runs.py` | `run2/REPLICATION_compare.csv` |
| Table S22 | ClientHello extensions | `client_hellos_extract.py` | `testbed/data/ch1/CH_clienthellos.csv` |
| Table S23 | Derivative tracing | `junaid_derivative_audit.py` | `junaid/JUNAID_rows.csv` |
| Table S24 | Checklist on the NetFlow data | `checklist_second_dataset.py` | `junaid/CHECKLIST_nf_ids2018.csv` |
| Table S25 | CIC-IDS2017 defects | literature | — |
| Table S26 | Record-supported layer | `record_supported_labels.py` | `RECORD_layer_summary.csv` |

The 30 records printed for manual inspection (`indep/INDEP_sample_records.txt`) are written by `independent_record_check.py` and are not redistributed.

Section, table and figure numbers that appear in comments inside the scripts refer to working drafts of the manuscript; this map is authoritative for the submitted version. Small derived quantities quoted in the text are collected by `testbed/scripts/paper_extras.py`. Software versions are listed in `ENVIRONMENT.txt`.

Graphical abstract: `figures_data/make_graphical_abstract.py` (writes `graphical_abstract.pdf/.png/.tif`).
