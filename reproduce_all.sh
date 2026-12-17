#!/bin/sh
# Rerun every analysis from the released data into a fresh output tree, then compare with the saved results.
# Usage: sh reproduce_all.sh CIC_FEATURES CIC_MANIFEST CIC_RAW_SESSIONS_JSONL OUT_DIR [JUNAID_CSV [JUNAID_NF_CSV]]
# JUNAID_CSV / JUNAID_NF_CSV (optional): the Junaid et al. derivative's CIC-PQC_OAV and NF-CSE-CIC-IDS2018-v3 files, not redistributed here.
# Needs the Python packages in ENVIRONMENT.txt; does not regenerate testbed traffic (that needs root and OpenSSL 3.5.4).
# Runtime: several hours on two cores (the repeated splits and generalisation tests dominate).
set -e
F=$(readlink -f "$1"); M=$(readlink -f "$2"); RAW=$(readlink -f "$3"); OUT=$(readlink -f "$4")
R=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/cic/indep" "$OUT/cic/c2st_extended" "$OUT/tb/run1" "$OUT/tb/run2" "$OUT/tb/hs1" "$OUT/tb/hs2" "$OUT/tb/hs3" "$OUT/tb/hs4" "$OUT/tb/hs4_fit" "$OUT/tb/hs_pooled" "$OUT/tb/hs_pooled3" "$OUT/tb/ch1" "$OUT/figures"
cd "$R/cic_audit/scripts"
python3 repeated_splits.py   --features "$F" --manifest "$M" --out "$OUT/cic"
python3 ident_audit.py       --features "$F" --manifest "$M" --out "$OUT/cic"
python3 generalisation_v2.py --features "$F" --manifest "$M" --out "$OUT/cic"
python3 generalisation_v2.py --features "$F" --manifest "$M" --out "$OUT/cic" --sets S5_crypto_reduced_legacy --tag _S5
python3 c2st_grouped.py "$F" "$M" "$OUT/cic"
python3 audit_records.py "$F" "$M" "$OUT/cic"
python3 ceiling_per_split.py "$F" "$M" "$OUT/cic/RS_raw.csv" "$OUT/cic"
python3 predefined_diagnostic.py "$F" "$M" "$OUT/cic"
python3 generalisation_tables.py "$OUT/cic"
python3 g1_extended.py "$F" "$M" "$OUT/cic" --rf-seeds 5
python3 per_scenario_recall.py "$OUT/cic"
python3 byte_accounting.py "$RAW" "$OUT/cic"
python3 fingerprint_sensitivity.py "$F" "$M" "$OUT/cic/AUDIT_fingerprint_sensitivity.csv"
python3 fingerprint_split_sensitivity.py "$F" "$M" "$OUT/cic"
python3 multiple_testing.py "$OUT/cic"
python3 record_supported_labels.py "$F" "$M" "$OUT/cic"
# documentation check, independent standard-library re-implementation, strengthened C2ST
python3 -I documentation_check.py "$F" "$M" "$RAW" "$OUT/cic/indep"
python3 -I independent_record_check.py "$RAW" "$OUT/cic/indep"
NJOBS=2 NPERM=1000 POWER_REPS=30 python3 c2st_strengthen.py "$F" "$M" "$OUT/cic/c2st_extended"
if [ -n "$5" ]; then python3 -I junaid_derivative_audit.py "$(readlink -f "$5")" "$F" "$M" "$OUT/cic/junaid"; fi
if [ -n "$6" ]; then python3 -I checklist_second_dataset.py "$(readlink -f "$6")" "$OUT/cic/junaid"; fi
cd "$R"
for r in run1 run2; do
  python3 testbed/scripts/tb_analysis.py testbed/data/$r "$OUT/tb/$r" --seeds 10
  python3 testbed/scripts/tb_explore.py  testbed/data/$r "$OUT/tb/$r" --seeds 10
  python3 testbed/scripts/audit_loss.py  testbed/data/$r --out="$OUT/tb/$r" --from-csv --mech=testbed/results/$r/AUDIT_loss_mechanism_$r.csv
  python3 testbed/scripts/prevalence.py  "$OUT/tb/$r"
done
python3 testbed/scripts/compare_runs.py testbed/data/run1 "$OUT/tb/run1" testbed/data/run2 "$OUT/tb/run2"
python3 testbed/scripts/loss_sweep.py testbed/data/hs1 "$OUT/cic/AUDIT_cic_loss_indicators.csv" "$OUT/tb/hs1"
python3 testbed/scripts/loss_sweep.py testbed/data/hs2 "$OUT/cic/AUDIT_cic_loss_indicators.csv" "$OUT/tb/hs2"
python3 testbed/scripts/loss_rate_fit.py "$OUT/cic/AUDIT_cic_loss_indicators.csv" "$OUT/tb/hs_pooled" testbed/data/hs1 testbed/data/hs2
python3 testbed/scripts/transfer_cic.py "$F" "$M" testbed/data/hs1 "$OUT/tb/hs1"
# low-rate run hs3, no-relay run hs4, mixture model, client stacks
python3 testbed/scripts/loss_sweep.py testbed/data/hs3 "$OUT/cic/AUDIT_cic_loss_indicators.csv" "$OUT/tb/hs3"
python3 testbed/scripts/loss_sweep.py testbed/data/hs4 "$OUT/cic/AUDIT_cic_loss_indicators.csv" "$OUT/tb/hs4"
python3 testbed/scripts/loss_rate_fit.py "$OUT/cic/AUDIT_cic_loss_indicators.csv" "$OUT/tb/hs_pooled3" testbed/data/hs1 testbed/data/hs2 testbed/data/hs3
python3 testbed/scripts/loss_rate_fit.py "$OUT/cic/AUDIT_cic_loss_indicators.csv" "$OUT/tb/hs4_fit" testbed/data/hs4
python3 testbed/scripts/loss_mixture.py "$OUT/cic/AUDIT_cic_loss_indicators.csv" "$OUT/tb/hs_pooled3" testbed/data/hs1 testbed/data/hs2 testbed/data/hs3
python3 testbed/scripts/client_hellos_extract.py testbed/data/ch1 && cp testbed/data/ch1/CH_*.csv "$OUT/tb/ch1/"
python3 testbed/scripts/transfer_clients.py "$F" "$M" testbed/data/ch1/CH_clienthellos.csv "$OUT/tb/ch1"
python3 testbed/scripts/clienthello_offset.py "$F" "$M" testbed/data/hs1/features.csv testbed/data/run1/features.csv testbed/data/run2/features.csv "$OUT/tb/hs1/TRANSFER_clienthello_offset.csv"
python3 figures_data/make_figures.py "$OUT/figures"
python3 testbed/scripts/compare_outputs.py "$R" "$OUT"
