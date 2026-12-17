"""Record-level audit of CIC-PQC_OAV v1.
Usage: python audit_records.py FEATURES_CSV MANIFEST_CSV OUT_DIR
Prints and writes: byte-total cardinality per scenario, outcome profile of anomaly scenarios,
taxonomy look-alike overlap, the CIC loss indicators (any-trace, handshake tail, >200 ms), dataset counts,
Table 2 (scenarios), Table 6 (key exchange by label) and rule coverage. All outputs are CSV files in OUT_DIR."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, FEATURE_SETS, rule_flag, grouped_split, SIGNAL_FREE

feat, man, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
d = load(feat, man)
# 1. byte totals per scenario
B = d.groupby("scenario_id").agg(n_distinct=("e2c_total_bytes", "nunique"), median=("e2c_total_bytes", "median"),
        min_bytes=("e2c_total_bytes", "min"), max_bytes=("e2c_total_bytes", "max"),
        duration_median_ms=("e6b_flow_duration_ms", "median")).reset_index()
B.to_csv(f"{out}/AUDIT_bytes_per_scenario.csv", index=False); print(B.to_string(index=False))
# 2. outcome profile of anomaly scenarios
a = d[d.label == 1]
O = a.groupby("scenario_id").agg(n=("label", "size"), success=("e9_conn_outcome_Success", "mean"),
        incomplete=("e9_conn_outcome_Incomplete", "mean"), failure=("e9_conn_outcome_Failure", "mean"),
        server_record_present=("e2_server_record_len", lambda s: s.notna().mean()),
        bytes_median=("e2c_total_bytes", "median"), duration_median_ms=("e6b_flow_duration_ms", "median"),
        client_share_median=("e2_client_size", "median")).reset_index()
O.to_csv(f"{out}/AUDIT_anomaly_outcomes.csv", index=False); print(O.round(3).to_string(index=False))
# 3. taxonomy look-alikes: shared exact feature vectors
f = FEATURE_SETS["S1_full"]
h = lambda s: set(pd.util.hash_pandas_object(d[d.scenario_id == s][f].fillna(-999), index=False))
ov = [dict(a=x, b=y, shared_exact_vectors=len(h(x) & h(y))) for x, y in [("anomaly_kem_mismatch", "raf_alg_mismatch"), ("model_gray_rsa_mimicry", "threat_data_exfil")]]
pd.DataFrame(ov).to_csv(f"{out}/AUDIT_taxonomy_overlap.csv", index=False); print(pd.DataFrame(ov).to_string(index=False))
# 4. CIC loss indicators against the look-alike family
L = d[d.scenario_id == "net_high_loss_pqc"]; T = d[d.scenario_id == "normal_mlkem768_mldsa65_cert"]
p99 = T.e6b_flow_duration_ms.quantile(.99); mode_bytes = T.e2c_total_bytes.mode()[0]
res = {"any_trace_loss": ((L.e2c_total_bytes != mode_bytes) | (L.e6b_flow_duration_ms > p99)).mean(),
       "any_trace_twin": ((T.e2c_total_bytes != mode_bytes) | (T.e6b_flow_duration_ms > p99)).mean(),
       "handshake_tail_loss": (L.e6b_flow_duration_ms > p99).mean(), "handshake_tail_twin": (T.e6b_flow_duration_ms > p99).mean(),
       "over_200ms_loss": (L.e6b_flow_duration_ms > 200).mean(), "over_200ms_twin": (T.e6b_flow_duration_ms > 200).mean(),
       "twin_p99_ms": p99}
pd.Series(res).round(4).to_csv(f"{out}/AUDIT_cic_loss_indicators.csv"); print(pd.Series(res).round(4).to_string())

# 5. dataset counts (Sections 1, 3.1)
leg = d[d.label == 0]; sp = d.split.value_counts()
C = {"sessions": len(d), "scenarios": d.scenario_id.nunique(), "legitimate_scenarios": leg.scenario_id.nunique(),
     "anomaly_scenarios": a.scenario_id.nunique(), "features_S1": len(FEATURE_SETS["S1_full"]), "legitimate": len(leg), "anomalies": len(a),
     "sessions_per_legit_family_min": int(leg.scenario_id.value_counts().min()), "sessions_per_legit_family_max": int(leg.scenario_id.value_counts().max()),
     **{f"predefined_{k}": int(v) for k, v in sp.items()},
     "anomaly_prevalence": len(a) / len(d), "legit_bytes_min": leg.e2c_total_bytes.min(), "legit_bytes_max": leg.e2c_total_bytes.max(),
     "legit_family_median_duration_ms_min": leg.groupby("scenario_id").e6b_flow_duration_ms.median().min(),
     "legit_family_median_duration_ms_max": leg.groupby("scenario_id").e6b_flow_duration_ms.median().max()}
pd.Series(C).to_csv(f"{out}/AUDIT_dataset_counts.csv", header=["value"]); print(pd.Series(C).to_string())
# 6. Table 2: scenarios, recorded key exchange, rule coverage
d["rule"] = rule_flag(d)
S2 = a.assign(rule=d.loc[a.index, "rule"]).groupby("scenario_id").agg(sessions=("label", "size"), kem=("kem", lambda x: ",".join(sorted(set(x)))),
        rule_flag_share=("rule", "mean")).reset_index()
S2.to_csv(f"{out}/AUDIT_scenarios.csv", index=False); print(S2.to_string(index=False))
# 7. Table 6: sessions by key exchange and label
K = d.groupby("kem").label.agg(legitimate=lambda x: int((x == 0).sum()), anomalous=lambda x: int((x == 1).sum())).reset_index()
K["anomaly_share"] = K.anomalous / (K.legitimate + K.anomalous)
K.to_csv(f"{out}/AUDIT_kem_by_label.csv", index=False); print(K.to_string(index=False))
# 8. rule coverage (Section 5.4)
RC = {"flagged_anomalies": int(d.rule[d.label == 1].sum()), "flagged_legitimate": int(d.rule[d.label == 0].sum()),
      "rule_recall": d.rule[d.label == 1].mean(), "scenarios_flagged": int((S2.rule_flag_share > 0).sum()),
      "scenarios_rule_negative": int((S2.rule_flag_share == 0).sum()),
      "taskB_ceiling": 1 - a[~d.rule[a.index]].scenario_id.isin(SIGNAL_FREE).mean(),
      "nan_rows_outside_rule_flag": int(d.loc[~d.rule, FEATURE_SETS["S1_full"]].isna().any(axis=1).sum()),
      "x11ec_scenarios": ",".join(sorted(d[d["e1_alg_suite_Unknown(0x11ec)"] == 1].scenario_id.unique()))}
pd.Series(RC).to_csv(f"{out}/AUDIT_rule_coverage.csv", header=["value"]); print(pd.Series(RC).to_string())

# 9. distinct byte totals per scenario with counts (Figure 3)
BV = d.groupby(["scenario_id", "e2c_total_bytes"]).size().rename("sessions").reset_index()
BV.to_csv(f"{out}/AUDIT_byte_values.csv", index=False)
