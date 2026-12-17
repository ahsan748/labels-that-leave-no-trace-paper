"""Frozen analysis protocol for the PQC-TLS testbed (confirmatory test). Written and hashed on 9 Oct 2026
BEFORE any model was trained on testbed data. Only data-quality checks (counts, outcomes, realised impairment)
were looked at beforehand.  Run: python3 tb_protocol.py OUT.json  -> prints SHA-256.
"""
import hashlib, json, sys

GROUPS = {
    "crypto_identity": ["ch_group", "sh_group", "ch_keyshare_len", "ch_len"],
    "size": ["c2s_bytes", "s2c_bytes", "srv_flight_bytes", "srv_first_rec_len"],
    "timing": ["duration_ms", "hs_ms", "gap_mean_ms", "gap_std_ms", "gap_max_ms", "gap_cv", "size_entropy"],
    "transport": ["n_pkts", "retrans", "dup_ack", "n_rst"],
    "protocol_outcome": ["alert", "app_data_records", "tls_version", "n_client_hello"],
}
G = GROUPS
FEATURE_SETS = {
    "T1_full": G["crypto_identity"] + G["size"] + G["timing"] + G["transport"] + G["protocol_outcome"],
    "T2_no_crypto_identity": G["size"] + G["timing"] + G["transport"] + G["protocol_outcome"],
    "T3_traffic_behaviour": G["size"] + G["timing"] + G["transport"],
    "T4_timing_transport": G["timing"] + G["transport"],
}
# twin = the legitimate families an attack is compared with in the identifiability test
TWINS = {
    "hybrid_pki": "normal sessions with the same KEM and an RSA-2048 or ML-DSA-65 certificate (the two chains it mixes)",
    "high_loss": "normal sessions with the same KEM and certificate family",
    "high_latency": "same as high_loss", "high_jitter": "same as high_loss", "data_exfil": "same as high_loss",
    "downgrade_hrr": "normal sessions with KEM X25519 and an RSA-2048 certificate (what the session ends up as)",
    "kem_mismatch": "normal sessions with KEM ML-KEM-1024 and an RSA-2048 certificate",
}

PROTOCOL = {
    "data": "testbed run1: gen.py seed 0, 300 sessions per legitimate family (12), 80 per attack x KEM (4 KEMs) for hybrid_pki, "
            "high_loss (10% random drop both directions), high_latency (150 ms per chunk), high_jitter (N(20,40) ms per chunk), "
            "data_exfil; downgrade_hrr 107 x 3 offered groups; kem_mismatch 80. Features from extract.py (tshark 4.x).",
    "feature_groups": GROUPS, "feature_sets": FEATURE_SETS, "twins": TWINS,
    "missing_values": "median of training data (NaN occurs only for failed handshakes)",
    "H1_hybrid_pki_identifiable": "C2ST (RF, LR, kNN; 5-fold x 3) hybrid_pki vs twin, per KEM and pooled, sets T1-T4. "
                                   "Prediction: AUC >= 0.90 with T1-T3 (chain size is visible), contrasting CIC AUC 0.52.",
    "H2_loss_label_vs_realised": "C2ST high_loss vs twin, (a) all high_loss sessions, (b) those with >= 1 retransmission, "
                                 "(c) those with none. Prediction: (b) AUC >= 0.90, (c) AUC < 0.65; share of (c) reported.",
    "H3_kem_balanced_confound": "Leave-one-legitimate-KEM-out (all normal families of that KEM held out of train/val), "
                                "false-alarm rate on the held-out normals, T1 vs T3, RF/XGB/LR, thresholds valF1 and fpr1, seeds 0-9. "
                                "Prediction: lower than the CIC D_corr values for the same set type; report as is.",
    "H4_cic_rule_on_modern_hybrid": "Apply the CIC rule logic (key-exchange group outside {X25519, ML-KEM-768, ML-KEM-1024} => "
                                    "'Unknown' => anomaly) to the testbed normals. Prediction: 100% of X25519MLKEM768 normals flagged.",
    "H5_detection": "Random stratified (scenario x KEM) 60/20/20 splits, seeds 0-9, RF/XGB/LR, sets T1-T4, thresholds valF1/fpr1: "
                    "precision, recall, F1, FPR, ROC-AUC, PR-AUC, per-scenario recall (mean, sd, seeds x 200 bootstrap 95% interval). "
                    "Plus leave-one-attack-out recall at fpr1 (T3).",
    "H6_transfer_secondary": "Not run: CIC features cannot be recomputed exactly from pcaps (definitions not published); "
                             "only qualitative comparison.",
    "models": {"RF": "RandomForest n_estimators=200", "XGB": "XGBClassifier n_estimators=200 logloss", "LR": "StandardScaler + LogisticRegression max_iter=3000"},
    "thresholds": {"valF1": "maximise F1 on validation", "fpr1": "99th percentile of validation normal scores"},
    "deviations": "Any change after this hash is reported as a deviation in the paper.",
}

if __name__ == "__main__":
    txt = json.dumps(PROTOCOL, indent=2, sort_keys=True)
    open(sys.argv[1], "w", newline="\n").write(txt)
    print(hashlib.sha256(txt.encode()).hexdigest())
