"""Shared definitions for the PQC-OAV experiments (CIC-PQC_OAV v1).

Everything that defines *what* is measured lives here, so that the frozen protocol
(protocol.json) can be generated from it and hashed before confirmatory runs.
"""
import hashlib, json
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve

# ---------------------------------------------------------------------------- feature groups (all 32 features, each in exactly one group)
GROUPS = {
    # deterministic L1/L2 rule indicators (connection outcome, unknown / missing suite or signature)
    "rule": ["e9_conn_outcome_Failure", "e9_conn_outcome_Incomplete", "e9_conn_outcome_Success",
             "e1_alg_suite_Unknown(0x11eb)", "e1_alg_suite_Unknown(0x11ec)", "e1_alg_suite_nan",
             "e3_sig_alg_Unknown(0x0028)", "e3_sig_alg_nan"],
    # protocol-version context and TLS<=1.2 parser fields
    "protocol": ["e3_cert_parsed", "e8_proto_context_TLSv1.2_or_older", "e8_proto_context_TLSv1.3",
                 "e1b_tls_version_SSL3.0", "e1b_tls_version_TLS1.0", "e1b_ciphersuite_2", "e1b_ciphersuite_54",
                 "e1b_ciphersuite_60", "e2b_tls_version_SSL3.0", "e2b_tls_version_TLS1.0", "e2b_ciphersuite_2",
                 "e2b_ciphersuite_54", "e2b_ciphersuite_60"],
    # features that only encode the key-exchange family
    "crypto_identity": ["e1_alg_suite_mlkem768", "e1_alg_suite_mlkem1024", "e1_alg_suite_x25519",
                        "e2_client_size", "e2_client_record_len"],
    # per-scenario size fingerprints (traffic volume)
    "size": ["e2c_total_bytes", "e2_server_record_len"],
    # timing and entropy
    "timing_entropy": ["e4_entropy_h", "e5_entropy_c", "e6_time_char", "e6b_flow_duration_ms"],
}
G = GROUPS
FEATURE_SETS = {
    "S1_full": G["rule"] + G["protocol"] + G["crypto_identity"] + G["size"] + G["timing_entropy"],
    "S2_rule_free": G["crypto_identity"] + G["size"] + G["timing_entropy"],
    "S3_traffic_behaviour": G["size"] + G["timing_entropy"],
    "S4_timing_entropy": G["timing_entropy"],
    "S5_crypto_reduced_legacy": G["rule"] + G["protocol"] + G["timing_entropy"],  # = the 8 Oct "behaviour only" set
}
FEATURE_SET_LABEL = {
    "S1_full": "Full (32)",
    "S2_rule_free": "Rule-free (11)",
    "S3_traffic_behaviour": "Traffic behaviour (6)",
    "S4_timing_entropy": "Timing + entropy (4)",
    "S5_crypto_reduced_legacy": "Crypto-reduced, keeps rule/protocol flags (25)",
}
# Sets without rule/protocol flags: NaN (which only occurs in rule-flagged sessions) is median-imputed
# from training data instead of the -1 sentinel, so missingness cannot leak the rule label.
MEDIAN_IMPUTE = {"S2_rule_free", "S3_traffic_behaviour", "S4_timing_entropy"}

SIGNAL_FREE = ["anomaly_hybrid_pki", "net_high_loss_pqc"]
LOOKALIKE = {"anomaly_hybrid_pki": "normal_mlkem768_rsa_cert", "net_high_loss_pqc": "normal_mlkem768_mldsa65_cert"}


def load(features_csv, manifest_csv):
    f = pd.read_csv(features_csv); m = pd.read_csv(manifest_csv)
    m["ID"] = m["ID"].astype(str).str.replace(r"\.pcap$", "", regex=True)
    d = f.merge(m, on="ID", how="left", validate="one_to_one").reset_index(drop=True)
    assert d["scenario_id"].notna().all()
    allf = [c for c in f.columns if c not in ("label", "split", "taxonomy", "ID")]
    assert sorted(allf) == sorted(FEATURE_SETS["S1_full"]), "feature groups do not cover the 32 features exactly"
    for c in allf:
        d[c] = d[c].astype(float)
    d["kem"] = np.select([d.e1_alg_suite_x25519 == 1, d.e1_alg_suite_mlkem768 == 1, d.e1_alg_suite_mlkem1024 == 1],
                         ["x25519", "mlkem768", "mlkem1024"], "other")
    d["cert"] = d["scenario_id"].str.extract(r"^normal_[A-Za-z0-9]+_(.+)_cert$")[0].fillna("n/a")
    return d


def rule_flag(d):
    """Deterministic L1/L2 detector: connection not successful, unknown/missing key-exchange suite,
    unknown signature algorithm, or TLS<=1.2 / legacy parser fields."""
    r = (d["e9_conn_outcome_Success"] != 1)
    for c in ["e1_alg_suite_Unknown(0x11eb)", "e1_alg_suite_Unknown(0x11ec)", "e1_alg_suite_nan",
              "e3_sig_alg_Unknown(0x0028)", "e8_proto_context_TLSv1.2_or_older",
              "e1b_tls_version_SSL3.0", "e1b_ciphersuite_2", "e1b_ciphersuite_54"]:
        r |= (d[c] == 1)
    return r.to_numpy()


def matrix(d, fs, train_mask):
    X = d[FEATURE_SETS[fs]].copy()
    if fs in MEDIAN_IMPUTE:
        med = X[train_mask].median()
        X = X.fillna(med).fillna(0)
    else:
        X = X.fillna(-1)
    return X.to_numpy()


def fingerprint(d, decimals=3):
    """Alsubhi-style raw round-3 fingerprint over all 32 features."""
    X = d[FEATURE_SETS["S1_full"]].round(decimals).fillna(-999)
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def grouped_split(d, seed, frac=(0.6, 0.2, 0.2), decimals=3):
    """Scenario-stratified, fingerprint-disjoint split: within each scenario, whole fingerprint groups
    are shuffled and assigned to train/val/test so no fingerprint straddles two partitions.
    Groups shared across scenarios are assigned once (by their first scenario) to keep disjointness."""
    rng = np.random.RandomState(seed)
    fp = fingerprint(d, decimals)
    split = np.empty(len(d), dtype=object)
    assigned = {}
    for s in sorted(d.scenario_id.unique()):
        idx = np.where(d.scenario_id.to_numpy() == s)[0]
        groups = pd.Series(idx).groupby(fp[idx]).apply(list)
        keys = list(groups.index); rng.shuffle(keys)
        n = len(idx); cut1, cut2 = frac[0] * n, (frac[0] + frac[1]) * n; run = 0
        for k in keys:
            rows = groups[k]
            if k in assigned:
                part = assigned[k]
            else:
                part = "train" if run < cut1 else ("val" if run < cut2 else "test")
                assigned[k] = part
            split[rows] = part; run += len(rows)
    return split


def thr_f1(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[int(np.nanargmax(f[:-1]))])


def thr_fpr(s_normal, fpr=0.01):
    q = np.quantile(s_normal, 1 - fpr)
    return float(np.nextafter(q, np.inf)) if np.mean(s_normal >= q) > fpr else float(q)


def protocol_dict():
    return {
        "dataset": "CIC-PQC_OAV v1: ml_features_and_labels.csv + scenario_manifest.csv (.pcap stripped from manifest IDs)",
        "feature_groups": GROUPS, "feature_sets": FEATURE_SETS, "median_impute_sets": sorted(MEDIAN_IMPUTE),
        "signal_free_scenarios": SIGNAL_FREE,
        "rule_detector": "conn_outcome != Success OR alg_suite in {Unknown(0x11eb), Unknown(0x11ec), nan} OR sig_alg Unknown(0x0028) OR TLS<=1.2 context OR legacy SSL3.0 / ciphersuite 2 / 54",
        "tasks": {"A_full": "all sessions", "B_L3": "rule-negative sessions only (behavioural anomalies)"},
        "data_variants": {"D_all": "all 21 scenarios", "D_corr": "signal-free scenarios removed (reported separately, not relabelled)"},
        "split": "scenario-stratified, raw round-3 fingerprint-disjoint 60/20/20; seeds 0-9",
        "models": {"RF": "RandomForest n_estimators=200", "XGB": "XGBClassifier n_estimators=200 logloss", "LR": "StandardScaler + LogisticRegression max_iter=3000"},
        "thresholds": {"valF1": "maximise F1 on validation", "fpr1": "99th percentile of validation normal scores"},
        "metrics": ["precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "per-scenario recall"],
        "uncertainty": "mean and sd over 10 split seeds; 95% percentile interval over seeds x 200 test bootstrap resamples",
        "status": "CIC-based results are exploratory (the data were inspected before this protocol was written). The confirmatory, locked test is the independently generated testbed data (Day 2-3).",
    }


def write_protocol(path):
    p = protocol_dict(); txt = json.dumps(p, indent=2, sort_keys=True)
    h = hashlib.sha256(txt.encode()).hexdigest()
    with open(path, "w", newline="\n") as fh:
        fh.write(txt)
    return h
