"""Audit of the Junaid et al. derivative (IEEE DataPort, "Hybrid Post-Quantum TLS 1.3 Network Flow Dataset ...", file
"Post_Quantum_TLS_CIC-PQC_OAV v1.csv"): do CIC-PQC_OAV's record-level problems carry over into it? Exploratory (added at
the final stage of the study, after the derivative's authors supplied it; not part of the hash-frozen plan).
The derivative is not redistributed; only aggregate results are written.

Usage: python -I junaid_derivative_audit.py JUNAID_CSV CIC_FEATURES CIC_MANIFEST OUT_DIR [--seeds N]

Method. The derivative carries CIC's 32 released features (same names), a Label column and nine appended "cryptographic"
columns, but no session or scenario identifier. Rows are traced back to CIC sessions as follows:
  1. CIC's missing values are filled with each column's median (the derivative contains no missing values, and these are
     the values it holds where CIC is missing: e5 5.7787, e6 1.2, e2_client_size 1184, e2_server_record_len 5330).
  2. A row is an exact copy if its 32 features equal those of a CIC session (rounded to 4 dp) after step 1.
  3. Every row is assigned the CIC scenario(s) sharing its 27 protocol fields (all features except total bytes, the two
     entropies, the timing characteristic and the flow duration); scenarios that CIC releases with identical protocol
     fields stay merged (kem / alg mismatch); high latency and high loss, which also share all protocol fields, are split
     by flow duration (CIC: latency >= 1,386 ms, loss <= 416 ms; cut at the midpoint).
Outputs (OUT_DIR):
  JUNAID_rows.csv            rows per label and traced scenario: n, exact copies, altered rows, distinct total-byte values,
                             outcome counts, imputed server-record length
  JUNAID_checks.csv          one row per check quoted in the paper
  JUNAID_appended_cols.csv   each appended column: ROC-AUC against the label, and agreement of is_pq with the negotiated group
  JUNAID_c2st.csv            the two low-observability scenarios against their look-alike legitimate rows inside the
                             derivative (random forest, 200 trees, stratified 5-fold x 3, ROC-AUC): all rows, exact copies
                             only, altered rows only; and the share of altered rows whose entropy / timing values never occur
                             in any CIC session
  JUNAID_random_split.csv    exploratory: random 70/30 row split, three models, threshold at 100% test recall
                             (false-alarm rate and the share of flagged legitimate rows from the two look-alike families);
                             recall at a 1% false-alarm threshold for exact copies and altered rows of the two
                             low-observability scenarios, and for exact copies split by whether their nearest training row
                             (same protocol fields) is an altered, i.e. synthetic, anomalous row
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score
from xgboost import XGBClassifier

jf, cf, mf, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
NSEED = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 5
J = pd.read_csv(jf); C = pd.read_csv(cf); M = pd.read_csv(mf)
M["ID"] = M["ID"].astype(str).str.replace(r"\.pcap$", "", regex=True)
C = C.merge(M[["ID", "scenario_id"]], on="ID", how="left", validate="one_to_one")
F = [c for c in J.columns if c in C.columns]; assert len(F) == 32, len(F)
APP = [c for c in J.columns if c not in F and c != "Label"]
CONT = ["e2c_total_bytes", "e4_entropy_h", "e5_entropy_c", "e6_time_char", "e6b_flow_duration_ms"]
P = [c for c in F if c not in CONT]
LOOK_N = ["normal_mlkem768_rsa_cert", "normal_mlkem768_mldsa65_cert"]    # look-alike legitimate families (Section 5.1)
LOOK_A = ["anomaly_hybrid_pki", "net_high_loss_pqc"]                     # the two low-observability scenarios

CI = C.copy(); med = {}
for c in F:
    CI[c] = CI[c].astype(float)
    if CI[c].isna().any(): med[c] = float(CI[c].median()); CI[c] = CI[c].fillna(med[c])
assert J[F].isna().sum().sum() == 0
key = lambda d, cols: pd.util.hash_pandas_object(d[cols].astype(float).round(4), index=False)
CI["k"], J["k"] = key(CI, F), key(J, F); CI["pk"], J["pk"] = key(CI, P), key(J, P)
J["exact"] = J.k.isin(set(CI.k))
sc = {lab: CI[CI.label == lab].groupby("pk").scenario_id.agg(lambda s: "/".join(sorted(set(s)))) for lab in (0, 1)}
J["scenario"] = [sc[l].get(p, "NO_MATCH") for l, p in zip(J.Label, J.pk)]
# high latency and high loss share all protocol fields; CIC's durations separate them (latency >= 1,386 ms, loss <= 416 ms)
LL = J.scenario == "net_high_latency_pqc/net_high_loss_pqc"
lat_min = CI[CI.scenario_id == "net_high_latency_pqc"].e6b_flow_duration_ms.min(); loss_max = CI[CI.scenario_id == "net_high_loss_pqc"].e6b_flow_duration_ms.max()
ll_gap = int((LL & J.e6b_flow_duration_ms.between(loss_max, lat_min, inclusive="neither")).sum())
J.loc[LL, "scenario"] = np.where(J.loc[LL, "e6b_flow_duration_ms"] >= (lat_min + loss_max) / 2, "net_high_latency_pqc", "net_high_loss_pqc")

rows = []
for (lab, s), g in J.groupby(["Label", "scenario"]):
    oc = {o: int(g[f"e9_conn_outcome_{o}"].sum()) for o in ["Success", "Failure", "Incomplete"]}
    rows.append(dict(label=lab, scenario=s, n=len(g), exact_copies=int(g.exact.sum()), altered=int((~g.exact).sum()),
                     cic_sessions=int((CI.label == lab).mul(CI.scenario_id.isin(s.split("/"))).sum()),
                     total_bytes_values=";".join(map(str, sorted(g.e2c_total_bytes.astype(int).unique())[:6])),
                     server_record_len_values=";".join(map(str, sorted(g.e2_server_record_len.unique())[:4])), **oc))
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "JUNAID_rows.csv"), index=False)

alt = J[(J.Label == 1) & ~J.exact]
hyb = J[J.scenario == "anomaly_hybrid_pki"]; ex = J[J.scenario == "threat_data_exfil"]
nrsa = CI[CI.scenario_id == "normal_mlkem768_rsa_cert"]
chk = {
    "rows": len(J), "legitimate_rows": int((J.Label == 0).sum()), "anomalous_rows": int((J.Label == 1).sum()),
    "legitimate_rows_exact_cic": int(J[J.Label == 0].exact.sum()), "cic_legitimate_sessions": int((CI.label == 0).sum()),
    "anomalous_rows_exact_cic": int(J[J.Label == 1].exact.sum()), "anomalous_rows_altered": len(alt),
    "cic_anomalous_sessions": int((CI.label == 1).sum()),
    "cic_anomalous_vectors_present": int(CI[CI.label == 1].k.isin(set(J.k)).sum()),
    "rows_without_cic_protocol_match": int((J.scenario == "NO_MATCH").sum()),
    "altered_rows_offgrid_any_entropy_or_timing": int(np.column_stack([~alt[c].round(4).isin(set(CI[c].round(4))) for c in ["e4_entropy_h", "e5_entropy_c", "e6_time_char"]]).any(axis=1).sum()),
    "legitimate_rows_offgrid_any_entropy_or_timing": int(np.column_stack([~J[J.Label == 0][c].round(4).isin(set(CI[c].round(4))) for c in ["e4_entropy_h", "e5_entropy_c", "e6_time_char"]]).any(axis=1).sum()),
    "altered_rows_protocol_fields_unchanged": int(alt.pk.isin(set(CI.pk)).sum()),
    **{f"altered_rows_offgrid_{c}": int((~alt[c].isin(set(CI[c]))).sum()) for c in CONT},
    "hybrid_rows": len(hyb), "hybrid_rows_10412_bytes": int((hyb.e2c_total_bytes == 10412).sum()),
    "hybrid_protocol_key_equals_mlkem768_rsa": int(hyb.pk.isin(set(nrsa.pk)).sum()),
    "mlkem768_rsa_legit_rows": int((J.scenario == "normal_mlkem768_rsa_cert").sum()),
    "exfil_rows": len(ex), "exfil_success": int(ex.e9_conn_outcome_Success.sum()),
    "exfil_incomplete": int(ex.e9_conn_outcome_Incomplete.sum()), "exfil_failure": int(ex.e9_conn_outcome_Failure.sum()),
    "exfil_server_record_len_5330": int((ex.e2_server_record_len == 5330).sum()),
    "mimicry_rows_server_record_len_5330": int((J[J.scenario == "model_gray_rsa_mimicry"].e2_server_record_len == 5330).sum()),
    "tls12_rows_client_size_1184": int((J[J.scenario == "anomaly_pqc_over_tls12"].e2_client_size == 1184).sum()),
    "cic_legit_families_with_server_record_len_5330": ";".join(sorted(CI[(CI.label == 0) & (CI.e2_server_record_len == 5330)].scenario_id.unique())),
    "latency_loss_rows_in_duration_gap": ll_gap,
    "lookalike_share_of_legitimate_rows": float(J[J.Label == 0].scenario.isin(LOOK_N).mean()),
    "lookalike_twin_share_of_anomalous_rows": float(J[J.Label == 1].scenario.isin(LOOK_A).mean()),
    **{f"median_fill_{c}": v for c, v in med.items()},
}
pd.Series(chk).to_csv(os.path.join(out, "JUNAID_checks.csv"), header=["value"])

grp = np.select([J["e1_alg_suite_x25519"] == 1, J["e1_alg_suite_mlkem768"] == 1, J["e1_alg_suite_mlkem1024"] == 1,
                 J["e1_alg_suite_Unknown(0x11ec)"] == 1, J["e1_alg_suite_Unknown(0x11eb)"] == 1],
                ["X25519", "ML-KEM-768", "ML-KEM-1024", "X25519MLKEM768", "SecP256r1MLKEM768"], "none")
A = [dict(column=c, auc_vs_label=roc_auc_score(J.Label, J[c]), min=J[c].min(), max=J[c].max(), n_negative=int((J[c] < 0).sum()),
          distinct_values=J[c].nunique()) for c in APP]
A += [dict(column=f"is_pq share | group={g}", auc_vs_label=np.nan, min=float(J.is_pq[grp == g].mean()), max=np.nan,
           n_negative=np.nan, distinct_values=int((grp == g).sum())) for g in sorted(set(grp))]
A += [dict(column="corr(handshake_duration, e6b_flow_duration_ms)", auc_vs_label=np.nan,
           min=float(np.corrcoef(J.handshake_duration, J.e6b_flow_duration_ms)[0, 1]), max=np.nan, n_negative=np.nan, distinct_values=np.nan),
      dict(column="rows with any negative kyber timing", auc_vs_label=np.nan, min=np.nan, max=np.nan,
           n_negative=int((J[["kyber_keygen_time", "kyber_encap_time", "kyber_decap_time"]] < 0).any(axis=1).sum()), distinct_values=np.nan)]
pd.DataFrame(A).to_csv(os.path.join(out, "JUNAID_appended_cols.csv"), index=False)

# separability inside the derivative: is it a property of the sessions or of the augmentation?
Q = []
for a, nfam in zip(LOOK_A, LOOK_N):
    A_, N_ = J[J.scenario == a], J[J.scenario == nfam]
    for subset, rows_ in [("all", A_), ("exact copies", A_[A_.exact]), ("altered", A_[~A_.exact])]:
        X = pd.concat([rows_, N_])[F].astype(float); yy = np.r_[np.ones(len(rows_)), np.zeros(len(N_))]
        auc = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1), X, yy, scoring="roc_auc",
                              cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)).mean()
        Q.append(dict(anomaly=a, lookalike=nfam, subset=subset, n_anomalous=len(rows_), n_legitimate=len(N_), c2st_auc=auc,
                      **{f"offgrid_{c}": float((~rows_[c].round(4).isin(set(CI[c].round(4)))).mean()) for c in ["e4_entropy_h", "e5_entropy_c", "e6_time_char"]},
                      offgrid_any=float(np.column_stack([~rows_[c].round(4).isin(set(CI[c].round(4))) for c in ["e4_entropy_h", "e5_entropy_c", "e6_time_char"]]).any(axis=1).mean()),
                      **{f"lookalike_offgrid_{c}": float((~N_[c].round(4).isin(set(CI[c].round(4)))).mean()) for c in ["e4_entropy_h", "e5_entropy_c", "e6_time_char"]}))
pd.DataFrame(Q).to_csv(os.path.join(out, "JUNAID_c2st.csv"), index=False)

# exploratory: the evaluation style the derivative invites (random row split), threshold set at 100% test recall
def mk(n, seed):
    if n == "RF": return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    if n == "XGB": return XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=1, verbosity=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
def thr_fpr(sn, fpr=0.01):  # as in common.py
    q = np.quantile(sn, 1 - fpr); return float(np.nextafter(q, np.inf)) if np.mean(sn >= q) > fpr else float(q)
S = []
for feats, cols in [("CIC 32", F), ("CIC 32 + appended", F + APP)]:
    X = J[cols].astype(float).to_numpy(); y = J.Label.to_numpy()
    for seed in range(NSEED):
        tr, te = train_test_split(np.arange(len(J)), test_size=0.3, stratify=y, random_state=seed)
        te_copy = np.isin(J.k.to_numpy()[te], J.k.to_numpy()[tr])
        # for exact copies of the two low-observability scenarios in test: is their nearest training row (same protocol
        # fields, standardised continuous fields) an altered (synthetic) anomalous row?
        nn_syn = np.zeros(len(te), bool); pk_np, ex_np = J.pk.to_numpy(), J.exact.to_numpy(); Z0 = J[CONT].astype(float).to_numpy()
        pos = {r: i for i, r in enumerate(te)}
        for a in LOOK_A:
            for g in np.unique(pk_np[(J.scenario == a).to_numpy()]):
                trg = tr[pk_np[tr] == g]; teg = te[(pk_np[te] == g) & (J.scenario.to_numpy()[te] == a) & ex_np[te]]
                if len(trg) == 0 or len(teg) == 0: continue
                Zg = Z0[pk_np == g]; mu, sd = Zg.mean(0), Zg.std(0) + 1e-9
                nb = trg[NearestNeighbors(n_neighbors=1).fit((Z0[trg] - mu) / sd).kneighbors((Z0[teg] - mu) / sd)[1][:, 0]]
                for r, b in zip(teg, nb): nn_syn[pos[r]] = (y[b] == 1) and not ex_np[b]
        for n in ["RF", "XGB", "LR"]:
            s = mk(n, seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]; yt = y[te]
            thr = s[yt == 1].min(); fl = s >= thr; nt = (yt == 0)
            fam = J.scenario.to_numpy()[te]; ex_te = J.exact.to_numpy()[te]
            S.append(dict(features=feats, seed=seed, model=n, auc=roc_auc_score(yt, s), fpr_at_full_recall=float(fl[nt].mean()),
                          lookalike_share_of_flagged_legit=float(np.isin(fam[nt & fl], LOOK_N).mean()) if (nt & fl).any() else np.nan,
                          lookalike_flagged=float(fl[nt & np.isin(fam, LOOK_N)].mean()),
                          other_legit_flagged=float(fl[nt & ~np.isin(fam, LOOK_N)].mean()),
                          **{f"recall_fpr1_{a}_{sub}": float((s[m_] >= q1).mean()) for q1 in [thr_fpr(s[nt])] for a in LOOK_A
                             for sub, m_ in [("exact", (fam == a) & ex_te), ("altered", (fam == a) & ~ex_te)]},
                          **{f"recall_fpr1_{a}_exact_nn_{lab}": float((s[m_] >= thr_fpr(s[nt])).mean()) if m_.any() else np.nan
                             for a in LOOK_A for lab, m_ in [("synthetic", (fam == a) & ex_te & nn_syn), ("other", (fam == a) & ex_te & ~nn_syn)]},
                          **{f"share_exact_nn_synthetic_{a}": float(nn_syn[(fam == a) & ex_te].mean()) for a in LOOK_A},
                          test_rows_with_exact_copy_in_train=float(te_copy.mean()),
                          test_anomalous_rows_with_exact_copy_in_train=float(te_copy[yt == 1].mean())))
S = pd.DataFrame(S); S.to_csv(os.path.join(out, "JUNAID_random_split.csv"), index=False)
pd.set_option("display.width", 250)
print(R.to_string(index=False)); print(pd.Series(chk).to_string()); print(pd.DataFrame(A).round(4).to_string(index=False))
print(pd.DataFrame(Q).round(3).to_string(index=False))
print(S.groupby(["features", "model"]).mean(numeric_only=True).drop(columns="seed").round(4).to_string())
