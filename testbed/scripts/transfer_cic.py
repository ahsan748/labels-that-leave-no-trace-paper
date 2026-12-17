"""Partial H6: train on CIC-PQC_OAV, score handshake-only testbed sessions on the fields whose meaning
is the same in both datasets. Exploratory (H6 was planned but could not be run in full because CIC's feature
definitions are not published).
Usage: python transfer_cic.py CIC_FEATURES CIC_MANIFEST TESTBED_RUN_DIR OUT_DIR

CIC-schema extractor for testbed sessions (handshake-only run from gen_handshake.py):
  e2_client_size        <- ClientHello key-share length (protocol-determined: 32 / 1184 / 1568 / 1216 bytes)
  e2_client_record_len  <- ClientHello length + 54 bytes (constant offset between the two client stacks, measured on the
                           legitimate X25519, ML-KEM-768 and ML-KEM-1024 families: 285/1429/1813 vs 231/1375/1759)
  e1_alg_suite_*        <- negotiated group, encoded as CIC encodes it (0x11EC X25519MLKEM768 -> "Unknown(0x11ec)")
  e9_conn_outcome_*     <- client outcome (Success / HandshakeFailure -> Failure)
  e8_proto_context_*    <- TLS 1.3
  e6b_flow_duration_ms  <- flow duration of the handshake-only TCP stream
Feature variants: P = protocol fields (group encoding, key-share size, record length, outcome, version);
                  P-noenc = P without the group one-hot; PT = P + flow duration.
Models: RF, XGBoost (200 trees; five model seeds, --seeds) and LR, trained on the CIC predefined train split; thresholds from the CIC validation split
(valF1 and fpr1, as in the paper). Tie rule: a session is flagged if its score >= threshold; the fpr1
threshold is the 99th percentile of validation normal scores, moved to the next representable value above it when more than
1% of validation normals share that score, so that tied normals are not flagged. Output: share of testbed sessions flagged, by family / loss rate."""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier

cic_f, cic_m, run, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
f = pd.read_csv(cic_f); m = pd.read_csv(cic_m); m["ID"] = m["ID"].astype(str).str.replace(r"\.pcap$", "", regex=True)
C = f.merge(m, on="ID", how="left", validate="one_to_one")
ALG = ["e1_alg_suite_Unknown(0x11eb)", "e1_alg_suite_Unknown(0x11ec)", "e1_alg_suite_mlkem1024", "e1_alg_suite_mlkem768", "e1_alg_suite_x25519", "e1_alg_suite_nan"]
BASE = ["e2_client_size", "e2_client_record_len", "e9_conn_outcome_Failure", "e9_conn_outcome_Incomplete", "e9_conn_outcome_Success",
        "e8_proto_context_TLSv1.2_or_older", "e8_proto_context_TLSv1.3"]
VARIANTS = {"P": ALG + BASE, "P-noenc": BASE, "PT": ALG + BASE + ["e6b_flow_duration_ms"]}

T = pd.read_csv(f"{run}/features.csv")
enc = {"x25519": "e1_alg_suite_x25519", "mlkem768": "e1_alg_suite_mlkem768", "mlkem1024": "e1_alg_suite_mlkem1024",
       "x25519mlkem768": "e1_alg_suite_Unknown(0x11ec)", "secp256r1mlkem768": "e1_alg_suite_Unknown(0x11eb)"}
X = pd.DataFrame(0.0, index=T.index, columns=ALG + BASE + ["e6b_flow_duration_ms"])
grp = T.cli_group.fillna("").str.lower()
for g, col in enc.items(): X.loc[grp == g, col] = 1.0
X.loc[~grp.isin(list(enc)), "e1_alg_suite_nan"] = 1.0
X["e2_client_size"] = T.ch_keyshare_len; X["e2_client_record_len"] = T.ch_len + 54
X["e9_conn_outcome_Success"] = (T.cli_outcome == "Success").astype(float); X["e9_conn_outcome_Failure"] = (T.cli_outcome != "Success").astype(float)
X["e8_proto_context_TLSv1.3"] = 1.0; X["e6b_flow_duration_ms"] = T.duration_ms
T["family"] = np.where(T.label == 0, T.kem + "+" + T.cert, "loss p=" + T.loss_p.map(lambda p: f"{100*p:g}%"))

def mk(n, seed=0):
    # single-threaded so that identical feature vectors always receive bit-identical scores: the testbed's ML-KEM-768
    # vectors equal CIC's legitimate ML-KEM-768 vectors and sit exactly at the fpr1 threshold, so multithreaded
    # summation noise (~1e-17) would otherwise decide whether they are flagged
    if n == "RF": return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    if n == "XGB": return XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=1, verbosity=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))

def thr_f1(y, s):
    p, r, t = precision_recall_curve(y, s); f1 = 2 * p * r / np.maximum(p + r, 1e-12); return float(t[int(np.nanargmax(f1[:-1]))])

def thr_fpr(sn, fpr=0.01):  # as in common.py / tb_analysis.py
    q = np.quantile(sn, 1 - fpr); return float(np.nextafter(q, np.inf)) if np.mean(sn >= q) > fpr else float(q)

sp = C.split.to_numpy(); y = C.label.to_numpy().astype(int); tr, va = sp == "train", sp == "val"
rows, margins = [], []
NSEED = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 5
for v, cols in VARIANTS.items():
    Xc = C[cols].astype(float).fillna(-1); Xt = X[cols].astype(float)
    for n in ["RF", "XGB", "LR"]:
        for seed in range(1 if n == "LR" else NSEED):  # model seeds (LR is deterministic)
            mdl = mk(n, seed).fit(Xc[tr], y[tr]); sv = mdl.predict_proba(Xc[va])[:, 1]; st = mdl.predict_proba(Xt)[:, 1]
            hyb = (T.family.str.startswith("x25519mlkem768")).to_numpy()
            sc_all = mdl.predict_proba(Xc)[:, 1]; te_ = sp == "test"
            mim = (C.scenario_id == "model_gray_rsa_mimicry").to_numpy(); nrm = te_ & (y == 0)
            sh = st[hyb]
            margins.append(dict(variant=v, model=n, seed=seed, distinct_vectors=int(len(np.unique(Xt[hyb].round(6), axis=0))),
                                score_median=float(np.median(sh)), score_min=float(sh.min()), score_max=float(sh.max()),
                                thr_valF1=thr_f1(y[va], sv), thr_fpr1=thr_fpr(sv[y[va] == 0]),
                                pct_of_cic_test_normals_below=float((sc_all[nrm] < np.median(sh)).mean()),
                                pct_of_cic_mimicry_below=float((sc_all[mim] < np.median(sh)).mean()),
                                cic_mimicry_score_median=float(np.median(sc_all[mim])), cic_normal_score_p99=float(np.quantile(sc_all[nrm], .99)),
                                # realised validation false-alarm rate of each threshold (tie rule: flag if score >= threshold;
                                # thr_fpr moves the threshold just above the 99th-percentile score when that score is shared by >1% of normals)
                                val_fpr_valF1=float((sv[y[va] == 0] >= thr_f1(y[va], sv)).mean()), val_fpr_fpr1=float((sv[y[va] == 0] >= thr_fpr(sv[y[va] == 0])).mean()),
                                val_distinct_normal_scores=int(len(np.unique(sv[y[va] == 0])))))
            for tn, thr in [("valF1", thr_f1(y[va], sv)), ("fpr1", thr_fpr(sv[y[va] == 0]))]:
                flag = st >= thr
                for fam, k in T.groupby("family").groups.items():
                    rows.append(dict(variant=v, model=n, seed=seed, threshold=tn, family=fam, n=len(k), flagged=float(flag[k].mean())))
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "TRANSFER_cic_to_testbed_raw.csv"), index=False)
M = pd.DataFrame(margins); M.to_csv(os.path.join(out, "TRANSFER_margins.csv"), index=False)
print(M.groupby(["variant", "model"]).mean(numeric_only=True).drop(columns="seed").round(4).to_string())
print("testbed X25519MLKEM768 ClientHello length + 54:", sorted(set((T[T.family.str.startswith("x25519mlkem768")].ch_len + 54).astype(int))), "; CIC mimicry ClientHello record length:", sorted(set(C[C.scenario_id == "model_gray_rsa_mimicry"].e2_client_record_len.dropna().astype(int))))
S = R.groupby(["variant", "model", "threshold", "family"]).flagged.agg(["mean", "min", "max"]).reset_index()
S.to_csv(os.path.join(out, "TRANSFER_cic_to_testbed.csv"), index=False)
P = S.pivot_table(index="family", columns=["variant", "threshold", "model"], values="mean")
pd.set_option("display.width", 250); print((100 * P).round(1).to_string())
