"""Score X25519MLKEM768 ClientHellos of several client stacks with CIC-trained detectors (post hoc).

Same models, feature variants and thresholds as transfer_cic.py (RF and XGBoost with five model seeds, LR; trained on the
CIC-PQC_OAV predefined train split; valF1 and fpr1 thresholds from its validation split), applied to one vector per
captured ClientHello. Mapping (no offset: each stack's own record length on the wire):
  e2_client_record_len <- TLS record length of the ClientHello
  e2_client_size       <- length of the first non-GREASE key share (CIC's handling of several shares is undocumented;
                          the alternative "X25519MLKEM768 share" gives the same 1,216 bytes for every stack tested)
  e1_alg_suite_*       <- group selected by the server (0x11EC -> "Unknown(0x11ec)", as CIC encodes it)
  e9_conn_outcome      <- Success; e8_proto_context <- TLS 1.3
Usage: python transfer_clients.py CIC_FEATURES CIC_MANIFEST CH_CLIENTHELLOS_CSV OUT_DIR"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier

cic_f, cic_m, chf, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
f = pd.read_csv(cic_f); m = pd.read_csv(cic_m); m["ID"] = m["ID"].astype(str).str.replace(r"\.pcap$", "", regex=True)
C = f.merge(m, on="ID", how="left", validate="one_to_one")
ALG = ["e1_alg_suite_Unknown(0x11eb)", "e1_alg_suite_Unknown(0x11ec)", "e1_alg_suite_mlkem1024", "e1_alg_suite_mlkem768", "e1_alg_suite_x25519", "e1_alg_suite_nan"]
BASE = ["e2_client_size", "e2_client_record_len", "e9_conn_outcome_Failure", "e9_conn_outcome_Incomplete", "e9_conn_outcome_Success",
        "e8_proto_context_TLSv1.2_or_older", "e8_proto_context_TLSv1.3"]
VARIANTS = {"P": ALG + BASE, "P-noenc": BASE}

H = pd.read_csv(chf)
H = H[H.selected_group == "0x11ec"].reset_index(drop=True)      # sessions that negotiated X25519MLKEM768
X = pd.DataFrame(0.0, index=H.index, columns=ALG + BASE)
X["e1_alg_suite_Unknown(0x11ec)"] = 1.0
X["e2_client_size"] = H.first_real_ks_len.astype(float); X["e2_client_record_len"] = H.record_len.astype(float)
X["e9_conn_outcome_Success"] = 1.0; X["e8_proto_context_TLSv1.3"] = 1.0


def mk(n, seed=0):
    if n == "RF": return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    if n == "XGB": return XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=1, verbosity=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def thr_f1(y, s):
    p, r, t = precision_recall_curve(y, s); f1 = 2 * p * r / np.maximum(p + r, 1e-12); return float(t[int(np.nanargmax(f1[:-1]))])


def thr_fpr(sn, fpr=0.01):
    q = np.quantile(sn, 1 - fpr); return float(np.nextafter(q, np.inf)) if np.mean(sn >= q) > fpr else float(q)


sp = C.split.to_numpy(); y = C.label.to_numpy().astype(int); tr, va = sp == "train", sp == "val"
rows = []
for v, cols in VARIANTS.items():
    Xc = C[cols].astype(float).fillna(-1); Xt = X[cols].astype(float)
    for n in ["RF", "XGB", "LR"]:
        for seed in range(1 if n == "LR" else 5):
            mdl = mk(n, seed).fit(Xc[tr], y[tr]); sv = mdl.predict_proba(Xc[va])[:, 1]; st = mdl.predict_proba(Xt)[:, 1]
            for tn, thr in [("valF1", thr_f1(y[va], sv)), ("fpr1", thr_fpr(sv[y[va] == 0]))]:
                for cl, k in H.groupby("client").groups.items():
                    rows.append(dict(variant=v, model=n, seed=seed, threshold=tn, client=cl, n=len(k),
                                     record_len=" ".join(map(str, sorted(set(H.record_len[k])))), score_median=float(np.median(st[k])),
                                     thr=thr, flagged=float((st[k] >= thr).mean())))
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "TRANSFER_clients_raw.csv"), index=False)
S = R.groupby(["client", "record_len", "variant", "threshold", "model"]).flagged.mean().unstack("model").reset_index()
S.to_csv(os.path.join(out, "TRANSFER_clients.csv"), index=False)
cfg = R.groupby(["client", "variant", "threshold", "model"]).flagged.mean().reset_index()
cnt = cfg.groupby("client").flagged.agg(configs="size", flag_all=lambda x: int((x >= 0.995).sum()), flag_none=lambda x: int((x <= 0.005).sum()))
cnt.to_csv(os.path.join(out, "TRANSFER_clients_counts.csv"))
pd.set_option("display.width", 220); print((S.set_index(["client", "record_len", "variant", "threshold"]) * 100).round(1).to_string()); print(cnt.to_string())
print("distinct vectors:", len(X.drop_duplicates()), "record lengths per client:", H.groupby("client").record_len.unique().to_dict())
