"""A record-supported annotation layer for CIC-PQC_OAV v1 (post hoc).
Usage: python record_supported_labels.py CIC_FEATURES CIC_MANIFEST OUT_DIR [--seeds 10]

Per session, records what the released record itself supports, without changing the released label:
  legitimate                 legitimate family (label 0)
  contradicted               anomaly_hybrid_pki (byte- and field-identical to ML-KEM-768 + RSA-2048) and
                             threat_data_exfil (no ServerHello, no application data)
  loss_trace / no_loss_trace net_high_loss_pqc sessions with / without the any-trace indicator (total bytes differ
                             from the look-alike's single value, or flow duration above the look-alike's 99th percentile)
  unresolved                 model_gray_rsa_mimicry (construction undocumented)
  not_contradicted           every other anomaly scenario
The observable class adds what the record does show (e.g. 'incomplete or failed handshake' for exfiltration).
Writes RECORD_supported_labels.csv (ID, scenario, released label, record status, observable class; no features)
and evaluates XGBoost (S1, D_all, valF1, the paper's ten fingerprint-disjoint splits) against both layers:
RECORD_layer_eval.csv (per split) and RECORD_layer_summary.csv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import load, matrix, grouped_split, thr_f1
from xgboost import XGBClassifier
f, m, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
NS = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 10
D = load(f, m); scen = D.scenario_id.to_numpy(); y = D.label.to_numpy().astype(int)
twin = D[D.scenario_id == "normal_mlkem768_mldsa65_cert"]
p99 = twin.e6b_flow_duration_ms.quantile(0.99); tot = twin.e2c_total_bytes.mode().iloc[0]
loss = scen == "net_high_loss_pqc"
trace = loss & ((D.e2c_total_bytes.to_numpy() != tot) | (D.e6b_flow_duration_ms.to_numpy() > p99))
status = np.where(y == 0, "legitimate", "not_contradicted").astype(object)
status[np.isin(scen, ["anomaly_hybrid_pki", "threat_data_exfil"])] = "contradicted"
status[scen == "model_gray_rsa_mimicry"] = "unresolved"
status[loss & trace] = "loss_trace"; status[loss & ~trace] = "no_loss_trace"
obs = {"anomaly_hybrid_pki": "ML-KEM-768 + RSA-2048 configuration (no post-quantum certificate observed)",
       "threat_data_exfil": "incomplete or failed handshake (ClientHello only)",
       "model_gray_rsa_mimicry": "incomplete or failed handshake under group 0x11EC"}
ocls = np.array([obs.get(s, "as labelled") if l == 1 else "legitimate" for s, l in zip(scen, y)], dtype=object)
ocls[loss & trace] = "loss trace observed"; ocls[loss & ~trace] = "no loss trace in the record"
L = pd.DataFrame(dict(ID=D.ID, scenario=scen, released_label=y, record_status=status, observable_class=ocls))
L.to_csv(os.path.join(out, "RECORD_supported_labels.csv"), index=False)
print(L.groupby(["scenario", "record_status"]).size().to_string())
supported = (y == 1) & np.isin(status, ["not_contradicted", "loss_trace"])
rows = []
for seed in range(NS):
    sp = grouped_split(D, seed); tr, va, te = sp == "train", sp == "val", sp == "test"
    X = matrix(D, "S1_full", tr)
    mdl = XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=-1, verbosity=0).fit(X[tr], y[tr])
    sv, st = mdl.predict_proba(X[va])[:, 1], mdl.predict_proba(X[te])[:, 1]
    pred = st >= thr_f1(y[va], sv); t_status = status[te]; t_y = y[te]
    r = dict(seed=seed, recall_released=pred[t_y == 1].mean(), recall_record_supported=pred[supported[te]].mean(),
             n_record_supported=int(supported[te].sum()), fpr=pred[t_y == 0].mean())
    for st_ in ["contradicted", "loss_trace", "no_loss_trace", "unresolved", "not_contradicted"]:
        mk = (t_status == st_) & (t_y == 1); r[f"n_{st_}"] = int(mk.sum()); r[f"recall_{st_}"] = pred[mk].mean() if mk.any() else np.nan
    rows.append(r)
E = pd.DataFrame(rows); E.to_csv(os.path.join(out, "RECORD_layer_eval.csv"), index=False)
S = E.drop(columns="seed").agg(["mean", "min", "max"]).T; S.to_csv(os.path.join(out, "RECORD_layer_summary.csv"))
print(S.round(4).to_string())
