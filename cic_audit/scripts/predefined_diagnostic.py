"""Predefined-split diagnostics (Sections 5.1 and 5.3): false-alarm cost of 100% recall, and global SHAP values.
Usage: python predefined_diagnostic.py FEATURES_CSV MANIFEST_CSV OUT_DIR
Model: XGBoost (200 trees, seed 0) trained on the predefined train split, all 32 released features (missing -> -1),
as in rq3_explain.py. The 100%-recall threshold is the lowest anomaly score on the test split, so this is a diagnostic,
not a performance estimate. Writes AUDIT_predefined_full_recall.csv and D_shap_global_mean_abs.csv (needs shap)."""
import os, sys
import numpy as np, pandas as pd
from xgboost import XGBClassifier

feat_csv, man_csv, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
f = pd.read_csv(feat_csv); m = pd.read_csv(man_csv); m["ID"] = m["ID"].astype(str).str.replace(r"\.pcap$", "", regex=True)
d = f.merge(m, on="ID", how="left", validate="one_to_one")
feat = [c for c in f.columns if c not in ("label", "split", "taxonomy", "ID")]
X = d[feat].astype(float).fillna(-1).reset_index(drop=True); y = d.label.astype(int).to_numpy(); sp = d.split.to_numpy(); scen = d.scenario_id.to_numpy()
tr, te = sp == "train", sp == "test"
xgb = XGBClassifier(n_estimators=200, random_state=0, eval_metric="logloss", n_jobs=-1, verbosity=0).fit(X[tr], y[tr])
s = xgb.predict_proba(X[te])[:, 1]; yt = y[te]; st = scen[te]
thr = s[yt == 1].min(); fp = (s >= thr) & (yt == 0)
LOOK = ["normal_mlkem768_rsa_cert", "normal_mlkem768_mldsa65_cert"]  # look-alikes of hybrid_pki and high_loss
R = {"threshold": thr, "test_recall": float((s[yt == 1] >= thr).mean()), "test_fpr": float(fp.sum() / (yt == 0).sum()),
     "false_alarms": int(fp.sum()), "share_on_lookalikes": float(np.isin(st[fp], LOOK).mean())}
pd.Series(R).to_csv(os.path.join(out, "AUDIT_predefined_full_recall.csv"), header=["value"]); print(pd.Series(R).to_string())
# per-scenario test recall on the predefined split, three models at the valF1 threshold (Section 5.1)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
va = sp == "val"
def thr_f1(yv, sv):
    p, r, t = precision_recall_curve(yv, sv); f1 = 2 * p * r / (p + r + 1e-12); return float(t[int(np.nanargmax(f1[:-1]))])
models = {"XGB": xgb, "RF": RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(X[tr], y[tr]),
          "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X[tr], y[tr])}
rows = []
for n, mdl in models.items():
    thr = thr_f1(y[va], mdl.predict_proba(X[va])[:, 1]); pred = mdl.predict_proba(X[te])[:, 1] >= thr
    for sc in sorted(set(st[yt == 1])):
        k = (st == sc) & (yt == 1); rows.append(dict(model=n, scenario=sc, n=int(k.sum()), recall=float(pred[k].mean())))
    rows.append(dict(model=n, scenario="ALL", n=int((yt == 1).sum()), recall=float(pred[yt == 1].mean())))
PS = pd.DataFrame(rows); PS.to_csv(os.path.join(out, "AUDIT_predefined_per_scenario.csv"), index=False)
print(PS.pivot_table(index="scenario", columns="model", values="recall").round(4).to_string())
try:
    import shap
    SV = shap.TreeExplainer(xgb).shap_values(X[te])
    g = pd.DataFrame(SV, columns=feat).abs().mean().sort_values(ascending=False)
    g.to_csv(os.path.join(out, "D_shap_global_mean_abs.csv")); print(g.head(5).round(2).to_string())
except ImportError:
    print("shap not installed: SHAP values skipped")
