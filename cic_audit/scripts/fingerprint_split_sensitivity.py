"""Does the choice of fingerprint rounding change the splits' composition, ceiling or recall?
Usage: python fingerprint_split_sensitivity.py CIC_FEATURES CIC_MANIFEST OUT_DIR [--seeds 10]
For decimals 2, 3 (paper) and 4 (identical grouping to 6 and 9 decimals, i.e. exact values), rebuilds the ten
fingerprint-disjoint splits and reports per split: test anomalies, estimated ceiling, and XGBoost recall / false-alarm
rate (Task A, D_all, S1, valF1), with the same model and threshold code as repeated_splits.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import load, matrix, grouped_split, thr_f1, SIGNAL_FREE
from xgboost import XGBClassifier
f, m, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
NS = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 10
D = load(f, m); y = D.label.to_numpy().astype(int); scen = D.scenario_id.to_numpy()
rows = []
for dec in [2, 3, 4]:
    for seed in range(NS):
        sp = grouped_split(D, seed, decimals=dec); tr, va, te = sp == "train", sp == "val", sp == "test"
        X = matrix(D, "S1_full", tr)
        mdl = XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=-1, verbosity=0).fit(X[tr], y[tr])
        sv, st = mdl.predict_proba(X[va])[:, 1], mdl.predict_proba(X[te])[:, 1]
        pred = st >= thr_f1(y[va], sv); yt = y[te]
        n_anom = int(yt.sum()); n_low = int(np.isin(scen[te][yt == 1], list(SIGNAL_FREE)).sum())
        rows.append(dict(decimals=dec, seed=seed, test_anomalies=n_anom, low_observability_in_test=n_low,
                         ceiling=(n_anom - n_low) / n_anom, xgb_recall=pred[yt == 1].mean(), xgb_fpr=pred[yt == 0].mean()))
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "AUDIT_fingerprint_split_sensitivity.csv"), index=False)
S = R.groupby("decimals").agg(test_anom_min=("test_anomalies", "min"), test_anom_max=("test_anomalies", "max"), ceil_min=("ceiling", "min"),
                              ceil_max=("ceiling", "max"), recall_min=("xgb_recall", "min"), recall_max=("xgb_recall", "max"),
                              recall_mean=("xgb_recall", "mean"), gap_max=("xgb_recall", lambda s: np.nan))
S["max_abs_gap_pts"] = (100 * (R.xgb_recall - R.ceiling)).abs().groupby(R.decimals).max()
S = S.drop(columns="gap_max"); S.to_csv(os.path.join(out, "AUDIT_fingerprint_split_sensitivity_summary.csv"))
print((S * [1, 1, 100, 100, 100, 100, 100, 1]).round(2).to_string())
