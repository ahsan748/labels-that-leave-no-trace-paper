"""Per-scenario test recall across the ten fingerprint-disjoint splits.
Usage: python per_scenario_recall.py RESULTS_DIR   -> TABLE_per_scenario_recall.csv
Task A, D_all, S1, valF1 (the RS_scenario_raw.csv rows). Recall per split = mean of RF, XGBoost and LR."""
import os, sys
import pandas as pd
R = sys.argv[1]; r = pd.read_csv(os.path.join(R, "RS_scenario_raw.csv"))
r = r[(r.data == "D_all") & (r.task == "A_full") & (r.fs == "S1_full")]
per = r.groupby(["scenario", "seed"]).agg(n=("n", "first"), recall=("recall", "mean")).reset_index()
T = per.groupby("scenario").agg(test_sessions_min=("n", "min"), test_sessions_max=("n", "max"), test_sessions_total=("n", "sum"),
                                recall_mean=("recall", "mean"), recall_min=("recall", "min"), recall_max=("recall", "max")).reset_index()
xg = r[r.model == "XGB"].groupby("scenario").recall.agg(["min", "max"]).rename(columns={"min": "xgb_min", "max": "xgb_max"}).reset_index()
T = T.merge(xg, on="scenario").sort_values("recall_mean")
T.to_csv(os.path.join(R, "TABLE_per_scenario_recall.csv"), index=False); print(T.round(4).to_string(index=False))
