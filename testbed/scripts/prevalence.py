"""Precision at assumed anomaly prevalence.
Usage: python prevalence.py OUT_DIR [OUT_DIR ...]
Reads TB_H5_summary_unrounded.csv (written by tb_analysis.py) so projections use unrounded TPR/FPR;
writes OUT_DIR/TB_prevalence.csv. PPV = r*q / (r*q + f*(1-q))."""
import os, sys
import pandas as pd
Q = [0.357, 0.125, 0.05, 0.01]
for out in sys.argv[1:]:
    S = pd.read_csv(os.path.join(out, "TB_H5_summary_unrounded.csv"))
    x = S[(S.fs == "T1_full") & (S.model == "XGB") & (S.threshold == "valF1")].iloc[0]; r, f = x.recall_mean, x.fpr_mean
    T = pd.DataFrame([dict(prevalence=q, tpr=r, fpr=f, precision=r * q / (r * q + f * (1 - q))) for q in Q])
    T.to_csv(os.path.join(out, "TB_prevalence.csv"), index=False)
    print(out, f"TPR {r:.6f} FPR {f:.6f} observed precision {x.precision_mean:.4f}", {q: round(100 * p, 1) for q, p in zip(T.prevalence, T.precision)})
