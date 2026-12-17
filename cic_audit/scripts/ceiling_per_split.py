"""Per-split estimated zero-false-alarm ceiling vs recall.
Usage: python ceiling_per_split.py FEATURES_CSV MANIFEST_CSV RS_raw.csv OUT_DIR
Writes OUT_DIR/AUDIT_ceiling_per_split.csv (full precision) and OUT_DIR/TABLE_ceiling_ten_splits.csv (as printed)."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, grouped_split, SIGNAL_FREE

feat, man, rs, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
d = load(feat, man); R = pd.read_csv(rs); rows = []
hyb, loss = sorted(SIGNAL_FREE)  # anomaly_hybrid_pki, net_high_loss_pqc
for seed in range(10):
    te = (grouped_split(d, seed) == "test") & (d.label == 1).to_numpy(); t = d[te]; cnt = t.scenario_id.value_counts()
    c = 1 - t.scenario_id.isin(SIGNAL_FREE).sum() / len(t)
    r = R[(R.seed == seed) & (R.data == "D_all") & (R.task == "A_full") & (R.fs == "S1_full") & (R.threshold == "valF1")].set_index("model").recall
    rows.append(dict(seed=seed, test_anom=len(t), hybrid=int(cnt.get(hyb, 0)), loss=int(cnt.get(loss, 0)), ceiling=c,
                     RF=r["RF"], XGB=r["XGB"], LR=r["LR"], mean=r[["RF", "XGB", "LR"]].mean(), min_scen=int(cnt.min()), max_scen=int(cnt.max())))
A = pd.DataFrame(rows); A.to_csv(os.path.join(out, "AUDIT_ceiling_per_split.csv"), index=False)
T = pd.DataFrame({"seed": A.seed, "test_anom": A.test_anom, "hybrid": A.hybrid, "loss": A.loss,
                  "ceiling_%": (100 * A.ceiling).round(1), "mean_recall_%": (100 * A["mean"]).round(1), "XGB_%": (100 * A.XGB).round(1),
                  "gap_pts": (100 * (A["mean"] - A.ceiling)).round(2)})
T.to_csv(os.path.join(out, "TABLE_ceiling_ten_splits.csv"), index=False); print(T.to_string(index=False))
print(f"ceiling range {100*A.ceiling.min():.1f}-{100*A.ceiling.max():.1f}%; gap range {100*(A['mean']-A.ceiling).min():+.4f} to {100*(A['mean']-A.ceiling).max():+.4f} points")
