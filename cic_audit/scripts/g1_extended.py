"""G1 extended: all ten legitimate scenarios held out, per model, both thresholds, plus a
threshold-free score: ROC-AUC of held-out legitimate sessions against the test split's legitimate sessions
(0.5 = the held-out family looks like seen normal traffic; 1.0 = every held-out session scores above every seen one).
Also repeats the random forest with five model seeds per split to measure model-seed (not only split-seed) variance.
Same splits, features (S1), models and thresholds as generalisation_v2.py. Exploratory.
Usage: python g1_extended.py FEATURES_CSV MANIFEST_CSV OUT_DIR [--rf-seeds 5]"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, matrix, grouped_split, thr_f1, thr_fpr, SIGNAL_FREE
from generalisation_v2 import mk
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

feat, man, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
nrf = int(sys.argv[sys.argv.index("--rf-seeds") + 1]) if "--rf-seeds" in sys.argv else 5
D = load(feat, man); rows = []
for seed in range(3):
    split_all = grouped_split(D, seed)
    for dname in ["D_all", "D_corr"]:
        keep = np.ones(len(D), bool) if dname == "D_all" else ~D.scenario_id.isin(SIGNAL_FREE).to_numpy()
        d = D[keep].reset_index(drop=True); split = split_all[keep]; y = d.label.to_numpy().astype(int)
        for fam in sorted(d.scenario_id[y == 0].unique()):
            held = (d.scenario_id == fam).to_numpy()
            tr = (split == "train") & ~held; va = (split == "val") & ~held; te = (split == "test") & ~held
            X = matrix(d, "S1_full", tr)
            for mn, mseed in [("RF", seed), ("XGB", seed), ("LR", seed)] + [("RF_ms", 1000 * (seed + 1) + k) for k in range(nrf)]:
                m = mk("RF" if mn == "RF_ms" else mn, mseed).fit(X[tr], y[tr])
                sv = m.predict_proba(X[va])[:, 1]; sh = m.predict_proba(X[held])[:, 1]; st = m.predict_proba(X[te])[:, 1]
                stn = st[y[te] == 0]
                auc = roc_auc_score(np.r_[np.zeros(len(stn)), np.ones(len(sh))], np.r_[stn, sh])
                for tn, thr in [("valF1", thr_f1(y[va], sv)), ("fpr1", thr_fpr(sv[y[va] == 0]))]:
                    rows.append(dict(seed=seed, model_seed=mseed, data=dname, family=fam, model=mn, threshold=tn,
                                     held_rate=float((sh >= thr).mean()), test_norm_fpr=float((stn >= thr).mean()), auc_held_vs_seen=auc))
        print(f"seed {seed} done", flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "G1_extended_raw.csv"), index=False)
S = R.groupby(["data", "family", "model", "threshold"]).agg(held_rate=("held_rate", "mean"), held_sd=("held_rate", "std"),
                                                           auc=("auc_held_vs_seen", "mean"), test_fpr=("test_norm_fpr", "mean")).reset_index()
S.to_csv(os.path.join(out, "G1_extended_summary.csv"), index=False)
pd.set_option("display.width", 250)
print((S[S.threshold == "valF1"].pivot_table(index="family", columns=["data", "model"], values=["held_rate", "auc"]) * 100).round(1).to_string())
