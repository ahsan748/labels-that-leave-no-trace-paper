"""EXPLORATORY (not in the frozen protocol; added 9 Oct after the H3 result).

H3b: leave-one-KEM-out with ALL sessions of that KEM (normal and attack) removed from train/val.
Measures false alarms on the held-out legitimate sessions and recall on the held-out attacks of that KEM.
Rationale: in the pre-specified H3 only the normals of the KEM were held out, so in training that KEM
appeared only among attacks, which builds the KEM-label confound into the test.
Usage: python3 -u tb_explore.py RUN_DIR OUT_DIR [--seeds 10]
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from tb_analysis import SETS, KEMS, mk, X_of, thr_f1, thr_fpr, strat_split
warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args(); d = pd.read_csv(f"{a.run}/features.csv").reset_index(drop=True); y = d.label.to_numpy().astype(int)
    rows = []
    for seed in range(a.seeds):
        sp = strat_split(d, seed)
        for k in KEMS:
            held = (d.kem == k).to_numpy()
            tr = (sp == "train") & ~held; va = (sp == "val") & ~held
            for fs in SETS:
                X = X_of(d, fs, tr)
                for mn in ["RF", "XGB", "LR"]:
                    m = mk(mn, seed).fit(X[tr], y[tr]); sv = m.predict_proba(X[va])[:, 1]; sh = m.predict_proba(X[held])[:, 1]; yh = y[held]
                    for tn, thr in [("valF1", thr_f1(y[va], sv)), ("fpr1", thr_fpr(sv[y[va] == 0]))]:
                        p = sh >= thr
                        rows.append(dict(seed=seed, kem=k, fs=fs, model=mn, threshold=tn, held_normal_fpr=p[yh == 0].mean(), held_attack_recall=p[yh == 1].mean()))
        print(f"  seed {seed} done", flush=True)
    R = pd.DataFrame(rows)
    S = R.groupby(["kem", "fs", "model", "threshold"])[["held_normal_fpr", "held_attack_recall"]].agg(["mean", "std"])
    S.columns = [f"{x}_{y}" for x, y in S.columns]; S.reset_index().round(4).to_csv(f"{a.out}/TBX_H3b_kem_all_out.csv", index=False)


if __name__ == "__main__":
    main()
