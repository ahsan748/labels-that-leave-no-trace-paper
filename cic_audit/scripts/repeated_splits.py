"""Repeated fingerprint-disjoint, scenario-stratified splits (protocol.json).

Data D_all / D_corr  x  Task A_full / B_L3  x  feature sets S1-S5  x  RF / XGB / LR  x  seeds 0-9.
Thresholds chosen on validation only (valF1, fpr1). Test bootstrap (200) for 95% intervals.
Also: operating envelope (recall at target FPR) for S1, val-locked and test-diagnostic.

Usage: python -u repeated_splits.py --features ... --manifest ... --out out [--seeds 10]
"""
import argparse, os, sys, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import load, rule_flag, matrix, grouped_split, thr_f1, thr_fpr, FEATURE_SETS, SIGNAL_FREE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

TARGET_FPR = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]


def mk(name, seed):
    if name == "RF": return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    if name == "XGB": return XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=-1, verbosity=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))


def prf(y, pred):
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    p = tp / (tp + fp) if tp + fp else 1.0; r = tp / (tp + fn) if tp + fn else np.nan
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f, fp / (fp + tn) if fp + tn else np.nan


def boot(y, pred, B, rng):
    n = len(y); idx = rng.randint(0, n, size=(B, n)); yy = y[idx]; pp = pred[idx]
    tp = (pp & (yy == 1)).sum(1); fp = (pp & (yy == 0)).sum(1); fn = (~pp & (yy == 1)).sum(1); tn = (~pp & (yy == 0)).sum(1)
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0); r = tp / np.maximum(tp + fn, 1)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0); fpr = fp / np.maximum(fp + tn, 1)
    return p, r, f, fpr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="out"); ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--B", type=int, default=200)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    D = load(a.features, a.manifest); rule = rule_flag(D)
    raw, scen_rows, env_rows, boots = [], [], [], {}
    for seed in range(a.seeds):
        split = grouped_split(D, seed)
        rng = np.random.RandomState(1000 + seed)
        for dname in ["D_all", "D_corr"]:
            dmask = np.ones(len(D), bool) if dname == "D_all" else ~D.scenario_id.isin(SIGNAL_FREE).to_numpy()
            for task in ["A_full", "B_L3"]:
                tmask = dmask & (~rule if task == "B_L3" else True)
                d = D[tmask].reset_index(drop=True); sp = split[tmask]; y = d.label.to_numpy().astype(int)
                tr, va, te = sp == "train", sp == "val", sp == "test"; scen = d.scenario_id.to_numpy()
                for fs in FEATURE_SETS:
                    X = matrix(d, fs, tr)
                    for mn in ["RF", "XGB", "LR"]:
                        m = mk(mn, seed).fit(X[tr], y[tr])
                        sv, st = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
                        yt = y[te]
                        auc = roc_auc_score(yt, st); ap_ = average_precision_score(yt, st)
                        for tname, thr in [("valF1", thr_f1(y[va], sv)), ("fpr1", thr_fpr(sv[y[va] == 0]))]:
                            pred = st >= thr; p, r, f, fpr = prf(yt, pred)
                            raw.append(dict(seed=seed, data=dname, task=task, fs=fs, model=mn, threshold=tname, precision=p, recall=r,
                                            f1=f, fpr=fpr, roc_auc=auc, pr_auc=ap_, n_test=len(yt), n_test_anom=int(yt.sum())))
                            bp, br, bf, bfp = boot(yt, pred, a.B, rng)
                            k = (dname, task, fs, mn, tname)
                            boots.setdefault(k, []).append(np.c_[bp, br, bf, bfp])
                            if tname == "valF1":
                                for s in sorted(set(scen[te][yt == 1])):
                                    mk_ = scen[te] == s
                                    scen_rows.append(dict(seed=seed, data=dname, task=task, fs=fs, model=mn, scenario=s, n=int(mk_.sum()), recall=pred[mk_].mean()))
                        if fs == "S1_full" and dname == "D_all":
                            sn_val = np.sort(sv[y[va] == 0]); sn_te = np.sort(st[yt == 0])[::-1]
                            for tf in TARGET_FPR:
                                thr_v = np.nextafter(sn_val.max(), np.inf) if tf == 0 else thr_fpr(sv[y[va] == 0], tf)
                                pv = st >= thr_v
                                k_ = int(np.floor(tf * len(sn_te)))
                                thr_o = np.nextafter(sn_te[0], np.inf) if k_ == 0 else sn_te[k_ - 1]
                                po = st >= thr_o
                                env_rows.append(dict(seed=seed, task=task, model=mn, target_fpr=tf,
                                                     locked_recall=pv[yt == 1].mean(), locked_fpr=pv[yt == 0].mean(),
                                                     diag_recall=po[yt == 1].mean(), diag_fpr=po[yt == 0].mean()))
                            if seed == 0:
                                fpr_c, tpr_c, _ = roc_curve(yt, st)
                                keep = np.unique(np.r_[0, np.searchsorted(fpr_c, np.linspace(0, 1, 400)).clip(0, len(fpr_c) - 1), len(fpr_c) - 1])
                                pd.DataFrame({"fpr": fpr_c[keep], "tpr": tpr_c[keep]}).to_csv(os.path.join(a.out, f"RS_roc_seed0_{task}_{mn}.csv"), index=False)
                print(f"[{time.time()-t0:6.0f}s] seed {seed} {dname} {task} done", flush=True)
    R = pd.DataFrame(raw); R.to_csv(os.path.join(a.out, "RS_raw.csv"), index=False)
    pd.DataFrame(scen_rows).to_csv(os.path.join(a.out, "RS_scenario_raw.csv"), index=False)
    pd.DataFrame(env_rows).to_csv(os.path.join(a.out, "RS_envelope_raw.csv"), index=False)
    ci = []
    for k, arrs in boots.items():
        A = np.vstack(arrs)
        row = dict(zip(["data", "task", "fs", "model", "threshold"], k))
        for j, nm in enumerate(["precision", "recall", "f1", "fpr"]):
            row[f"{nm}_lo"], row[f"{nm}_hi"] = np.nanpercentile(A[:, j], [2.5, 97.5])
        ci.append(row)
    C = pd.DataFrame(ci)
    S = R.groupby(["data", "task", "fs", "model", "threshold"])[["precision", "recall", "f1", "fpr", "roc_auc", "pr_auc"]].agg(["mean", "std"])
    S.columns = [f"{x}_{y}" for x, y in S.columns]
    S = S.reset_index().merge(C, on=["data", "task", "fs", "model", "threshold"])
    S.round(4).to_csv(os.path.join(a.out, "RS_summary.csv"), index=False)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
