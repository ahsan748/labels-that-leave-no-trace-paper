"""Generalisation tests under the frozen protocol (fingerprint-disjoint splits, seeds 0-2).

G1 leave-one-NORMAL-SCENARIO-out (10; the families Alsubhi 2026 holds out), D_all vs D_corr:
   false alarms on the unseen legitimate scenario.  Tests whether the ~100% false alarms for
   ML-KEM-768/RSA and ML-KEM-768/ML-DSA-65 are caused by the signal-free look-alike anomalies.
G2 leave-one-KEM-family / certificate-family-out (D_corr): false alarms on the unseen family.
G3 leave-one-ATTACK-scenario-out (D_corr): recall on the unseen attack type.
Feature sets S1-S4; models RF, XGB, LR; thresholds valF1 and fpr1 (validation only).
Pooled counts over seeds -> Wilson 95% interval.
"""
import argparse, os, sys, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import load, matrix, grouped_split, thr_f1, thr_fpr, SIGNAL_FREE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
SETS = ["S1_full", "S2_rule_free", "S3_traffic_behaviour", "S4_timing_entropy"]


def mk(name, seed):
    if name == "RF": return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    if name == "XGB": return XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=-1, verbosity=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def run_holdout(d, split, held, seeds_tag, fs, mn, seed, kind):
    """held: boolean mask of rows removed from train/val. Returns dict of counts for both thresholds."""
    y = d.label.to_numpy().astype(int)
    tr = (split == "train") & ~held; va = (split == "val") & ~held; te = (split == "test") & ~held
    X = matrix(d, fs, tr)
    m = mk(mn, seed).fit(X[tr], y[tr])
    sv = m.predict_proba(X[va])[:, 1]; sh = m.predict_proba(X[held])[:, 1]
    st = m.predict_proba(X[te])[:, 1]; yt = y[te]
    out = {}
    for tname, thr in [("valF1", thr_f1(y[va], sv)), ("fpr1", thr_fpr(sv[y[va] == 0]))]:
        out[tname] = dict(held_flagged=int((sh >= thr).sum()), held_n=int(held.sum()),
                          test_norm_flagged=int((st[yt == 0] >= thr).sum()), test_norm_n=int((yt == 0).sum()),
                          test_anom_caught=int((st[yt == 1] >= thr).sum()), test_anom_n=int((yt == 1).sum()))
    if kind == "attack":
        s_tn = st[yt == 0]
        out["auc"] = roc_auc_score(np.r_[np.zeros(len(s_tn)), np.ones(len(sh))], np.r_[s_tn, sh])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="out"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--sets", default=",".join(SETS)); ap.add_argument("--tag", default="")
    a = ap.parse_args(); t0 = time.time(); sets = a.sets.split(",")
    D = load(a.features, a.manifest); rows = []
    for seed in range(a.seeds):
        split_all = grouped_split(D, seed)
        for dname in ["D_all", "D_corr"]:
            keep = np.ones(len(D), bool) if dname == "D_all" else ~D.scenario_id.isin(SIGNAL_FREE).to_numpy()
            d = D[keep].reset_index(drop=True); split = split_all[keep]; y = d.label.to_numpy()
            exps = [("G1_normal_scenario", s, (d.scenario_id == s).to_numpy()) for s in sorted(d.scenario_id[y == 0].unique())]
            if dname == "D_corr":
                exps += [("G2_kem", k, ((d.kem == k) & (y == 0)).to_numpy()) for k in ["x25519", "mlkem768", "mlkem1024"]]
                exps += [("G2_cert", c, ((d.cert == c) & (y == 0)).to_numpy()) for c in ["rsa", "rsa3072", "ecdsa_p256", "ecdsa_p384", "mldsa65", "mldsa87"]]
                exps += [("G3_attack", s, (d.scenario_id == s).to_numpy()) for s in sorted(d.scenario_id[y == 1].unique())]
            for exp, grp, held in exps:
                kind = "attack" if exp == "G3_attack" else "normal"
                for fs in sets:
                    for mn in ["RF", "XGB", "LR"]:
                        o = run_holdout(d, split, held, None, fs, mn, seed, kind)
                        for tname in ["valF1", "fpr1"]:
                            rows.append(dict(seed=seed, data=dname, exp=exp, group=grp, fs=fs, model=mn, threshold=tname,
                                             auc=o.get("auc", np.nan), **o[tname]))
            print(f"[{time.time()-t0:6.0f}s] seed {seed} {dname} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, f"GV{a.tag}_raw.csv"), index=False)
    agg = R.groupby(["data", "exp", "group", "fs", "model", "threshold"]).agg(
        held_flagged=("held_flagged", "sum"), held_n=("held_n", "sum"), auc=("auc", "mean"),
        test_norm_flagged=("test_norm_flagged", "sum"), test_norm_n=("test_norm_n", "sum"),
        test_anom_caught=("test_anom_caught", "sum"), test_anom_n=("test_anom_n", "sum")).reset_index()
    agg["held_rate"] = agg.held_flagged / agg.held_n
    ci = agg.apply(lambda r: wilson(r.held_flagged, r.held_n), axis=1)
    agg["held_lo"] = [c[0] for c in ci]; agg["held_hi"] = [c[1] for c in ci]
    agg["test_fpr"] = agg.test_norm_flagged / agg.test_norm_n; agg["test_recall"] = agg.test_anom_caught / agg.test_anom_n
    agg.round(4).to_csv(os.path.join(a.out, f"GV{a.tag}_summary.csv"), index=False)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
