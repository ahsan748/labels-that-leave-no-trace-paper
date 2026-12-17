"""Confirmatory analysis of the testbed (protocol tb_protocol.json, SHA-256 in tb_protocol.sha256).
Usage: python3 -u tb_analysis.py RUN_DIR OUT_DIR [--seeds 10] [--only H1,H2,...]
"""
import argparse, json, os, sys, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from tb_protocol import FEATURE_SETS
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
SETS = list(FEATURE_SETS)
KEMS = ["x25519", "mlkem768", "mlkem1024", "x25519mlkem768"]


def mk(name, seed):
    if name == "RF": return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    if name == "XGB": return XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=-1, verbosity=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))


def X_of(d, fs, train_mask):
    X = d[FEATURE_SETS[fs]].astype(float)
    return X.fillna(X[train_mask].median()).fillna(0).to_numpy()


def thr_f1(y, s):
    p, r, t = precision_recall_curve(y, s); f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[int(np.nanargmax(f[:-1]))])


def thr_fpr(sn, fpr=0.01):
    q = np.quantile(sn, 1 - fpr)
    return float(np.nextafter(q, np.inf)) if np.mean(sn >= q) > fpr else float(q)


def c2st(X, y, seed=0):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed); out = {}
    for nm, m in [("RF", RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1, class_weight="balanced")),
                  ("LR", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))),
                  ("kNN", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)))]:
        out[nm] = cross_val_score(m, X, y, cv=cv, scoring="roc_auc").mean()
    return out


def twin_mask(d, s, kem, sub=None):
    n = (d.label == 0) & (d.kem == kem)
    if s == "hybrid_pki": return n & d.cert.isin(["rsa", "mldsa65"])
    if s == "downgrade_hrr": return (d.label == 0) & (d.kem == "x25519") & (d.cert == "rsa")
    if s == "kem_mismatch": return (d.label == 0) & (d.kem == "mlkem1024") & (d.cert == "rsa")
    certs = set(d[(d.scenario == s) & (d.kem == kem)].cert)
    return n & d.cert.isin(certs)


def H1_H2(d, out):
    rows = []
    for s in ["hybrid_pki", "high_loss", "high_latency", "high_jitter", "data_exfil", "downgrade_hrr", "kem_mismatch"]:
        kems = sorted(d[d.scenario == s].kem.unique())
        variants = [("all", None)] + ([("realised_loss", True), ("no_realised_loss", False)] if s == "high_loss" else [])
        for var, realised in variants:
            for kem in kems + ["pooled"]:
                ks = kems if kem == "pooled" else [kem]
                am = (d.scenario == s) & d.kem.isin(ks)
                if realised is not None: am &= (d.retrans > 0) == realised
                tm = np.zeros(len(d), bool)
                for k in ks: tm |= twin_mask(d, s, k)
                if am.sum() < 10: continue
                sub = d[am | tm]; y = am[am | tm].astype(int).to_numpy()
                for fs in SETS:
                    X = X_of(sub, fs, np.ones(len(sub), bool))
                    r = c2st(X, y); rows.append(dict(scenario=s, variant=var, kem=kem, fs=fs, n_attack=int(am.sum()), n_twin=int(tm.sum()),
                                                     auc_rf=r["RF"], auc_lr=r["LR"], auc_knn=r["kNN"]))
        print(f"  C2ST {s} done", flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{out}/TB_H1H2_c2st_unrounded.csv", index=False)  # full precision
    T = T.round(3); T.to_csv(f"{out}/TB_H1H2_c2st.csv", index=False); return T


def H4(d, out):
    known = {29, 513, 514}
    n = d[d.label == 0].copy(); n["cic_rule_flag"] = ~n.ch_group.isin(known)
    T = n.groupby("kem").cic_rule_flag.agg(["mean", "size"]).reset_index(); T.to_csv(f"{out}/TB_H4_cic_rule.csv", index=False); return T


def strat_split(d, seed):
    rng = np.random.RandomState(seed); sp = np.empty(len(d), object)
    for _, idx in d.groupby(["scenario", "kem"]).indices.items():
        idx = rng.permutation(idx); n = len(idx); a, b = int(round(.6 * n)), int(round(.8 * n))
        sp[idx[:a]] = "train"; sp[idx[a:b]] = "val"; sp[idx[b:]] = "test"
    return sp


def H5(d, out, seeds):
    raw, scen, B = [], [], 200
    y = d.label.to_numpy().astype(int)
    for seed in range(seeds):
        sp = strat_split(d, seed); tr, va, te = sp == "train", sp == "val", sp == "test"; rng = np.random.RandomState(100 + seed)
        for fs in SETS:
            X = X_of(d, fs, tr)
            for mn in ["RF", "XGB", "LR"]:
                m = mk(mn, seed).fit(X[tr], y[tr]); sv = m.predict_proba(X[va])[:, 1]; st = m.predict_proba(X[te])[:, 1]; yt = y[te]
                for tn, thr in [("valF1", thr_f1(y[va], sv)), ("fpr1", thr_fpr(sv[y[va] == 0]))]:
                    p = st >= thr; tp = (p & (yt == 1)).sum(); fp = (p & (yt == 0)).sum()
                    prec = tp / max(tp + fp, 1); rec = tp / (yt == 1).sum(); f1 = 2 * prec * rec / max(prec + rec, 1e-12)
                    idx = rng.randint(0, len(yt), (B, len(yt))); bp, by = p[idx], yt[idx]
                    brec = (bp & (by == 1)).sum(1) / np.maximum((by == 1).sum(1), 1); bfpr = (bp & (by == 0)).sum(1) / np.maximum((by == 0).sum(1), 1)
                    raw.append(dict(seed=seed, fs=fs, model=mn, threshold=tn, precision=prec, recall=rec, f1=f1, fpr=fp / (yt == 0).sum(),
                                    roc_auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st),
                                    rec_b=list(np.round(brec, 4)), fpr_b=list(np.round(bfpr, 4))))
                    sc = d.scenario.to_numpy()[te]
                    for s in sorted(set(sc[yt == 1])):
                        k = sc == s; scen.append(dict(seed=seed, fs=fs, model=mn, threshold=tn, scenario=s, recall=p[k].mean()))
        print(f"  H5 seed {seed} done", flush=True)
    R = pd.DataFrame(raw)
    S = R.groupby(["fs", "model", "threshold"]).agg(**{f"{c}_{a}": (c, a) for c in ["precision", "recall", "f1", "fpr", "roc_auc", "pr_auc"] for a in ["mean", "std"]})
    ci = R.groupby(["fs", "model", "threshold"]).apply(lambda g: pd.Series(dict(
        recall_lo=np.percentile(np.concatenate(g.rec_b.tolist()), 2.5), recall_hi=np.percentile(np.concatenate(g.rec_b.tolist()), 97.5),
        fpr_lo=np.percentile(np.concatenate(g.fpr_b.tolist()), 2.5), fpr_hi=np.percentile(np.concatenate(g.fpr_b.tolist()), 97.5))))
    S = S.join(ci).reset_index(); S.to_csv(f"{out}/TB_H5_summary_unrounded.csv", index=False)  # full precision, used by prevalence.py
    S = S.round(4); S.to_csv(f"{out}/TB_H5_summary.csv", index=False)
    pd.DataFrame(scen).groupby(["fs", "model", "threshold", "scenario"]).recall.agg(["mean", "std"]).round(4).reset_index().to_csv(f"{out}/TB_H5_scenario.csv", index=False)
    return S


def holdouts(d, out, seeds):
    """H3 leave-one-legitimate-KEM-out (false alarms on held normals) + leave-one-attack-out recall."""
    rows = []; y = d.label.to_numpy().astype(int)
    exps = [("H3_kem_out", k, ((d.kem == k) & (d.label == 0)).to_numpy()) for k in KEMS]
    exps += [("H5_attack_out", s, (d.scenario == s).to_numpy()) for s in sorted(d[d.label == 1].scenario.unique())]
    for seed in range(seeds):
        sp = strat_split(d, seed)
        for exp, grp, held in exps:
            tr = (sp == "train") & ~held; va = (sp == "val") & ~held; te = (sp == "test") & ~held
            for fs in SETS:
                X = X_of(d, fs, tr)
                for mn in ["RF", "XGB", "LR"]:
                    m = mk(mn, seed).fit(X[tr], y[tr]); sv = m.predict_proba(X[va])[:, 1]; sh = m.predict_proba(X[held])[:, 1]
                    st = m.predict_proba(X[te])[:, 1]; yt = y[te]
                    for tn, thr in [("valF1", thr_f1(y[va], sv)), ("fpr1", thr_fpr(sv[y[va] == 0]))]:
                        rows.append(dict(seed=seed, exp=exp, group=grp, fs=fs, model=mn, threshold=tn, held_flag_rate=float((sh >= thr).mean()),
                                         test_fpr=float((st[yt == 0] >= thr).mean()), test_recall=float((st[yt == 1] >= thr).mean())))
        print(f"  holdouts seed {seed} done", flush=True)
    R = pd.DataFrame(rows)
    S = R.groupby(["exp", "group", "fs", "model", "threshold"])[["held_flag_rate", "test_fpr", "test_recall"]].agg(["mean", "std"])
    S.columns = [f"{a}_{b}" for a, b in S.columns]; S = S.reset_index().round(4); S.to_csv(f"{out}/TB_holdouts.csv", index=False); return S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--only", default="H1,H4,H5,HO"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    d = pd.read_csv(f"{a.run}/features.csv").reset_index(drop=True); only = a.only.split(",")
    print("rows", len(d), "attacks", int(d.label.sum()), flush=True)
    if "H4" in only: print(H4(d, a.out).to_string())
    if "H1" in only: H1_H2(d, a.out)
    if "H5" in only: H5(d, a.out, a.seeds)
    if "HO" in only: holdouts(d, a.out, a.seeds)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
