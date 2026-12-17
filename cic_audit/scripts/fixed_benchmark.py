"""
CIC-PQC_OAV v1 -- "fixed benchmark" experiments.

Data variants
  original   : all 21 scenarios
  corrected  : the two signal-free anomaly scenarios removed
               (anomaly_hybrid_pki, net_high_loss_pqc)
Feature variants
  all        : the 32 released features
  no_kem     : drops features that only encode the KEM family
               (e1_alg_suite_{mlkem768,mlkem1024,x25519}, e2_client_size, e2_client_record_len);
               keeps the Unknown/nan alg-suite flags, which are rule-violation signals
  behaviour  : no_kem minus per-scenario size fingerprints (e2c_total_bytes, e2_server_record_len)
Thresholds
  valF1      : maximise F1 on the validation split (standard practice)
  fpr1       : 99th percentile of validation NORMAL scores (needs no anomalies; open-set friendly)
Experiments (5 seeds)
  E1 predefined split          -> precision / recall / F1 / PR-AUC, recall per scenario
  E2 unseen normal family      -> false alarms on a KEM or certificate family left out of training
  E3 unseen anomaly scenario   -> recall on an attack type left out of training (corrected data)

Usage: python -u fixed_benchmark.py --features ... --manifest ... --out out_fixed
"""
import argparse, os, time, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, precision_recall_curve)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
warnings.filterwarnings("ignore")

SEEDS = [0, 1, 2, 3, 4]
SIGNAL_FREE = ["anomaly_hybrid_pki", "net_high_loss_pqc"]
KEM_ONLY = ["e1_alg_suite_mlkem768", "e1_alg_suite_mlkem1024", "e1_alg_suite_x25519", "e2_client_size", "e2_client_record_len"]
FINGERPRINT = ["e2c_total_bytes", "e2_server_record_len"]


def model(name, seed, trees=200):
    if name == "RF":
        return RandomForestClassifier(n_estimators=trees, random_state=seed, n_jobs=-1)
    if name == "XGB":
        return XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=-1, verbosity=0)
    if name == "LGBM":
        return LGBMClassifier(random_state=seed, verbose=-1, n_jobs=-1)
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))
    raise ValueError(name)


def thr_f1(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[int(np.nanargmax(f[:-1]))])


def thr_fpr(s_normal, fpr=0.01):
    # smallest threshold with at most `fpr` of validation normals at or above it
    q = np.quantile(s_normal, 1 - fpr)
    return float(np.nextafter(q, np.inf)) if np.mean(s_normal >= q) > fpr else float(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="out_fixed"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    seeds = SEEDS[:1] if a.quick else SEEDS

    f = pd.read_csv(a.features); m = pd.read_csv(a.manifest)
    m["ID"] = m["ID"].astype(str).str.replace(r"\.pcap$", "", regex=True)
    D = f.merge(m, on="ID", how="left", validate="one_to_one").reset_index(drop=True)
    all_feat = [c for c in f.columns if c not in ("label", "split", "taxonomy", "ID")]
    FEATS = {"all": all_feat,
             "no_kem": [c for c in all_feat if c not in KEM_ONLY],
             "behaviour": [c for c in all_feat if c not in KEM_ONLY + FINGERPRINT]}
    kem_all = np.select([D.e1_alg_suite_x25519.astype(bool), D.e1_alg_suite_mlkem768.astype(bool),
                         D.e1_alg_suite_mlkem1024.astype(bool)], ["x25519", "mlkem768", "mlkem1024"], "other")
    cert_all = D["scenario_id"].str.extract(r"^normal_[A-Za-z0-9]+_(.+)_cert$")[0].fillna("n/a").to_numpy()
    print({k: len(v) for k, v in FEATS.items()})

    E1, E1s, E2, E3 = [], [], [], []
    for dname in ["original", "corrected"]:
        keep = ~D.scenario_id.isin(SIGNAL_FREE).to_numpy() if dname == "corrected" else np.ones(len(D), bool)
        d = D[keep].reset_index(drop=True); kem = kem_all[keep]; cert = cert_all[keep]
        y = d.label.to_numpy().astype(int); sp = d.split.to_numpy(); scen = d.scenario_id.to_numpy()
        tr, va, te = sp == "train", sp == "val", sp == "test"; normal = y == 0
        anom_scen = sorted(set(scen[y == 1]))
        for fname, feats in FEATS.items():
            X = d[feats].astype(float).fillna(-1).to_numpy()
            # ---------------- E1: predefined split
            for seed in seeds:
                for mn in ["RF", "XGB", "LGBM", "LR"]:
                    mdl = model(mn, seed).fit(X[tr], y[tr])
                    s_va, s_te = mdl.predict_proba(X[va])[:, 1], mdl.predict_proba(X[te])[:, 1]
                    for tname, thr in [("valF1", thr_f1(y[va], s_va)), ("fpr1", thr_fpr(s_va[y[va] == 0]))]:
                        pred = s_te >= thr
                        E1.append(dict(data=dname, features=fname, model=mn, seed=seed, threshold=tname,
                                       precision=100 * precision_score(y[te], pred, zero_division=0),
                                       recall=100 * recall_score(y[te], pred), f1=100 * f1_score(y[te], pred),
                                       fpr=100 * pred[y[te] == 0].mean(),
                                       roc_auc=100 * roc_auc_score(y[te], s_te), pr_auc=100 * average_precision_score(y[te], s_te)))
                        if tname == "valF1":
                            for s in anom_scen:
                                mk = scen[te] == s
                                E1s.append(dict(data=dname, features=fname, model=mn, seed=seed, scenario=s, recall=100 * pred[mk].mean()))
            print(f"[{time.time()-t0:5.0f}s] E1 {dname}/{fname} done", flush=True)

            # ---------------- E2: unseen normal family (false alarms)
            for ftype, arr, fams in [("KEM", kem, ["x25519", "mlkem768", "mlkem1024"]),
                                     ("cert", cert, ["rsa", "rsa3072", "ecdsa_p256", "ecdsa_p384", "mldsa65", "mldsa87"])]:
                for fam in fams:
                    out = normal & (arr == fam)
                    trm, vam = tr & ~out, va & ~out
                    for seed in seeds:
                        for mn in ["RF", "XGB", "LR"]:
                            mdl = model(mn, seed, trees=100).fit(X[trm], y[trm])
                            s_va = mdl.predict_proba(X[vam])[:, 1]; s_te = mdl.predict_proba(X[te])[:, 1]
                            for tname, thr in [("valF1", thr_f1(y[vam], s_va)), ("fpr1", thr_fpr(s_va[y[vam] == 0]))]:
                                pred = s_te >= thr
                                E2.append(dict(data=dname, features=fname, family_type=ftype, family=fam, model=mn, seed=seed,
                                               threshold=tname, fpr_unseen=100 * pred[out[te]].mean(),
                                               fpr_seen=100 * pred[(normal & ~out)[te]].mean(),
                                               recall=100 * pred[(y == 1)[te]].mean()))
            print(f"[{time.time()-t0:5.0f}s] E2 {dname}/{fname} done", flush=True)

            # ---------------- E3: unseen anomaly scenario (corrected data only)
            if dname != "corrected":
                continue
            for s in anom_scen:
                held = scen == s
                trm, vam = tr & ~held, va & ~held
                for seed in seeds:
                    for mn in ["RF", "XGB", "LR"]:
                        mdl = model(mn, seed, trees=100).fit(X[trm], y[trm])
                        s_va = mdl.predict_proba(X[vam])[:, 1]
                        s_h = mdl.predict_proba(X[held])[:, 1]; s_tn = mdl.predict_proba(X[te & normal])[:, 1]
                        auc = roc_auc_score(np.r_[np.zeros(len(s_tn)), np.ones(len(s_h))], np.r_[s_tn, s_h])
                        for tname, thr in [("valF1", thr_f1(y[vam], s_va)), ("fpr1", thr_fpr(s_va[y[vam] == 0]))]:
                            E3.append(dict(data=dname, features=fname, scenario=s, n=int(held.sum()), model=mn, seed=seed,
                                           threshold=tname, recall_unseen=100 * np.mean(s_h >= thr),
                                           fpr_test_normals=100 * np.mean(s_tn >= thr), auc=100 * auc))
            print(f"[{time.time()-t0:5.0f}s] E3 {dname}/{fname} done", flush=True)

    E1 = pd.DataFrame(E1); E1s = pd.DataFrame(E1s); E2 = pd.DataFrame(E2); E3 = pd.DataFrame(E3)
    E1.to_csv(os.path.join(a.out, "E1_raw.csv"), index=False); E1s.to_csv(os.path.join(a.out, "E1_scenario_raw.csv"), index=False)
    E2.to_csv(os.path.join(a.out, "E2_raw.csv"), index=False); E3.to_csv(os.path.join(a.out, "E3_raw.csv"), index=False)
    g = lambda df, keys, vals: df.groupby(keys)[vals].agg(["mean", "std"]).round(2)
    g(E1, ["data", "features", "threshold", "model"], ["precision", "recall", "f1", "fpr", "pr_auc", "roc_auc"]).to_csv(os.path.join(a.out, "E1_summary.csv"))
    E1s.groupby(["data", "features", "scenario", "model"])["recall"].mean().round(1).unstack().to_csv(os.path.join(a.out, "E1_scenario_summary.csv"))
    g(E2, ["data", "features", "threshold", "family_type", "family", "model"], ["fpr_unseen", "fpr_seen", "recall"]).to_csv(os.path.join(a.out, "E2_summary.csv"))
    g(E3, ["features", "threshold", "scenario", "model"], ["recall_unseen", "fpr_test_normals", "auc"]).to_csv(os.path.join(a.out, "E3_summary.csv"))
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
