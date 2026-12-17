"""Identifiability audit: can each anomaly scenario be told apart from the normal traffic it most resembles?

For every anomaly scenario:
  exact / round-3 duplicate overlap with normal rows; look-alike normal scenario (nearest neighbour);
  classifier two-sample tests (RF, logistic regression, kNN; 5-fold x 3 repeats) vs the look-alike
  and vs all normals; permutation p-value (RF, 100 permutations) where AUC < 0.95; max KS; identical constants.
Usage: python ident_audit.py --features ... --manifest ... --out out
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import load, FEATURE_SETS, fingerprint
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, StratifiedKFold
warnings.filterwarnings("ignore")


def c2st(X, y, model, seed=0):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    s = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return s.mean(), s.std()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="out"); ap.add_argument("--perms", type=int, default=100)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = load(a.features, a.manifest); feats = FEATURE_SETS["S1_full"]
    X = d[feats].fillna(-1).to_numpy(); y = d.label.to_numpy(); scen = d.scenario_id.to_numpy()
    key_exact = pd.util.hash_pandas_object(d[feats].fillna(-999), index=False).to_numpy()
    key_r3 = fingerprint(d, 3)
    norm = y == 0
    sc = StandardScaler().fit(X[norm]); nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(X[norm]))
    rows = []
    for s in sorted(set(scen[y == 1])):
        am = scen == s
        twin_idx = nn.kneighbors(sc.transform(X[am]))[1].ravel()
        vc = pd.Series(scen[norm][twin_idx]).value_counts(); twin = vc.index[0]
        tm = scen == twin
        Xp = np.r_[X[am], X[tm]]; yp = np.r_[np.ones(am.sum()), np.zeros(tm.sum())]
        rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1, class_weight="balanced")
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        kn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
        rf_m, rf_s = c2st(Xp, yp, rf); lr_m, lr_s = c2st(Xp, yp, lr); kn_m, kn_s = c2st(Xp, yp, kn)
        # vs all normals (RF only)
        sub = np.random.RandomState(1).choice(np.where(norm)[0], 7000, replace=False)
        Xa = np.r_[X[am], X[sub]]; ya = np.r_[np.ones(am.sum()), np.zeros(len(sub))]
        all_m = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1, class_weight="balanced"), Xa, ya,
                                cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
        # permutation test where the pair looks hard to separate
        p_perm = np.nan
        if max(rf_m, lr_m, kn_m) < 0.95:
            rng = np.random.RandomState(0); cv = StratifiedKFold(5, shuffle=True, random_state=0)
            obs = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1, class_weight="balanced"), Xp, yp, cv=cv, scoring="roc_auc").mean()
            null = [cross_val_score(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1, class_weight="balanced"), Xp, rng.permutation(yp), cv=cv, scoring="roc_auc").mean() for _ in range(a.perms)]
            p_perm = (1 + np.sum(np.array(null) >= obs)) / (1 + a.perms)
        ks = max(ks_2samp(d.loc[am, c].fillna(-1), d.loc[tm, c].fillna(-1)).statistic for c in feats)
        const_eq = sum(1 for c in feats if d.loc[am, c].nunique(dropna=False) == 1 and d.loc[tm, c].nunique(dropna=False) == 1
                       and d.loc[am, c].fillna(-1).iloc[0] == d.loc[tm, c].fillna(-1).iloc[0])
        nk = set(key_exact[norm]); nk3 = set(key_r3[norm])
        rows.append(dict(scenario=s, n=int(am.sum()), unique_vectors=len(set(key_exact[am])),
                         exact_normal_twin_rows=int(np.isin(key_exact[am], list(nk)).sum()),
                         round3_normal_twin_rows=int(np.isin(key_r3[am], list(nk3)).sum()),
                         lookalike=twin, nearest_share=round(vc.iloc[0] / am.sum(), 3),
                         auc_rf=round(rf_m, 3), auc_rf_sd=round(rf_s, 3), auc_lr=round(lr_m, 3), auc_knn=round(kn_m, 3),
                         auc_rf_vs_all_normals=round(all_m, 3), perm_p_rf=p_perm, max_ks=round(ks, 3), identical_constant_features=const_eq))
        print(rows[-1], flush=True)
    T = pd.DataFrame(rows).sort_values("auc_rf"); T.to_csv(os.path.join(a.out, "IA_table.csv"), index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
