"""Strengthened observability tests for the two low-observability scenarios (post hoc).

Stages (run all, or name some on the command line after OUT_DIR):
  tuned    nested-CV two-sample tests with tuned learners: HistGradientBoosting (inner 3-fold grid search over learning
           rate, leaves, minimum leaf size, L2) and kNN (k and distance tuned), outer 5-fold x 3, plain and
           fingerprint-grouped outer folds.
  perm     RF permutation tests with 1,000 permutations (the RF statistic of the original test: 100 trees, balanced,
           plain 5-fold, and fingerprint-grouped 5-fold with labels permuted across fingerprint groups; 100 trees in both); Holm correction within
           each fold scheme (family: the scenarios tested, i.e. the two with AUC < 0.95) and across all four tests.
  power    simulated power of the plain-fold RF test at the observed sample sizes: pseudo-anomalies drawn from the
           look-alike family are given (a) a concentrated signal (a fraction phi of them made fully separable through
           flow duration; population AUC 0.5 + phi/2) or (b) a diffuse signal (flow duration of all multiplied by 1 + delta);
           power = share of replicates whose CV AUC exceeds the 95th percentile of the permutation null.
  lookalike look-alike rule sensitivity: majority family among k in {1, 5, 15} nearest legitimate neighbours under Euclidean,
           Manhattan and cosine distance on S1, S3 and S4; and RF C2ST of each scenario against every legitimate family.
  tuning   minor 3: XGBoost with hyperparameters selected on each split's validation set (grid) vs defaults; per-scenario
           test recall over the ten fingerprint-disjoint splits (Task A, D_all, S1, valF1).
Usage: python c2st_strengthen.py FEATURES MANIFEST OUT_DIR [stage ...]"""
import os, sys, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, FEATURE_SETS, fingerprint, LOOKALIKE, grouped_split, thr_f1, matrix
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GridSearchCV, cross_val_score
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

F, M, OUT = sys.argv[1:4]; STAGES = sys.argv[4:] or ["tuned", "perm", "power", "lookalike", "tuning"]
os.makedirs(OUT, exist_ok=True)
d = load(F, M); S1 = FEATURE_SETS["S1_full"]; d["fp"] = fingerprint(d, 3)
NJ = int(os.environ.get("NJOBS", "2"))
log = lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def pair(a, t, cols=S1):
    sub = d[d.scenario_id.isin([a, t])].reset_index(drop=True)
    return sub[cols].fillna(-1).to_numpy(), (sub.scenario_id == a).astype(int).to_numpy(), sub


def rf(n=100): return RandomForestClassifier(n_estimators=n, random_state=0, n_jobs=NJ, class_weight="balanced")


def cv_scores(X, y, model, cv, groups=None):
    s = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        s[te] = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s)


def holm(p):
    p = pd.Series(p, dtype=float); order = p.sort_values().index; m = len(p); adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k])); adj[k] = run
    return pd.Series(adj)[p.index]


# ---------------------------------------------------------------------------------------------------------------- tuned
if "tuned" in STAGES:
    rows = []
    HGB_GRID = {"learning_rate": [0.05, 0.2], "max_leaf_nodes": [7, 31], "min_samples_leaf": [5, 40], "l2_regularization": [0.0, 1.0]}
    KNN_GRID = {"kneighborsclassifier__n_neighbors": [1, 5, 15, 45], "kneighborsclassifier__p": [1, 2]}
    for a, t in LOOKALIKE.items():
        X, y, sub = pair(a, t); g = sub.fp.to_numpy()
        for scheme in ["plain", "fingerprint"]:
            for name, est, grid in [("HGB_tuned", HistGradientBoostingClassifier(random_state=0, class_weight="balanced"), HGB_GRID),
                                    ("kNN_tuned", make_pipeline(StandardScaler(), KNeighborsClassifier()), KNN_GRID)]:
                aucs, best = [], []
                for rep in range(3):
                    outer = StratifiedKFold(5, shuffle=True, random_state=rep) if scheme == "plain" else StratifiedGroupKFold(5, shuffle=True, random_state=rep)
                    s = np.zeros(len(y))
                    for tr, te in outer.split(X, y, g if scheme == "fingerprint" else None):
                        inner = StratifiedKFold(3, shuffle=True, random_state=rep)
                        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=inner, n_jobs=NJ).fit(X[tr], y[tr])
                        s[te] = gs.predict_proba(X[te])[:, 1]; best.append(str(gs.best_params_))
                    aucs.append(roc_auc_score(y, s))
                rows.append(dict(scenario=a, lookalike=t, folds=scheme, learner=name, auc_mean=np.mean(aucs), auc_min=np.min(aucs),
                                 auc_max=np.max(aucs), most_common_params=pd.Series(best).mode().iloc[0]))
                log(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "C2ST_tuned.csv"), index=False)

# ---------------------------------------------------------------------------------------------------------------- perm
if "perm" in STAGES:
    NP = int(os.environ.get("NPERM", "1000")); rows = []
    for a, t in LOOKALIKE.items():
        X, y, sub = pair(a, t); g = sub.fp.to_numpy()
        for scheme in ["plain", "fingerprint"]:
            rng = np.random.RandomState(0)
            if scheme == "plain":
                cv = StratifiedKFold(5, shuffle=True, random_state=0)
                stat = lambda yy: cross_val_score(rf(), X, yy, cv=cv, scoring="roc_auc").mean()
                perm = lambda: rng.permutation(y)
            else:
                ug, inv = np.unique(g, return_inverse=True); gl = np.array([y[inv == k][0] for k in range(len(ug))])
                stat = lambda yy: cv_scores(X, yy, rf(), StratifiedGroupKFold(5, shuffle=True, random_state=0), g)
                perm = lambda: rng.permutation(gl)[inv]
            obs = stat(y); null = []
            nf = os.path.join(OUT, f"C2ST_null_{a}_{scheme}.npy")
            if os.path.exists(nf) and len(np.load(nf)) == NP:  # resume after an interruption
                null = list(np.load(nf)); log(a, scheme, "null loaded from", nf)
            for i in range(len(null), NP):
                null.append(stat(perm()))
                if i % 100 == 99: log(a, scheme, i + 1, "perms; obs", round(obs, 4), "null95", round(np.percentile(null, 95), 4))
            null = np.array(null)
            rows.append(dict(scenario=a, folds=scheme, obs_auc=obs, n_perm=NP, p=(1 + (null >= obs).sum()) / (1 + NP),
                             null_mean=null.mean(), null_sd=null.std(), null_95=np.percentile(null, 95), null_99=np.percentile(null, 99), null_max=null.max()))
            np.save(os.path.join(OUT, f"C2ST_null_{a}_{scheme}.npy"), null)
    P = pd.DataFrame(rows)
    P["p_holm_within_scheme"] = pd.concat([holm(x.p) for _, x in P.groupby("folds")]).sort_index()
    P["p_holm_all_four"] = holm(P.p).values
    P.to_csv(os.path.join(OUT, "C2ST_perm1000.csv"), index=False); log(P.to_string())

# ---------------------------------------------------------------------------------------------------------------- power
if "power" in STAGES:
    REPS = int(os.environ.get("POWER_REPS", "30")); rows = []
    dur = S1.index("e6b_flow_duration_ms")
    for a, t in LOOKALIKE.items():
        L = d[d.scenario_id == t][S1].fillna(-1).to_numpy(); n_a = int((d.scenario_id == a).sum())
        null_file = os.path.join(OUT, f"C2ST_null_{a}_plain.npy")
        crit = np.percentile(np.load(null_file), 95) if os.path.exists(null_file) else np.nan
        for kind, levels in [("concentrated", [0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]), ("diffuse", [0, 0.05, 0.1, 0.2, 0.4, 0.8])]:
            for lev in levels:
                aucs, pops = [], []
                for r in range(REPS):
                    rng = np.random.RandomState(1000 * r + 7)
                    idx = rng.permutation(len(L)); A, B = L[idx[:n_a]].copy(), L[idx[n_a:]]
                    if kind == "concentrated":
                        k = int(round(lev * n_a)); A[:k, dur] = B[:, dur].max() * (2 + rng.rand(k))
                    else:
                        A[:, dur] = A[:, dur] * (1 + lev)
                    pops.append(roc_auc_score(np.r_[np.ones(len(A)), np.zeros(len(B))], np.r_[A[:, dur], B[:, dur]]))
                    X = np.r_[A, B]; y = np.r_[np.ones(len(A)), np.zeros(len(B))]
                    aucs.append(cross_val_score(rf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=r), scoring="roc_auc").mean())
                aucs = np.array(aucs)
                rows.append(dict(scenario=a, lookalike=t, signal=kind, level=lev, n_anom=n_a, n_legit=len(L) - n_a,
                                 duration_auc=np.mean(pops), cv_auc_mean=aucs.mean(), cv_auc_sd=aucs.std(), crit_null95=crit,
                                 power=float((aucs > crit).mean()) if crit == crit else np.nan))
                log(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "C2ST_power.csv"), index=False)

# ---------------------------------------------------------------------------------------------------------------- lookalike
if "lookalike" in STAGES:
    rows = []; norm = d.label == 0; anoms = sorted(d[d.label == 1].scenario_id.unique())
    for fs in ["S1_full", "S3_traffic_behaviour", "S4_timing_entropy"]:
        X = d[FEATURE_SETS[fs]].fillna(-1).to_numpy(); sc = StandardScaler().fit(X[norm]); Z = sc.transform(X)
        for metric in ["euclidean", "manhattan", "cosine"]:
            nn = NearestNeighbors(n_neighbors=15, metric=metric, algorithm="brute").fit(Z[norm])
            for s in anoms:
                idx = nn.kneighbors(Z[(d.scenario_id == s).to_numpy()])[1]
                ns = d.scenario_id[norm].to_numpy()
                for k in [1, 5, 15]:
                    votes = pd.Series([pd.Series(ns[r[:k]]).mode().iloc[0] for r in idx]).value_counts()
                    rows.append(dict(scenario=s, feature_set=fs, metric=metric, k=k, lookalike=votes.index[0], share=votes.iloc[0] / len(idx),
                                     agrees_with_frozen=(votes.index[0] == LOOKALIKE.get(s, votes.index[0])) if s in LOOKALIKE else np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "LOOKALIKE_sensitivity.csv"), index=False)
    rows = []
    fams = sorted(d[d.label == 0].scenario_id.unique())
    for a in LOOKALIKE:
        for t in fams:
            X, y, _ = pair(a, t)
            auc = cross_val_score(rf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
            rows.append(dict(scenario=a, legit_family=t, rf_auc=auc, frozen_lookalike=(t == LOOKALIKE[a]))); log(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "C2ST_all_families.csv"), index=False)

# ---------------------------------------------------------------------------------------------------------------- tuning
if "tuning" in STAGES:
    GRID = [dict(max_depth=md, learning_rate=lr, min_child_weight=mc) for md in [3, 6, 10] for lr in [0.05, 0.3] for mc in [1, 5]]
    rows = []
    for seed in range(10):
        sp = grouped_split(d, seed); tr, va, te = sp == "train", sp == "val", sp == "test"
        X = matrix(d, "S1_full", tr); y = d.label.to_numpy()
        for name, cfgs in [("default", [dict()]), ("tuned", GRID)]:
            best, bs = None, -1
            for c in cfgs:
                m = XGBClassifier(n_estimators=200, random_state=0, eval_metric="logloss", n_jobs=NJ, verbosity=0, **c).fit(X[tr], y[tr])
                sv = m.predict_proba(X[va])[:, 1]; a_ = roc_auc_score(y[va], sv) + 1e-3 * 0
                f1v = sv >= thr_f1(y[va], sv); score = 2 * (f1v & (y[va] == 1)).sum() / (f1v.sum() + (y[va] == 1).sum())
                if score > bs: bs, best = score, (c, m, thr_f1(y[va], sv))
            c, m, thr = best; st = m.predict_proba(X)[:, 1] >= thr
            for s in sorted(d[te & (y == 1)].scenario_id.unique()):
                k = te & (d.scenario_id == s).to_numpy()
                rows.append(dict(seed=seed, xgb=name, params=str(c), scenario=s, n=int(k.sum()), recall=float(st[k].mean())))
            rows.append(dict(seed=seed, xgb=name, params=str(c), scenario="ALL_anomalies", n=int((te & (y == 1)).sum()), recall=float(st[te & (y == 1)].mean())))
            rows.append(dict(seed=seed, xgb=name, params=str(c), scenario="FPR_legit", n=int((te & (y == 0)).sum()), recall=float(st[te & (y == 0)].mean())))
        log("tuning split", seed, "done")
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "XGB_tuning_per_scenario_raw.csv"), index=False)
    S = T.groupby(["scenario", "xgb"]).recall.agg(["mean", "min", "max"]).unstack("xgb"); S.to_csv(os.path.join(OUT, "XGB_tuning_per_scenario.csv"))
    log(S.round(4).to_string())
