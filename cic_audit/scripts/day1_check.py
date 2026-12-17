"""
CIC-PQC_OAV v1 -- day-1 kill tests (K1-K4) for the "82% recall ceiling" study.

Usage:
    python day1_check.py --features ml_features_and_labels.csv \
                         [--manifest scenario_manifest.csv] --out out_dir

Runs in about a minute on a laptop CPU. Writes:
    out_dir/report.md     human-readable results
    out_dir/summary.json  all numbers
    out_dir/*.png         figures
    out_dir/missed_ids.csv  missed test anomalies per model

Column names are auto-detected (label / split / taxonomy / id); override with
--label-col, --split-col, --tax-col, --id-col if detection is wrong.
"""
import argparse, json, os, re, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, precision_recall_curve, confusion_matrix)

warnings.filterwarnings("ignore")
SEED = 42

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Keskin (2026) test results, for the reproduction table
KESKIN = {
    "DT":  dict(precision=100.00, recall=82.34, f1=90.31, roc_auc=98.31, tp=825),
    "RF":  dict(precision=100.00, recall=82.34, f1=90.31, roc_auc=98.33, tp=825),
    "SVM": dict(precision=100.00, recall=82.24, f1=90.25, roc_auc=92.64, tp=824),
    "XGB": dict(precision=99.76,  recall=82.34, f1=90.21, roc_auc=98.35, tp=825),
    "KNN": dict(precision=100.00, recall=81.04, f1=89.53, roc_auc=94.85, tp=812),
}

LOG = []
def log(s=""):
    print(s)
    LOG.append(str(s))


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def find_col(df, override, patterns, exclude=()):
    if override:
        if override not in df.columns:
            sys.exit(f"Column '{override}' not found. Columns: {list(df.columns)}")
        return override
    cols = [c for c in df.columns if c not in exclude]
    for p in patterns:  # exact (case-insensitive) first
        for c in cols:
            if c.lower() == p:
                return c
    for p in patterns:  # then substring
        for c in cols:
            if p in c.lower():
                return c
    return None


def to_binary_label(s):
    if s.dtype.kind in "biuf":
        u = sorted(pd.unique(s.dropna()))
        if set(u) <= {0, 1}:
            return s.astype(int)
    low = s.astype(str).str.strip().str.lower()
    normal_words = {"0", "normal", "benign", "false", "0.0"}
    return (~low.isin(normal_words)).astype(int)


def norm_split(s):
    low = s.astype(str).str.strip().str.lower()
    m = {}
    for v in low.unique():
        if v.startswith("tr"):
            m[v] = "train"
        elif v.startswith("val") or v in ("dev", "valid"):
            m[v] = "val"
        elif v.startswith("te"):
            m[v] = "test"
        else:
            m[v] = v
    return low.map(m)


def metrics(y, pred, score=None):
    out = dict(
        precision=100 * precision_score(y, pred, zero_division=0),
        recall=100 * recall_score(y, pred, zero_division=0),
        f1=100 * f1_score(y, pred, zero_division=0),
    )
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn))
    if score is not None and len(np.unique(y)) == 2:
        out["roc_auc"] = 100 * roc_auc_score(y, score)
        out["pr_auc"] = 100 * average_precision_score(y, score)
    return out


def get_score(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except Exception:
            pass
    return model.decision_function(X)


def default_threshold(model):
    # predict() equivalent threshold on get_score()
    if hasattr(model, "predict_proba"):
        return 0.5
    return 0.0


def best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5


def threshold_for_precision(y, s, target):
    p, r, t = precision_recall_curve(y, s)
    ok = np.where(p[:-1] >= target)[0]
    if len(ok) == 0:
        return None
    i = ok[np.argmax(r[:-1][ok])]
    return float(t[i])


def md_table(rows, cols, fmt="{:.2f}"):
    head = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
    body = ""
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(fmt.format(v) if isinstance(v, float) else str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default="day1_out")
    ap.add_argument("--label-col"); ap.add_argument("--split-col")
    ap.add_argument("--tax-col"); ap.add_argument("--id-col")
    ap.add_argument("--skip-svm", action="store_true", help="skip SVM/KNN (slowest models)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = {}  # summary
    t0 = time.time()

    # ------------------------------------------------------------------ K1
    log("# CIC-PQC_OAV v1 -- day-1 check\n")
    log("## K1. Files and structure\n")
    df = pd.read_csv(a.features, low_memory=False)
    log(f"- Features file: `{os.path.basename(a.features)}`, {df.shape[0]:,} rows x {df.shape[1]} columns")
    S["n_rows"], S["n_cols"] = int(df.shape[0]), int(df.shape[1])
    S["columns"] = list(df.columns)

    label_c = find_col(df, a.label_col, ["label", "is_anomaly", "anomaly", "y", "target"])
    split_c = find_col(df, a.split_col, ["split", "partition", "subset", "fold"], exclude=[label_c])
    tax_c = find_col(df, a.tax_col, ["taxonomy", "scenario", "anomaly_type", "category", "attack_type"],
                     exclude=[label_c, split_c])
    id_c = find_col(df, a.id_col, ["session_id", "id", "sid", "flow_id", "uid"],
                    exclude=[label_c, split_c, tax_c])
    log(f"- Detected columns: label=`{label_c}`, split=`{split_c}`, taxonomy=`{tax_c}`, id=`{id_c}`")
    if label_c is None:
        sys.exit("Could not find the label column; pass --label-col")
    S["detected"] = dict(label=label_c, split=split_c, taxonomy=tax_c, id=id_c)

    df["_y"] = to_binary_label(df[label_c])
    if id_c is None:
        df["_id"] = np.arange(len(df)); id_c = "_id"
    log(f"- Label counts: {df['_y'].value_counts().to_dict()} (raw values: {df[label_c].value_counts().head(10).to_dict()})")
    S["label_counts"] = {int(k): int(v) for k, v in df["_y"].value_counts().items()}

    # other non-feature object columns (e.g. level, scenario text)
    meta_cols = [c for c in [label_c, split_c, tax_c, id_c] if c]
    extra_text = [c for c in df.columns if c not in meta_cols and not c.startswith("_")
                  and df[c].dtype == object]
    level_c = find_col(df, None, ["level", "label_level", "tier"], exclude=meta_cols)
    if level_c:
        log(f"- Possible label-level column: `{level_c}` -> {df[level_c].value_counts().head(10).to_dict()}")
    if extra_text:
        log(f"- Other text columns (excluded from features): {extra_text}")
    S["extra_text_cols"] = extra_text

    if split_c:
        df["_split"] = norm_split(df[split_c])
        ct = pd.crosstab(df["_split"], df["_y"])
        log("\nSplit x label:\n```\n" + ct.to_string() + "\n```")
        S["split_counts"] = {k: {int(c): int(v) for c, v in r.items()} for k, r in ct.iterrows()}
    else:
        log("- No split column found: making a stratified 60/20/20 split (seed 42).")
        rng = np.random.RandomState(SEED)
        df["_split"] = "train"
        for yv in (0, 1):
            idx = df.index[df["_y"] == yv].to_numpy(); rng.shuffle(idx)
            n = len(idx); df.loc[idx[int(.6*n):int(.8*n)], "_split"] = "val"; df.loc[idx[int(.8*n):], "_split"] = "test"

    if tax_c:
        ct = pd.crosstab(df[tax_c], df["_y"])
        log("\nTaxonomy x label:\n```\n" + ct.to_string() + "\n```")
        S["taxonomy_counts"] = {str(k): {int(c): int(v) for c, v in r.items()} for k, r in ct.iterrows()}

    # manifest join
    man = None
    if a.manifest and os.path.exists(a.manifest):
        man = pd.read_csv(a.manifest, low_memory=False)
        log(f"\n- Manifest: `{os.path.basename(a.manifest)}`, {man.shape[0]:,} rows, columns {list(man.columns)}")
        key_m = find_col(man, None, [id_c.lower(), "session_id", "id", "sid", "uid"])
        if key_m is None:
            log("- Manifest: no join key found. K4 (scenario join) FAILS until a key is identified.")
            man = None
        else:
            strip_ext = lambda s: s.astype(str).str.strip().str.replace(r"\.(pcap|pcapng|json|csv)$", "", regex=True)
            left = strip_ext(df[id_c]); man[key_m] = strip_ext(man[key_m]); right = man[key_m]
            rate = left.isin(set(right)).mean()
            log(f"- Manifest join `{id_c}` <-> `{key_m}`: {100*rate:.1f}% of feature rows matched")
            S["manifest_join_rate"] = float(rate)
            if rate > 0.5:
                man = man.rename(columns={key_m: "_mkey"}).drop_duplicates("_mkey")
                man_cols = [c for c in man.columns if c != "_mkey"]
                df["_jkey"] = left.to_numpy()
                df = df.merge(man.add_prefix("m_").rename(columns={"m__mkey": "_mkey"}),
                              left_on="_jkey", right_on="_mkey", how="left")
                df = df.drop(columns=[c for c in ["key_0"] if c in df.columns])
                for c in man_cols:
                    if df["m_" + c].nunique() <= 60:
                        log(f"  - manifest `{c}` values: {df['m_'+c].value_counts().head(15).to_dict()}")
            else:
                man = None
    else:
        log("- No manifest given.")

    # --------------------------------------------------------------- features
    drop = set(meta_cols) | set(extra_text) | {c for c in df.columns if c.startswith("_") or c.startswith("m_")}
    if level_c: drop.add(level_c)
    feat = [c for c in df.columns if c not in drop]
    X_all = df[feat].copy()
    for c in feat:
        if X_all[c].dtype == bool:
            X_all[c] = X_all[c].astype(int)
    X_all = X_all.apply(pd.to_numeric, errors="coerce")
    n_nan = int(X_all.isna().sum().sum())
    X_all = X_all.fillna(-1)
    log(f"\n- Features used: {len(feat)} (Keskin: 32). Missing values filled with -1: {n_nan:,}")
    log(f"- Feature names: {feat}")
    S["features"] = feat

    tr = (df["_split"] == "train").to_numpy(); va = (df["_split"] == "val").to_numpy(); te = (df["_split"] == "test").to_numpy()
    y = df["_y"].to_numpy(); ids = df[id_c].astype(str).to_numpy()
    Xtr, Xva, Xte = X_all[tr], X_all[va], X_all[te]
    ytr, yva, yte = y[tr], y[va], y[te]

    # duplicates with opposite labels -> hard ceiling evidence
    key = pd.util.hash_pandas_object(X_all, index=False).to_numpy()
    kdf = pd.DataFrame({"k": key, "y": y})
    both = kdf.groupby("k")["y"].nunique()
    conflict_keys = set(both[both > 1].index)
    conflict_mask = np.isin(key, list(conflict_keys))
    S["conflict_rows"] = int(conflict_mask.sum())
    S["test_anomalies_with_identical_normal"] = int((conflict_mask & te & (y == 1)).sum())
    log(f"- Rows whose exact feature vector appears with BOTH labels: {conflict_mask.sum():,} "
        f"(test anomalies affected: {S['test_anomalies_with_identical_normal']})")

    # single-feature leakage scan (train -> val ROC-AUC of each feature alone)
    lk = []
    for c in feat:
        try:
            auc = roc_auc_score(yva, Xva[c]); lk.append((c, max(auc, 1 - auc)))
        except Exception:
            pass
    lk.sort(key=lambda t: -t[1])
    log("\nStrongest single features (val ROC-AUC alone):")
    for c, v in lk[:10]:
        log(f"  - {c}: {v:.3f}")
    S["single_feature_auc_top10"] = lk[:10]

    # ------------------------------------------------------------------ K2
    log("\n## K2. Reproduction on the predefined split\n")
    models = {
        "DT": DecisionTreeClassifier(random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
    }
    if XGBClassifier:
        models["XGB"] = XGBClassifier(random_state=SEED, n_estimators=200, eval_metric="logloss", n_jobs=-1, verbosity=0)
    if LGBMClassifier:
        models["LGBM"] = LGBMClassifier(random_state=SEED, verbose=-1)
    if not a.skip_svm:
        models["SVM"] = make_pipeline(StandardScaler(), SVC(random_state=SEED))
        models["KNN"] = make_pipeline(StandardScaler(), KNeighborsClassifier())

    res, scores_te, scores_va, missed = [], {}, {}, {}
    for name, m in models.items():
        t1 = time.time(); m.fit(Xtr, ytr)
        s_te = get_score(m, Xte); s_va = get_score(m, Xva)
        thr0 = default_threshold(m)
        r = metrics(yte, (s_te > thr0).astype(int) if thr0 == 0.0 else (s_te >= thr0).astype(int), s_te)
        r["model"] = name; r["secs"] = round(time.time() - t1, 1)
        if name in KESKIN:
            r["keskin_recall"] = KESKIN[name]["recall"]; r["keskin_f1"] = KESKIN[name]["f1"]
        res.append(r); scores_te[name] = s_te; scores_va[name] = s_va
        pred = (s_te > thr0) if thr0 == 0.0 else (s_te >= thr0)
        missed[name] = set(ids[te][(yte == 1) & (~pred)])
    log(md_table(res, ["model", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fn", "fp", "keskin_recall", "keskin_f1", "secs"]))
    S["k2_results"] = res
    ok = [r for r in res if r["model"] in ("RF", "XGB", "SVM", "KNN")]
    k2_pass = all(abs(r["recall"] - KESKIN[r["model"]]["recall"]) < 3 and abs(r["f1"] - KESKIN[r["model"]]["f1"]) < 3 for r in ok)
    S["K2_reproduced"] = bool(k2_pass)
    log(f"**K2 {'PASS' if k2_pass else 'CHECK'}**: RF/XGB/SVM/KNN recall and F1 within 3 points of Keskin: {k2_pass}. "
        f"(DT is excluded: Keskin's tree settings are not reported, and an unpruned tree behaves differently.)")

    # ------------------------------------------------------------------ K4: miss sets
    log("\n## K4. Are the misses the same sessions, and where are they?\n")
    names = list(missed)
    inter = set.intersection(*[missed[n] for n in names if n in ("DT", "RF", "XGB")]) if all(n in missed for n in ("DT", "RF")) else set()
    union3 = set.union(*[missed[n] for n in names if n in ("DT", "RF", "XGB")]) if inter or all(n in missed for n in ("DT", "RF")) else set()
    log(f"- Missed by DT/RF/XGB: sizes {[len(missed[n]) for n in names if n in ('DT','RF','XGB')]}, "
        f"intersection {len(inter)}, union {len(union3)}")
    all_inter = set.intersection(*missed.values())
    log(f"- Missed by ALL {len(names)} models: {len(all_inter)}")
    jac = pd.DataFrame(index=names, columns=names, dtype=float)
    for i in names:
        for j in names:
            u = missed[i] | missed[j]
            jac.loc[i, j] = len(missed[i] & missed[j]) / len(u) if u else 1.0
    log("\nJaccard overlap of miss sets:\n```\n" + jac.round(3).to_string() + "\n```")
    S["miss_sizes"] = {n: len(missed[n]) for n in names}
    S["miss_intersection_DT_RF_XGB"] = len(inter); S["miss_intersection_all"] = len(all_inter)
    pd.DataFrame([(n, i) for n in names for i in sorted(missed[n])], columns=["model", "id"]).to_csv(
        os.path.join(a.out, "missed_ids.csv"), index=False)

    ref = "XGB" if "XGB" in missed else "RF"
    te_df = df[te].copy(); te_df["_missed"] = te_df[id_c].astype(str).isin(missed[ref])
    group_cols = [c for c in [tax_c, level_c] if c] + [c for c in df.columns if c.startswith("m_") and df[c].nunique() <= 60]
    S["miss_by_group"] = {}
    for gc in group_cols:
        an = te_df[te_df["_y"] == 1]
        g = an.groupby(gc)["_missed"].agg(["count", "sum"]).rename(columns={"count": "test_anomalies", "sum": "missed"})
        g["recall_%"] = 100 * (1 - g["missed"] / g["test_anomalies"])
        g["share_of_all_misses_%"] = 100 * g["missed"] / max(an["_missed"].sum(), 1)
        log(f"\nTest anomalies by `{gc}` ({ref} misses):\n```\n" + g.round(1).sort_values("missed", ascending=False).to_string() + "\n```")
        S["miss_by_group"][gc] = g.round(2).reset_index().astype({gc: str}).to_dict("records")
        if gc == tax_c or gc.startswith("m_"):
            top_share = g["share_of_all_misses_%"].max() if len(g) else 0
            S.setdefault("k4_top_share", float(top_share))
    # K4: misses are "concentrated" if >= 80% of them sit in scenarios that are mostly missed (recall < 50%)
    scen_c = next((c for c in ["m_scenario_id", "m_subtype", "m_scenario"] if c in df.columns), tax_c)
    an = te_df[te_df["_y"] == 1]
    g = an.groupby(scen_c)["_missed"].agg(["count", "sum"])
    bad = g[g["sum"] / g["count"] >= 0.5]
    share_bad = bad["sum"].sum() / max(g["sum"].sum(), 1)
    S["k4_failing_scenarios"] = {str(k): dict(test_n=int(r["count"]), missed=int(r["sum"])) for k, r in bad.iterrows()}
    S["k4_share_in_failing_scenarios"] = float(share_bad)
    S["k4_recall_ceiling_if_failing_scenarios_missed"] = float(100 * (1 - bad["count"].sum() / len(an)))
    k4_conc = share_bad >= 0.8
    log(f"\n**K4 {'PASS' if k4_conc else 'CHECK'}**: {100*share_bad:.1f}% of {ref} misses fall in {len(bad)} scenario(s) "
        f"with recall < 50%: {list(S['k4_failing_scenarios'])}. If those scenarios are entirely missed, "
        f"the recall ceiling is {S['k4_recall_ceiling_if_failing_scenarios_missed']:.1f}%.")
    S["K4_concentrated"] = bool(k4_conc)

    # RQ1 deep-dive: is each failing scenario separable from its look-alike normal scenario?
    if len(bad) and scen_c:
        log("\n### RQ1 deep-dive: failing scenario vs its look-alike normal scenario\n")
        from sklearn.model_selection import cross_val_score, StratifiedKFold
        from scipy.stats import ks_2samp
        normals = df["_y"].to_numpy() == 0
        scn = StandardScaler().fit(X_all[normals]); nnN = NearestNeighbors(n_neighbors=1).fit(scn.transform(X_all[normals]))
        S["rq1"] = []
        for sname in bad.index:
            am = (df[scen_c] == sname).to_numpy()
            j = nnN.kneighbors(scn.transform(X_all[am]))[1].ravel()
            twin = df.loc[normals, scen_c].iloc[j].value_counts()
            twin_name, twin_share = twin.index[0], twin.iloc[0] / am.sum()
            nm = (df[scen_c] == twin_name).to_numpy()
            idx = am | nm
            auc = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight="balanced"),
                                  X_all[idx], am[idx].astype(int), cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc")
            ks = sorted(((c, ks_2samp(X_all.loc[am, c], X_all.loc[nm, c]).statistic) for c in feat), key=lambda t: -t[1])
            n_const_equal = sum(1 for c in feat if X_all.loc[am, c].nunique() == 1 and X_all.loc[nm, c].nunique() == 1
                                and X_all.loc[am, c].iloc[0] == X_all.loc[nm, c].iloc[0])
            row = dict(scenario=str(sname), look_alike_normal=str(twin_name), share_nearest=round(float(twin_share), 3),
                       dedicated_rf_auc=round(float(auc.mean()), 3), auc_sd=round(float(auc.std()), 3),
                       max_ks=round(float(ks[0][1]), 3), max_ks_feature=ks[0][0], identical_constant_features=n_const_equal)
            S["rq1"].append(row)
            varying = [c for c, _ in ks if X_all.loc[am | nm, c].nunique() > 1][:4]
            if varying:
                fig, axs = plt.subplots(1, len(varying), figsize=(3.6 * len(varying), 2.8)); axs = np.atleast_1d(axs)
                for ax, c in zip(axs, varying):
                    lo, hi = np.percentile(X_all.loc[am | nm, c], [0.5, 99.5]); bins = np.linspace(lo, hi, 40)
                    ax.hist(X_all.loc[nm, c], bins=bins, density=True, alpha=.55, label=f"normal: {twin_name}")
                    ax.hist(X_all.loc[am, c], bins=bins, density=True, alpha=.55, label=f"anomaly: {sname}")
                    ax.set_title(c, fontsize=8)
                axs[0].legend(fontsize=6)
                plt.suptitle(f"{sname} vs look-alike normal (dedicated RF AUC {auc.mean():.2f})", fontsize=9)
                plt.tight_layout(); plt.savefig(os.path.join(a.out, f"lookalike_{sname}.png"), dpi=150); plt.close()
            log(f"- `{sname}`: {100*twin_share:.0f}% of its sessions have nearest normal in `{twin_name}`. "
                f"A dedicated RF trained only to tell them apart gets ROC-AUC {auc.mean():.3f} ± {auc.std():.3f} (0.5 = chance). "
                f"Largest KS distance on any feature: {ks[0][1]:.3f} ({ks[0][0]}). "
                f"{n_const_equal}/{len(feat)} features are the same constant in both.")

    # ------------------------------------------------------------------ K3 threshold
    log("\n## K3. Can a better threshold rescue the misses?\n")
    k3 = []
    for name in [n for n in ("XGB", "RF", "LGBM", "DT") if n in scores_te]:
        st, sv = scores_te[name], scores_va[name]
        t_f1 = best_f1_threshold(yva, sv)
        row = dict(model=name, thr_valF1=round(t_f1, 4))
        r1 = metrics(yte, (st >= t_f1).astype(int)); row.update(rec_valF1=r1["recall"], prec_valF1=r1["precision"])
        for tgt in (0.95, 0.90):
            t = threshold_for_precision(yva, sv, tgt)
            if t is not None:
                rr = metrics(yte, (st >= t).astype(int))
                row[f"rec@P{int(tgt*100)}"] = rr["recall"]; row[f"prec@P{int(tgt*100)}"] = rr["precision"]
        # best achievable on test itself (upper bound, not a fair result)
        p, r, _ = precision_recall_curve(yte, st)
        row["oracle_rec@P90"] = 100 * float(r[p >= 0.90].max()) if (p >= 0.90).any() else 0.0
        k3.append(row)
        plt.plot(r, p, label=name)
    plt.xlabel("Recall (test)"); plt.ylabel("Precision (test)"); plt.title("Precision-recall, test split")
    plt.axvline(0.823, ls="--", c="grey", lw=0.8); plt.legend(); plt.grid(alpha=.3)
    plt.savefig(os.path.join(a.out, "pr_curves.png"), dpi=150, bbox_inches="tight"); plt.close()
    log(md_table(k3, list(k3[0].keys())))
    S["k3"] = k3
    k3_kill = any(r.get("rec@P90", 0) >= 97 for r in k3)
    S["K3_threshold_rescues"] = bool(k3_kill)
    log(f"**K3 {'KILL (ceiling is a threshold artefact)' if k3_kill else 'PASS (ceiling survives threshold tuning)'}**: "
        f"best test recall at >=90% precision (threshold set on validation) = {max(r.get('rec@P90', 0) for r in k3):.1f}%")

    # where do the misses rank among normals?
    st = scores_te[ref]; norm_s = np.sort(st[yte == 0])
    miss_mask = (yte == 1) & np.isin(ids[te], list(missed[ref]))
    if miss_mask.any():
        frac_above = 1 - np.searchsorted(norm_s, st[miss_mask], side="right") / len(norm_s)
        S["miss_rank"] = dict(median_frac_normals_scoring_higher=float(np.median(frac_above)),
                              share_misses_outranking_99pct_normals=float(np.mean(frac_above <= 0.01)),
                              share_misses_with_score_tied_to_normal_mode=float(np.mean(np.isclose(st[miss_mask], np.median(norm_s)))))
        log(f"- {ref}: median share of test normals scoring at/above a missed anomaly = {100*np.median(frac_above):.1f}%")
        plt.hist(norm_s, bins=50, alpha=.6, label="normal", density=True)
        plt.hist(st[miss_mask], bins=50, alpha=.6, label="missed anomaly", density=True)
        plt.hist(st[(yte == 1) & ~miss_mask], bins=50, alpha=.6, label="caught anomaly", density=True)
        plt.yscale("log"); plt.xlabel(f"{ref} score"); plt.legend(); plt.title("Score distribution, test split")
        plt.savefig(os.path.join(a.out, "score_hist.png"), dpi=150, bbox_inches="tight"); plt.close()

    # ------------------------------------------------------------------ rules vs ML (RQ2 preview)
    log("\n## RQ2 preview. Dataset rules alone vs ML\n")
    outcome_cols = [c for c in feat if re.search(r"conn_outcome", c, re.I)]
    alg_cols = [c for c in feat if re.search(r"alg_suite", c, re.I)]
    log(f"- Rule columns found: outcome={outcome_cols}, alg_suite={alg_cols}")
    rule = np.zeros(len(df), dtype=bool)
    succ = [c for c in outcome_cols if re.search(r"success", c, re.I)]
    fail = [c for c in outcome_cols if re.search(r"fail", c, re.I)]
    if succ:
        rule |= (X_all[succ[0]].to_numpy() == 0)
    elif fail:
        rule |= (X_all[fail].to_numpy() == 1).any(1)
    unk = [c for c in alg_cols if re.search(r"unknown|other", c, re.I)]
    if unk:
        rule |= (X_all[unk].to_numpy() == 1).any(1)
    elif alg_cols:
        rule |= (X_all[alg_cols].to_numpy().sum(1) == 0)  # no known suite set
    S["rules_found"] = bool(outcome_cols or alg_cols)
    if outcome_cols or alg_cols:
        rr = metrics(yte, rule[te].astype(int)); rr["model"] = "Rules only (L1/L2)"
        caught_ml = (yte == 1) & ~np.isin(ids[te], list(missed[ref]))
        caught_rule = (yte == 1) & rule[te]
        log(md_table([rr], ["model", "precision", "recall", "f1", "tp", "fn", "fp"]))
        log(f"- Test anomalies caught by {ref}: {caught_ml.sum()}, by rules: {caught_rule.sum()}, "
            f"by {ref} but NOT rules: {(caught_ml & ~caught_rule).sum()}, by rules but NOT {ref}: {(caught_rule & ~caught_ml).sum()}")
        S["rules"] = rr; S["ml_beyond_rules"] = int((caught_ml & ~caught_rule).sum())
        if tax_c:
            an = te_df[te_df["_y"] == 1].copy(); an["_rule"] = rule[te][yte == 1]
            log("\nRule coverage by taxonomy (test anomalies):\n```\n" +
                an.groupby(tax_c)["_rule"].agg(["count", "sum"]).rename(columns={"sum": "caught_by_rules"}).to_string() + "\n```")
        # ML without rule columns
        keep = [c for c in feat if c not in outcome_cols + alg_cols]
        rows = []
        for name, mk in [("RF", lambda: RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1))] + \
                        ([("XGB", lambda: XGBClassifier(random_state=SEED, n_estimators=200, eval_metric="logloss", n_jobs=-1, verbosity=0))] if XGBClassifier else []):
            m = mk().fit(Xtr[keep], ytr); s = get_score(m, Xte[keep])
            r = metrics(yte, (s >= 0.5).astype(int), s); r["model"] = f"{name} without rule columns"; rows.append(r)
        log(md_table(rows, ["model", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fn", "fp"]))
        S["ml_without_rule_cols"] = rows
    else:
        log("- Rule columns not identified; check feature names manually.")

    # ------------------------------------------------------------------ overlap plot
    rf = models["RF"]; imp = pd.Series(rf.feature_importances_, index=feat).sort_values(ascending=False)
    S["rf_importance_top10"] = imp.head(10).round(4).to_dict()
    log("\nTop RF features: " + ", ".join(f"{k} ({v:.3f})" for k, v in imp.head(8).items()))
    top3 = list(imp.index[:3])
    jitter_cols = [c for c in feat if re.search(r"jitter|latency|duration|delay|time", c, re.I)]
    plot_feats = list(dict.fromkeys(top3 + jitter_cols[:3]))[:6]
    fig, axes = plt.subplots(1, len(plot_feats), figsize=(4 * len(plot_feats), 3.2))
    axes = np.atleast_1d(axes)
    Xt = Xte.reset_index(drop=True); missm = np.isin(ids[te], list(missed[ref]))
    for ax, c in zip(axes, plot_feats):
        for lab, mask in [("normal", yte == 0), ("caught anom.", (yte == 1) & ~missm), ("missed anom.", missm)]:
            v = Xt.loc[mask, c]
            if len(v): ax.hist(v, bins=40, alpha=.55, density=True, label=lab)
        ax.set_title(c, fontsize=8)
    axes[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "overlap_features.png"), dpi=150); plt.close()

    # nearest neighbours: are misses closer to normals than to caught anomalies?
    sc = StandardScaler().fit(Xtr)
    Ztr = sc.transform(Xtr); Zte = sc.transform(Xte)
    nn_norm = NearestNeighbors(n_neighbors=1).fit(Ztr[ytr == 0]); nn_anom = NearestNeighbors(n_neighbors=1).fit(Ztr[ytr == 1])
    if missm.any():
        dN = nn_norm.kneighbors(Zte[missm])[0].ravel(); dA = nn_anom.kneighbors(Zte[missm])[0].ravel()
        S["nn_missed"] = dict(share_closer_to_normal=float(np.mean(dN < dA)), share_identical_to_train_normal=float(np.mean(dN < 1e-9)),
                              median_d_normal=float(np.median(dN)), median_d_anom=float(np.median(dA)))
        log(f"- Missed anomalies: {100*np.mean(dN < dA):.1f}% are closer to a training normal than to a training anomaly; "
            f"{100*np.mean(dN < 1e-9):.1f}% are identical to a training normal")

    # ------------------------------------------------------------------ RQ3 preview: leave-one-type-out
    loto_c = next((c for c in ["m_subtype", "m_scenario_id", "m_scenario"] if c in df.columns), tax_c)
    if loto_c:
        log(f"\n## RQ3 preview. Leave-one-anomaly-type-out (RF, grouped by `{loto_c}`)\n")
        rows = []
        types = [t for t in df.loc[df["_y"] == 1, loto_c].unique()]
        for t in types:
            trm = tr & ~((df["_y"] == 1) & (df[loto_c] == t)).to_numpy()
            tem = te & (((df["_y"] == 1) & (df[loto_c] == t)) | (df["_y"] == 0)).to_numpy()
            m = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1).fit(X_all[trm], y[trm])
            s = get_score(m, X_all[tem]); r = metrics(y[tem], (s >= .5).astype(int), s)
            seen = te & ((df["_y"] == 1) & (df[loto_c] == t)).to_numpy()
            rows.append(dict(held_out=str(t), n_test=int(seen.sum()), recall_unseen=r["recall"], precision=r["precision"], roc_auc=r.get("roc_auc", float("nan"))))
        log(md_table(rows, ["held_out", "n_test", "recall_unseen", "precision", "roc_auc"]))
        S["rq3_lotypeo"] = rows

    S["runtime_s"] = round(time.time() - t0, 1)
    # verdict
    log("\n## Verdict\n")
    v = []
    v.append(f"- K1 data: {S['n_rows']:,} rows, {len(feat)} features, manifest join {'OK' if S.get('manifest_join_rate', 0) > .9 else 'NOT OK / not given'}")
    v.append(f"- K2 reproduction: {'yes' if S['K2_reproduced'] else 'no -- see table'}")
    v.append(f"- K3 threshold rescue: {'YES -> ceiling story dies, pivot to RQ2+RQ3' if S['K3_threshold_rescues'] else 'no -> ceiling is real'}")
    v.append(f"- K4 misses concentrated: {'yes' if S['K4_concentrated'] else 'no / check'}; same sessions across DT/RF/XGB: {S['miss_intersection_DT_RF_XGB']} shared")
    for line in v: log(line)
    log(f"\nRuntime: {S['runtime_s']} s")

    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(S, f, indent=2, default=str)
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(LOG))


if __name__ == "__main__":
    main()
