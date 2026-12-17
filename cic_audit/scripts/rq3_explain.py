"""
CIC-PQC_OAV v1 -- 5-seed baselines, generalisation tests (RQ3) and SHAP explanations.

Usage:
    python rq3_explain.py --features ml_features_and_labels.csv --manifest scenario_manifest.csv --out out_rq3

Outputs (CSV tables + PNG figures) in --out. Takes ~10 min on 2 CPU cores.
"""
import argparse, os, re, time, warnings, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, precision_recall_curve)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2, 3, 4]

# ---- chart style (reference palette: first three categorical slots, validated all-pairs) ----
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"   # blue, orange, aqua
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.family": "DejaVu Sans",
})


def models_for(seed):
    return {
        "RF": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "XGB": XGBClassifier(n_estimators=200, random_state=seed, eval_metric="logloss", n_jobs=-1, verbosity=0),
        "LGBM": LGBMClassifier(random_state=seed, verbose=-1, n_jobs=-1),
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed)),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                                             max_iter=300, random_state=seed)),
    }


def score(m, X):
    return m.predict_proba(X)[:, 1]


def best_f1_thr(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[int(np.nanargmax(f[:-1]))])


def prf(y, pred):
    return (100 * precision_score(y, pred, zero_division=0), 100 * recall_score(y, pred, zero_division=0),
            100 * f1_score(y, pred, zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="out_rq3"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    seeds = SEEDS[:2] if a.quick else SEEDS

    f = pd.read_csv(a.features); m = pd.read_csv(a.manifest)
    m["ID"] = m["ID"].astype(str).str.replace(r"\.pcap$", "", regex=True)
    d = f.merge(m, on="ID", how="left", validate="one_to_one")
    assert d["scenario_id"].notna().all(), "manifest join failed"
    feat = [c for c in f.columns if c not in ("label", "split", "taxonomy", "ID")]
    X = d[feat].astype(float).fillna(-1).reset_index(drop=True)
    y = d["label"].astype(int).to_numpy(); sp = d["split"].to_numpy(); scen = d["scenario_id"].to_numpy()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    normal = y == 0
    # families for normal traffic
    kem = np.select([d["e1_alg_suite_x25519"].astype(bool), d["e1_alg_suite_mlkem768"].astype(bool),
                     d["e1_alg_suite_mlkem1024"].astype(bool)], ["x25519", "mlkem768", "mlkem1024"], "other")
    cert = d["scenario_id"].str.extract(r"^normal_[A-Za-z0-9]+_(.+)_cert$")[0].fillna("n/a").to_numpy()
    anom_scen = sorted(set(scen[y == 1]), key=lambda s: -np.sum(scen == s))
    log = {"features": feat, "n": int(len(d))}

    # ------------------------------------------------------------ A. 5-seed baselines
    print("A. 5-seed baselines on the predefined split")
    rows, scen_rows = [], []
    for seed in seeds:
        ms = models_for(seed)
        # one-class: Isolation Forest on train normals only
        iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(X[tr & normal])
        for name, mdl in list(ms.items()) + [("IsoForest (normal-only)", iso)]:
            if name.startswith("Iso"):
                s_va, s_te = -mdl.score_samples(X[va]), -mdl.score_samples(X[te]); thr0 = None
            else:
                mdl.fit(X[tr], y[tr]); s_va, s_te = score(mdl, X[va]), score(mdl, X[te]); thr0 = 0.5
            thr = best_f1_thr(y[va], s_va)
            p, r, f1 = prf(y[te], s_te >= thr)
            row = dict(model=name, seed=seed, precision=p, recall=r, f1=f1,
                       roc_auc=100 * roc_auc_score(y[te], s_te), pr_auc=100 * average_precision_score(y[te], s_te))
            if thr0 is not None:
                p0, r0, f10 = prf(y[te], s_te >= thr0); row.update(precision_at_0_5=p0, recall_at_0_5=r0, f1_at_0_5=f10)
            rows.append(row)
            pred = s_te >= thr
            for s in anom_scen:
                mask = scen[te] == s
                scen_rows.append(dict(model=name, seed=seed, scenario=s, n=int(mask.sum()), recall=100 * pred[mask].mean()))
            print(f"  seed {seed} {name}: R={r:.1f} P={p:.1f}")
    base = pd.DataFrame(rows); base.to_csv(os.path.join(a.out, "A_baselines_5seeds_raw.csv"), index=False)
    agg = base.groupby("model").agg(["mean", "std"]).drop(columns="seed", level=0)
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]; agg = agg.round(2)
    agg.to_csv(os.path.join(a.out, "A_baselines_5seeds_summary.csv"))
    sc = pd.DataFrame(scen_rows)
    scen_tab = sc.groupby(["scenario", "model"])["recall"].mean().unstack().round(1)
    scen_tab["n_test"] = sc.groupby("scenario")["n"].first()
    scen_tab.to_csv(os.path.join(a.out, "A_recall_by_scenario.csv"))
    print(agg[["precision_mean", "recall_mean", "recall_std", "f1_mean", "pr_auc_mean"]])

    # figure: recall by scenario heatmap
    order_models = ["RF", "XGB", "LGBM", "LR", "MLP", "IsoForest (normal-only)"]
    H = scen_tab[order_models].loc[anom_scen]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.grid(False)
    im = ax.imshow(H.values, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(order_models))); ax.set_xticklabels(["RF", "XGB", "LGBM", "LR", "MLP", "IsoForest\n(normal-only)"])
    ax.set_yticks(range(len(H))); ax.set_yticklabels([f"{s}  (n={int(scen_tab.loc[s,'n_test'])})" for s in H.index])
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 55 else INK)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Test recall (%)", color=INK2); cb.outline.set_visible(False)
    ax.set_title("Test recall by anomaly scenario (mean of 5 seeds, threshold tuned on validation)", loc="left")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig1_recall_by_scenario.png"), dpi=200); plt.close()

    # ------------------------------------------------------------ B. leave-one-scenario-out
    print("B. Leave-one-anomaly-scenario-out")
    loso = []
    for s in anom_scen:
        held = scen == s
        trm, vam = tr & ~held, va & ~held
        for seed in seeds:
            ms = models_for(seed)
            for name in ["RF", "XGB", "LGBM", "LR"]:
                mdl = ms[name].fit(X[trm], y[trm])
                thr = best_f1_thr(y[vam], score(mdl, X[vam]))
                s_held = score(mdl, X[held]); s_tn = score(mdl, X[te & normal])
                auc = roc_auc_score(np.r_[np.zeros(len(s_tn)), np.ones(len(s_held))], np.r_[s_tn, s_held])
                loso.append(dict(scenario=s, n_heldout=int(held.sum()), model=name, seed=seed,
                                 recall_unseen=100 * np.mean(s_held >= thr), auc_unseen_vs_test_normals=100 * auc,
                                 fpr_test_normals=100 * np.mean(s_tn >= thr)))
        print(f"  {s}: done ({time.time()-t0:.0f}s)")
    loso = pd.DataFrame(loso); loso.to_csv(os.path.join(a.out, "B_loso_raw.csv"), index=False)
    loso_sum = loso.groupby(["scenario", "model"]).agg(recall_mean=("recall_unseen", "mean"), recall_sd=("recall_unseen", "std"),
                                                       auc_mean=("auc_unseen_vs_test_normals", "mean"),
                                                       fpr_mean=("fpr_test_normals", "mean")).round(2)
    loso_sum.to_csv(os.path.join(a.out, "B_loso_summary.csv"))
    seen = scen_tab[["RF", "XGB", "LR"]]

    # figure: seen vs unseen recall (dot plot), 3 models
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    yy = np.arange(len(anom_scen))
    for k, (name, col, off) in enumerate([("RF", C1, -0.22), ("XGB", C2, 0.0), ("LR", C3, 0.22)]):
        r = loso_sum.xs(name, level="model").loc[anom_scen]
        ax.errorbar(r["recall_mean"], yy + off, xerr=r["recall_sd"].fillna(0), fmt="o", ms=5, color=col,
                    ecolor=col, elinewidth=1, capsize=0, label=f"{name}, scenario unseen in training",
                    markeredgecolor="white", markeredgewidth=1)
        ax.plot(seen.loc[anom_scen, name], yy + off, "|", ms=9, mew=2, color=col, alpha=.55)
    ax.plot([], [], "|", ms=9, mew=2, color=INK2, label="same model, scenario seen (predefined split)")
    ax.set_yticks(yy); ax.set_yticklabels(anom_scen); ax.invert_yaxis()
    ax.set_xlim(-3, 103); ax.set_xlabel("Recall on the scenario (%)")
    ax.set_title("Generalisation: recall when an anomaly scenario is left out of training (5 seeds)", loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.32), ncol=2)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig2_loso_recall.png"), dpi=200, bbox_inches="tight"); plt.close()

    # ------------------------------------------------------------ C. unseen NORMAL families (false alarms)
    print("C. Leave-one-normal-family-out (false alarms on unseen normal traffic)")
    fam_rows = []
    for ftype, arr, fams in [("KEM", kem, ["x25519", "mlkem768", "mlkem1024"]),
                             ("certificate", cert, ["rsa", "rsa3072", "ecdsa_p256", "ecdsa_p384", "mldsa65", "mldsa87"])]:
        for fam in fams:
            out = normal & (arr == fam)
            if out.sum() == 0: continue
            trm, vam = tr & ~out, va & ~out
            for seed in seeds:
                ms = models_for(seed)
                for name in ["RF", "XGB", "LGBM", "LR"]:
                    mdl = ms[name].fit(X[trm], y[trm])
                    thr = best_f1_thr(y[vam], score(mdl, X[vam]))
                    s_te = score(mdl, X[te]); pred = s_te >= thr
                    fam_rows.append(dict(family_type=ftype, family=fam, model=name, seed=seed,
                                         fpr_unseen_family=100 * pred[out[te]].mean(),
                                         fpr_seen_families=100 * pred[(normal & ~out)[te]].mean(),
                                         recall_test_anomalies=100 * pred[(y == 1)[te]].mean()))
            print(f"  {ftype}={fam}: done ({time.time()-t0:.0f}s)")
    fam = pd.DataFrame(fam_rows); fam.to_csv(os.path.join(a.out, "C_family_out_raw.csv"), index=False)
    fam_sum = fam.groupby(["family_type", "family", "model"]).agg(
        fpr_unseen_mean=("fpr_unseen_family", "mean"), fpr_unseen_sd=("fpr_unseen_family", "std"),
        fpr_seen_mean=("fpr_seen_families", "mean"), recall_mean=("recall_test_anomalies", "mean")).round(2)
    fam_sum.to_csv(os.path.join(a.out, "C_family_out_summary.csv"))

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    labels = [f"{t}: {f_}" for t, f_ in fam_sum.reset_index()[["family_type", "family"]].drop_duplicates().itertuples(index=False)]
    keys = fam_sum.reset_index()[["family_type", "family"]].drop_duplicates().itertuples(index=False)
    keys = list(keys); xx = np.arange(len(keys)); w = 0.26
    for k, (name, col) in enumerate([("RF", C1), ("XGB", C2), ("LR", C3)]):
        vals = [fam_sum.loc[(t, f_, name), "fpr_unseen_mean"] for t, f_ in keys]
        sds = [fam_sum.loc[(t, f_, name), "fpr_unseen_sd"] for t, f_ in keys]
        ax.bar(xx + (k - 1) * w, vals, width=w - 0.03, color=col, label=name, yerr=sds, ecolor=INK2,
               error_kw=dict(lw=0.8), edgecolor="white", linewidth=1)
    ax.set_xticks(xx); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("False-alarm rate on the unseen\nnormal family (%)"); ax.set_ylim(0, 105)
    ax.set_title("Generalisation: false alarms when a normal KEM or certificate family is unseen in training", loc="left")
    ax.legend(ncol=3, loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig3_unseen_normal_family_fpr.png"), dpi=200); plt.close()

    # ------------------------------------------------------------ D. SHAP
    print("D. SHAP (XGB, seed 0, predefined split)")
    import shap
    xgb = models_for(0)["XGB"].fit(X[tr], y[tr])
    expl = shap.TreeExplainer(xgb); SV = expl.shap_values(X[te])
    sv = pd.DataFrame(SV, columns=feat); scen_te = scen[te]
    glob = sv.abs().mean().sort_values(ascending=False); glob.to_csv(os.path.join(a.out, "D_shap_global_mean_abs.csv"))
    top = list(glob.index[:12])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(range(len(top)), glob[top].values, color=C1, height=0.62, edgecolor="white")
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP value| on the test split (log-odds)")
    ax.set_title("Which features drive XGBoost's decisions", loc="left")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig4_shap_global.png"), dpi=200); plt.close()

    # per-scenario mean |SHAP| heatmap (test split), normals pooled
    grp = np.where(y[te] == 0, "all normal scenarios", scen_te)
    ps = sv.abs().groupby(grp).mean()[top[:10]]
    rows_order = anom_scen + ["all normal scenarios"]; ps = ps.loc[rows_order]
    ps.round(4).to_csv(os.path.join(a.out, "D_shap_by_scenario_mean_abs.csv"))
    fig, ax = plt.subplots(figsize=(8.2, 4.8)); ax.grid(False)
    vmax = np.nanpercentile(ps.values, 98)
    im = ax.imshow(ps.values, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(ps.shape[1])); ax.set_xticklabels(ps.columns, rotation=40, ha="right")
    ax.set_yticks(range(ps.shape[0])); ax.set_yticklabels(ps.index)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Mean |SHAP|", color=INK2); cb.outline.set_visible(False)
    ax.set_title("Evidence the model uses, per scenario (XGBoost, test split)", loc="left")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig5_shap_by_scenario.png"), dpi=200); plt.close()

    # look-alike pairs: signed mean SHAP, anomaly vs its twin normal scenario
    pairs = [("anomaly_hybrid_pki", "normal_mlkem768_rsa_cert"), ("net_high_loss_pqc", "normal_mlkem768_mldsa65_cert")]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharex=False)
    lk = {}
    for ax, (an, nm) in zip(axs, pairs):
        ma, mn = sv[scen_te == an].mean(), sv[scen_te == nm].mean()
        feats = (ma.abs() + mn.abs()).sort_values(ascending=False).index[:8]
        yy = np.arange(len(feats))
        ax.barh(yy - 0.2, mn[feats], height=0.38, color=C1, label=f"normal: {nm}", edgecolor="white")
        ax.barh(yy + 0.2, ma[feats], height=0.38, color=C2, label=f"anomaly: {an}", edgecolor="white")
        ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(yy); ax.set_yticklabels(feats); ax.invert_yaxis()
        ax.grid(axis="y", visible=False); ax.set_xlabel("Mean SHAP value (log-odds; >0 pushes towards 'anomaly')")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42))
        sa = xgb.predict_proba(X[te][scen_te == an])[:, 1]; sn = xgb.predict_proba(X[te][scen_te == nm])[:, 1]
        ax.set_title(f"{an}\nmean score {sa.mean():.3f} vs {sn.mean():.3f}", loc="left", fontsize=9)
        lk[an] = dict(twin=nm, mean_score_anom=float(sa.mean()), mean_score_twin=float(sn.mean()),
                      max_abs_shap_diff=float((ma - mn).abs().max()))
    plt.suptitle("The model sees the same evidence for the two missed scenarios as for their look-alike normals",
                 x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig6_shap_lookalikes.png"), dpi=200, bbox_inches="tight"); plt.close()
    log["lookalike_shap"] = lk; log["runtime_s"] = round(time.time() - t0, 1)
    json.dump(log, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
