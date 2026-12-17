"""Re-render the paper figures from the CSVs written by rq3_explain.py (+ recompute SHAP, ~20 s).

Usage: python make_figures.py --features ml_features_and_labels.csv --manifest scenario_manifest.csv --res out_rq3 --out figs
"""
import argparse, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
warnings.filterwarnings("ignore")

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e6e5e1", "#b9b8b2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.family": "DejaVu Sans",
})


def title(ax, main, sub=None):
    ax.set_title(main, loc="left", pad=18 if sub else 6)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--res", default="out_rq3"); ap.add_argument("--out", default="figs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    # ---------------- Fig 1: recall by scenario (heatmap)
    st = pd.read_csv(os.path.join(a.res, "A_recall_by_scenario.csv"), index_col=0)
    cols = ["RF", "XGB", "LGBM", "LR", "MLP", "IsoForest (normal-only)"]
    st = st.assign(_m=st[cols[:5]].mean(1)).sort_values(["_m", "n_test"], ascending=[True, False])
    H = st[cols]
    fig, ax = plt.subplots(figsize=(7.4, 4.9)); ax.grid(False)
    im = ax.imshow(H.values, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(["RF", "XGBoost", "LightGBM", "LogReg", "MLP", "IsoForest\n(normal-only)"])
    ax.set_yticks(range(len(H))); ax.set_yticklabels([f"{s}  (n={int(st.loc[s, 'n_test'])})" for s in H.index])
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H.values[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 55 else INK)
    for s_ in ax.spines.values(): s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Test recall (%)", color=INK2); cb.outline.set_visible(False)
    title(ax, "Two scenarios are missed by every model", "Test recall (%); mean of 5 seeds; threshold tuned on validation")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig1_recall_by_scenario.png"), dpi=200); plt.close()

    # ---------------- Fig 2: seen vs unseen (dumbbell, XGBoost) + AUC annotation
    lo = pd.read_csv(os.path.join(a.res, "B_loso_summary.csv"))
    x = lo[lo.model == "XGB"].set_index("scenario")
    seen = st["XGB"]
    order = x.assign(seen=seen).sort_values(["recall_mean", "seen"]).index.tolist()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    yy = np.arange(len(order))
    for i, s in enumerate(order):
        ax.plot([seen[s], x.loc[s, "recall_mean"]], [i, i], color=NEUTRAL, lw=1.5, zorder=1)
    ax.scatter(seen[order], yy, s=46, facecolor="white", edgecolor=C1, linewidth=2, zorder=3, label="seen in training (predefined split)")
    ax.errorbar(x.loc[order, "recall_mean"], yy, xerr=x.loc[order, "recall_sd"].fillna(0), fmt="o", ms=7, color=C2,
                ecolor=C2, elinewidth=1, mec="white", mew=1.2, zorder=4, label="left out of training (5 seeds, mean ± sd)")
    for i, s in enumerate(order):
        ax.text(106, i, f"AUC {x.loc[s, 'auc_mean']/100:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(yy); ax.set_yticklabels(order); ax.set_xlim(-3, 104); ax.set_ylim(len(order) - 0.5, -0.6)
    ax.set_xlabel("Recall on the scenario (%), XGBoost")
    title(ax, "Leaving one anomaly scenario out of training", "XGBoost; right-hand labels: ROC-AUC of the unseen scenario against test normals")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.3), ncol=2)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig2_loso_recall.png"), dpi=200, bbox_inches="tight"); plt.close()

    # ---------------- Fig 3: unseen normal family -> false alarms (horizontal bars, labelled)
    fm = pd.read_csv(os.path.join(a.res, "C_family_out_summary.csv"))
    fm["key"] = fm.family_type.str.replace("certificate", "cert") + ": " + fm.family
    keys = fm.key.drop_duplicates().tolist()
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    yy = np.arange(len(keys)); h = 0.26
    for k, (name, col) in enumerate([("RF", C1), ("XGB", C2), ("LR", C3)]):
        v = fm[fm.model == name].set_index("key").loc[keys]
        ax.barh(yy + (k - 1) * h, v.fpr_unseen_mean, height=h - 0.04, color=col, label=name, edgecolor="white", linewidth=1)
        for i, val in enumerate(v.fpr_unseen_mean):
            ax.text(val + 1.2, yy[i] + (k - 1) * h, f"{val:.0f}", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(yy); ax.set_yticklabels(keys); ax.invert_yaxis(); ax.set_xlim(0, 108); ax.grid(axis="y", visible=False)
    ax.set_xlabel("False alarms on the unseen normal family (%)")
    title(ax, "A new, legitimate KEM or certificate type triggers false alarms",
          "One normal family removed from training; false alarms on its test sessions (mean of 5 seeds)")
    ax.legend(ncol=3, loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig3_unseen_normal_family_fpr.png"), dpi=200); plt.close()

    # ---------------- SHAP figures (recomputed)
    import shap
    from xgboost import XGBClassifier
    f = pd.read_csv(a.features); m = pd.read_csv(a.manifest); m["ID"] = m.ID.str.replace(r"\.pcap$", "", regex=True)
    d = f.merge(m, on="ID"); feat = [c for c in f.columns if c not in ("label", "split", "taxonomy", "ID")]
    X = d[feat].astype(float).fillna(-1); y = d.label.values; tr = d.split.values == "train"; te = d.split.values == "test"
    xgb = XGBClassifier(n_estimators=200, random_state=0, eval_metric="logloss", verbosity=0, n_jobs=-1).fit(X[tr], y[tr])
    sv = pd.DataFrame(shap.TreeExplainer(xgb).shap_values(X[te]), columns=feat); sc = d.scenario_id.values[te]

    glob = sv.abs().mean().sort_values(ascending=False); top = list(glob.index[:12])
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.barh(range(len(top)), glob[top].values, color=C1, height=0.62, edgecolor="white")
    for i, v in enumerate(glob[top].values):
        ax.text(v + glob.max() * 0.01, i, f"{v:.2f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP value| (log-odds), test split")
    title(ax, "Timing, size and KEM identity drive XGBoost's decisions")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig4_shap_global.png"), dpi=200); plt.close()

    grp = np.where(y[te] == 0, "all normal scenarios", sc)
    ps = sv.abs().groupby(grp).mean()[top[:10]]
    rows = st.index.tolist() + ["all normal scenarios"]; ps = ps.loc[rows]
    fig, ax = plt.subplots(figsize=(8.4, 5.0)); ax.grid(False)
    im = ax.imshow(ps.values, cmap=BLUES, vmin=0, vmax=np.nanpercentile(ps.values, 98), aspect="auto")
    ax.set_xticks(range(ps.shape[1])); ax.set_xticklabels(ps.columns, rotation=40, ha="right")
    ax.set_yticks(range(ps.shape[0])); ax.set_yticklabels(ps.index)
    for s_ in ax.spines.values(): s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Mean |SHAP|", color=INK2); cb.outline.set_visible(False)
    title(ax, "Evidence used per scenario", "Mean |SHAP| (XGBoost, test split); rows ordered as in Fig. 1")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig5_shap_by_scenario.png"), dpi=200); plt.close()

    pairs = [("anomaly_hybrid_pki", "normal_mlkem768_rsa_cert"), ("net_high_loss_pqc", "normal_mlkem768_mldsa65_cert")]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for ax, (an, nm) in zip(axs, pairs):
        ma, mn = sv[sc == an].mean(), sv[sc == nm].mean()
        fs = [c for c in (ma.abs() + mn.abs()).sort_values(ascending=False).index[:8] if (abs(ma[c]) + abs(mn[c])) > 0.01]
        yy = np.arange(len(fs))
        ax.barh(yy - 0.2, mn[fs], height=0.38, color=C1, label=f"normal: {nm}", edgecolor="white")
        ax.barh(yy + 0.2, ma[fs], height=0.38, color=C2, label=f"anomaly: {an}", edgecolor="white")
        ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(yy); ax.set_yticklabels(fs); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Mean SHAP value (log-odds; > 0 pushes towards 'anomaly')")
        pa = xgb.predict_proba(X[te][sc == an])[:, 1].mean(); pn = xgb.predict_proba(X[te][sc == nm])[:, 1].mean()
        title(ax, an, f"mean anomaly score {pa:.2f} vs {pn:.2f} for its look-alike normal")
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1)
    plt.suptitle("The model sees the same evidence for each missed scenario as for its look-alike normal", x=0.01, ha="left", fontsize=10.5)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig6_shap_lookalikes.png"), dpi=200, bbox_inches="tight"); plt.close()
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
