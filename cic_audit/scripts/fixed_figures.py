"""Figures for the fixed-benchmark experiments. Usage: python fixed_figures.py --res out_fixed --out figs_fixed"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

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
FEAT_LABEL = {"all": "all 32 features", "no_kem": "without KEM-only features", "behaviour": "behaviour only"}


def title(ax, main, sub=None):
    ax.set_title(main, loc="left", pad=(18 + 11 * sub.count("\n")) if sub else 6)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="out_fixed"); ap.add_argument("--out", default="figs_fixed")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    E1 = pd.read_csv(os.path.join(a.res, "E1_raw.csv")); E2 = pd.read_csv(os.path.join(a.res, "E2_raw.csv")); E3 = pd.read_csv(os.path.join(a.res, "E3_raw.csv"))

    # ---- Fig 7: before / after removing the two signal-free scenarios (all features, valF1)
    s = E1[(E1.features == "all") & (E1.threshold == "valF1")].groupby(["data", "model"])[["recall", "f1"]].agg(["mean", "std"])
    models = ["RF", "XGB", "LGBM", "LR"]; names = {"RF": "Random Forest", "XGB": "XGBoost", "LGBM": "LightGBM", "LR": "Logistic Reg."}
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, met, lab in zip(axs, ["recall", "f1"], ["Test recall (%)", "Test F1 (%)"]):
        xx = np.arange(len(models)); w = 0.36
        for k, (dname, col, txt) in enumerate([("original", C1, "original benchmark"), ("corrected", C2, "two signal-free scenarios removed")]):
            v = [s.loc[(dname, m), (met, "mean")] for m in models]
            ax.bar(xx + (k - 0.5) * w, v, width=w - 0.04, color=col, label=txt, edgecolor="white")
            for i, val in enumerate(v):
                ax.text(xx[i] + (k - 0.5) * w, val + 0.6, f"{val:.1f}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(xx); ax.set_xticklabels([names[m] for m in models], fontsize=7.5); ax.set_ylim(0, 108); ax.grid(axis="x", visible=False)
        ax.set_title(lab, loc="left", fontsize=9, color=INK2)
    fig.text(0.01, 1.04, "Removing the two signal-free scenarios lifts every model to ~100%", fontsize=10.5, color=INK, ha="left")
    fig.text(0.01, 0.985, "Predefined split; all 32 features; threshold tuned on validation; mean of 5 seeds", fontsize=8, color=INK2, ha="left")
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.04, -0.1), ncol=2)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig7_before_after.png"), dpi=200, bbox_inches="tight"); plt.close()

    # ---- Fig 8: false alarms on an unseen legitimate family, by feature set (corrected data, valF1, mean of RF/XGB/LR)
    e2 = E2[(E2.data == "corrected") & (E2.threshold == "valF1")]
    e2 = e2.assign(key=e2.family_type + ": " + e2.family)
    H = e2.groupby(["key", "features"])["fpr_unseen"].mean().unstack()[["all", "no_kem", "behaviour"]]
    order = [k for k in ["KEM: x25519", "KEM: mlkem768", "KEM: mlkem1024", "cert: rsa", "cert: rsa3072", "cert: ecdsa_p256",
                         "cert: ecdsa_p384", "cert: mldsa65", "cert: mldsa87"] if k in H.index]
    H = H.loc[order]
    fig, ax = plt.subplots(figsize=(6.6, 4.4)); ax.grid(False)
    im = ax.imshow(H.values, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(["all 32\nfeatures", "without KEM-\nonly features", "behaviour\nonly"])
    ax.set_yticks(range(len(H))); ax.set_yticklabels(H.index)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H.values[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if v > 55 else INK)
    for s_ in ax.spines.values(): s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.set_label("False alarms on the unseen family (%)", color=INK2); cb.outline.set_visible(False)
    title(ax, "Behaviour-only features cut false alarms on new KEMs",
          "Corrected data; one legitimate family left out of training; mean of RF/XGB/LR, 5 seeds;\nECDSA P-256 is the exception")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig8_unseen_family_by_featureset.png"), dpi=200); plt.close()

    # ---- Fig 9: trade-off between catching unseen attacks and not flagging unseen legitimate families
    e3 = E3.groupby(["features", "threshold"])["recall_unseen"].mean()
    e2c = E2[E2.data == "corrected"].groupby(["features", "threshold"])["fpr_unseen"].mean()
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    mk = {"valF1": "o", "fpr1": "s"}; col = {"all": C1, "no_kem": C2, "behaviour": C3}
    for (fs, th), r in e3.items():
        x, yv = r, e2c.loc[(fs, th)]
        ax.scatter(x, yv, s=70, marker=mk[th], color=col[fs], edgecolor="white", linewidth=1.2, zorder=3)
        off = {("no_kem", "valF1"): (8, -18), ("all", "valF1"): (8, 4), ("behaviour", "valF1"): (8, -14)}.get((fs, th), (8, 4))
        ax.annotate(f"{FEAT_LABEL[fs]}\n{'F1-tuned' if th == 'valF1' else '1% FPR on normals'}", (x, yv), xytext=off,
                    textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlabel("Recall on an unseen attack type (%)  →  better")
    ax.set_ylabel("False alarms on an unseen legitimate\nKEM/certificate family (%)  ↓ better")
    ax.set_xlim(60, 100); ax.set_ylim(-2, max(60, e2c.max() + 8))
    ax.scatter([], [], marker="o", color=INK2, label="threshold tuned for F1 on validation")
    ax.scatter([], [], marker="s", color=INK2, label="threshold at 1% FPR on validation normals")
    ax.legend(loc="upper left")
    title(ax, "Behaviour-only features give the best balance", "Corrected data; mean over RF/XGB/LR, 5 seeds and all held-out groups")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig9_tradeoff.png"), dpi=200); plt.close()
    print("ok")


if __name__ == "__main__":
    main()
