"""All figures of the manuscript and its supplement, with their figure-source CSVs:
  fig1_study_design            study design
  fig2_two_questions           record-level verdict x observability for the 11 anomaly scenarios (from IA_table.csv)
  fig3_frame_bytes             frame-level byte accounting (from AUDIT_byte_accounting.csv)
  fig4_loss                    loss sweeps and mixture model (testbed/results/hs_pooled3, hs4)
  fig5_transfer_scores         transfer scores vs thresholds (from TRANSFER_clients_raw.csv, TRANSFER_margins.csv)
  fig6_operating_envelope      operating envelope (from RS_envelope_raw.csv)
  figS1-figS3                  supplementary figures
Usage (from the repository root): python figures_data/make_figures.py [OUT_DIR=figures_data]
The record-level verdicts in the two-questions figure are those argued in Section 5 (hybrid PKI and exfiltration
contradicted; high loss weak; mimicry unresolved; all others not contradicted); the AUCs come from IA_table.csv."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "figures_data")
BLUE, ORANGE, AQUA, YELLOW, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#b8b8b0", "#222222", "#666666"
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=220); plt.close(fig)
def box(ax, x, y, w, h, text, fc="white", ec=GREY, fs=7, bold=False, tc=INK, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", wrap=True)
def arrow(ax, x1, y1, x2, y2, c=MUTED, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, color=c, lw=0.9, ls=ls))

# ---------- M1: study design (Section IV, full width)
fig = plt.figure(figsize=(7.16, 3.35)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.add_patch(Rectangle((0.01, 0.53), 0.98, 0.44, fc="#f2f6fc", ec="none")); ax.add_patch(Rectangle((0.01, 0.03), 0.98, 0.46, fc="#f6f6f2", ec="none"))
ax.text(0.02, 0.945, "(a) Audit of the released benchmark (exploratory)", fontsize=8, fontweight="bold", color=BLUE)
ax.text(0.02, 0.455, "(b) Independent OpenSSL 3.5 testbed (hash-frozen plan H1–H6; later runs post hoc)", fontsize=8, fontweight="bold", color="#444444")
box(ax, 0.03, 0.62, 0.13, 0.26, "PQC-OAV v1\n40,010 sessions\n21 scenarios\n\nfeatures · manifest\nparsed records\n(no captures)", fc="white", ec=BLUE)
steps = [("Record-level audit", "does the record show\nthe named event?\nbyte & frame accounting"),
         ("Observability", "C2ST vs look-alike\ntuned and default learners\ngrouped & time folds"),
         ("Plateau\ndecomposition", "per-scenario recall\nobservable share\n10 fingerprint-disjoint splits"),
         ("Generalisation", "G1 family · G2 key exch.\nG3 attack holdouts\nD_all vs D_corr")]
for i, (t, s) in enumerate(steps):
    x = 0.20 + i * 0.165
    box(ax, x, 0.75, 0.15, 0.10, t, fc=BLUE, ec=BLUE, tc="white", bold=True, fs=6.6)
    ax.text(x + 0.075, 0.69, s, ha="center", va="center", fontsize=6.2, color=INK)
    arrow(ax, 0.16 if i == 0 else x - 0.015, 0.80, x, 0.80)
box(ax, 0.87, 0.62, 0.11, 0.26, "Derivative\naudit\n(Junaid et al.)\n70,000 rows\ntraced to\nPQC-OAV", fc="white", ec=BLUE)
arrow(ax, 0.845, 0.80, 0.87, 0.80)
# testbed lane: topology
box(ax, 0.03, 0.18, 0.11, 0.18, "TLS client\nOpenSSL 3.5.4\n12 legit families\n+ 7 anomalies", fc="white", ec="#888888")
ax.text(0.085, 0.13, "capture (tcpdump)", ha="center", fontsize=6, color=MUTED); arrow(ax, 0.085, 0.145, 0.085, 0.18)
ax.plot([0.14, 0.24], [0.27, 0.27], color=INK, lw=1.2); ax.text(0.19, 0.29, "veth, MTU 1500\noffloads off", ha="center", fontsize=5.8, color=MUTED, va="bottom")
box(ax, 0.24, 0.18, 0.12, 0.18, "relay\n(TCP-terminating)\ndelay · jitter", fc="white", ec="#888888")
box(ax, 0.225, 0.055, 0.15, 0.085, "iptables random drop\n+ per-session counters", fc="#fff3e8", ec=ORANGE, fs=5.8)
arrow(ax, 0.30, 0.14, 0.30, 0.18, c=ORANGE)
ax.plot([0.36, 0.42], [0.27, 0.27], color=INK, lw=1.2, ls="--"); ax.text(0.39, 0.29, "loopback", ha="center", fontsize=5.8, color=MUTED, va="bottom")
box(ax, 0.42, 0.18, 0.10, 0.18, "TLS server\n7 certificate\nchains incl.\nmixed chain", fc="white", ec="#888888")
runs = [("Main runs ×2", "5,601 sessions each\napplication rounds"), ("Handshake-only ×4", "0.1–10% drop;\none run without relay")]
for i, (t, s) in enumerate(runs):
    box(ax, 0.57, 0.25 - i * 0.14, 0.13, 0.10, t + "\n" + s, fc="white", ec="#888888", fs=6)
arrow(ax, 0.52, 0.27, 0.57, 0.30); arrow(ax, 0.52, 0.25, 0.57, 0.16)
for i, (t, c) in enumerate([("H1 mixed chain\nobservable?", "#555"), ("H2 loss trace\n+ loss-rate fit", "#555"), ("H3–H5 holdouts\n& detection", "#555")]):
    box(ax, 0.73, 0.29 - i * 0.095, 0.11, 0.075, t, fc="white", ec="#888888", fs=5.8)
    arrow(ax, 0.70, 0.22, 0.73, 0.33 - i * 0.095)
box(ax, 0.87, 0.11, 0.11, 0.24, "Transfer test\n(partial H6)\n\ntrain on\nPQC-OAV;\nscore 5\nclient stacks", fc="white", ec=AQUA, lw=1.3)
ax.plot([0.095, 0.095, 0.925], [0.62, 0.51, 0.51], color=AQUA, lw=1.1)
arrow(ax, 0.925, 0.51, 0.925, 0.35, c=AQUA)
ax.text(0.5, 0.515, "models trained on PQC-OAV score testbed sessions and client-stack ClientHellos", fontsize=5.8, color=AQUA, va="bottom", ha="center")
arrow(ax, 0.84, 0.22, 0.87, 0.22)
save(fig, "fig1_study_design")

# ---------- two questions
IA = pd.read_csv(os.path.join(R, "cic_audit/results/IA_table.csv")).set_index("scenario")
VERDICT = {"anomaly_hybrid_pki": 3, "threat_data_exfil": 3, "net_high_loss_pqc": 2, "model_gray_rsa_mimicry": 1}  # Section V-B
LAB = {"anomaly_hybrid_pki": "hybrid PKI", "threat_data_exfil": "data exfiltration", "net_high_loss_pqc": "high loss", "model_gray_rsa_mimicry": "mimicry"}
src = IA[["lookalike", "auc_rf", "auc_lr", "auc_knn"]].copy(); src["verdict"] = [VERDICT.get(s, 0) for s in src.index]
src.to_csv(os.path.join(OUT, "figure_two_questions.csv"))
fig, ax = plt.subplots(figsize=(3.5, 2.35))
ax.axvspan(0.45, 0.65, color="#fbeee8", zorder=0); ax.text(0.55, 3.55, "barely separable", ha="center", fontsize=6.2, color=ORANGE)
ax.axhspan(2.5, 3.5, color="#f1effa", zorder=0)
for s, r in src.iterrows():
    lo, hi = min(r.auc_rf, r.auc_lr, r.auc_knn), max(r.auc_rf, r.auc_lr, r.auc_knn)
    c = ORANGE if r.auc_rf < 0.9 else (BLUE if r.verdict else GREY)
    if hi - lo > 0.005: ax.plot([lo, hi], [r.verdict, r.verdict], color=c, lw=2.2, alpha=0.45, solid_capstyle="round", zorder=2)
    ax.scatter(r.auc_rf, r.verdict, s=40, color=c, edgecolor="white", lw=0.8, zorder=3)
for s, v in VERDICT.items():
    x = src.loc[s, "auc_rf"]; ax.annotate(LAB[s], (x, v), xytext=(6 if x < 0.9 else -6, 5), textcoords="offset points",
                                          ha="left" if x < 0.9 else "right", fontsize=6.5, color=INK)
ax.annotate("seven scenarios: KEM and algorithm\nmismatch, PQC over TLS 1.2, latency,\njitter, overt downgrade, malformed key share",
            (1.0, 0), xytext=(-7, 3), textcoords="offset points", ha="right", va="bottom", fontsize=5.8, color=MUTED)
ax.set_yticks(range(4)); ax.set_yticklabels(["not contradicted", "unresolved\n(undocumented)", "weak evidence", "contradicted"], fontsize=6.5)
ax.set_ylim(-0.45, 3.8); ax.set_xlim(0.45, 1.04)
ax.set_xlabel("Observability: C2ST AUC vs look-alike family"); ax.set_ylabel("Record-level evidence for the label", fontsize=6.8)
ax.tick_params(axis="y", length=0); ax.grid(axis="x", color="#eeeeee"); ax.spines["left"].set_visible(False)
fig.tight_layout(); save(fig, "fig2_two_questions")

# ---------- frame-level byte accounting
B = pd.read_csv(os.path.join(R, "cic_audit/results/AUDIT_byte_accounting.csv"))
pick = [("threat_data_exfil", "Incomplete", "data exfiltration", "incomplete: ClientHello only"),
        ("model_gray_rsa_mimicry", "Incomplete", "mimicry", "incomplete: ClientHello only"),
        ("anomaly_hybrid_pki", "Success", "hybrid PKI (anomaly)", None),
        ("normal_mlkem768_rsa_cert", "Success", "ML-KEM-768 + RSA-2048", None),
        ("normal_mlkem768_mldsa65_cert", "Success", "ML-KEM-768 + ML-DSA-65", None)]
rows = []
for sc, oc, name, note in pick:
    r = B[(B.scenario == sc) & (B.outcome == oc)].sort_values("sessions").iloc[-1]
    rows.append(dict(scenario=sc, outcome=oc, label=name, total=int(r.total), sessions=int(r.sessions), ch=int(r.ch_record), rest=int(r.total - r.ch_record - 71),
                     note=note or f"{int(r.total):,} B (all {int(r.sessions):,})" if r.sessions == B[B.scenario == sc].sessions.sum() else note or f"{int(r.total):,} B ({int(r.sessions):,} sessions)"))
F = pd.DataFrame(rows); F.to_csv(os.path.join(OUT, "figure_frame_bytes.csv"), index=False)
fig, ax = plt.subplots(figsize=(3.5, 1.85))
for i, r in F.iterrows():
    y = len(F) - 1 - i
    ax.barh(y, r.ch, color=BLUE, height=0.6, edgecolor="white", lw=1); ax.barh(y, 71, left=r.ch, color=GREY, height=0.6, edgecolor="white", lw=0.5)
    if r.rest > 0: ax.barh(y, r.rest, left=r.ch + 71, color=AQUA if "ML-DSA" in r.label else "#8fb8e8", height=0.6, edgecolor="white", lw=1)
    ax.text(r.total + 300, y, r.note, va="center", fontsize=5.8, color=INK)
ax.set_yticks(range(len(F))); ax.set_yticklabels(F.label[::-1], fontsize=6.3)
ax.set_xlim(0, 30000); ax.set_xticks([0, 5000, 10000, 15000, 20000]); ax.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
ax.set_xlabel("Bytes per session (captured frames)"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.legend([Patch(color=BLUE), Patch(color=GREY), Patch(color="#8fb8e8"), Patch(color=AQUA)], ["ClientHello", "headers", "rest (RSA)", "rest (ML-DSA-65)"],
          loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=4, frameon=False, fontsize=5.4, handlelength=0.9, columnspacing=0.8)
fig.tight_layout(); save(fig, "fig3_frame_bytes")

# ---------- transfer scores vs thresholds (variant P): client-stack vectors
M = pd.read_csv(os.path.join(R, "testbed/results/hs1/TRANSFER_margins.csv")); M = M[M.variant == "P"]
C = pd.read_csv(os.path.join(R, "testbed/results/ch1/TRANSFER_clients_raw.csv")); C = C[C.variant == "P"]
g = M.groupby("model").agg(p99=("cic_normal_score_p99", "mean"), mim=("cic_mimicry_score_median", "mean"))
t = C.groupby(["model", "threshold"]).thr.mean().unstack()
cs = C.groupby("model").score_median.agg(["min", "max"]); ext = C[C.client != "tlsapp_X25519MLKEM768"].groupby("model").score_median.agg(["min", "max", "mean"])
own = C[C.client == "tlsapp_X25519MLKEM768"].groupby("model").score_median.mean()
g = g.join(t).join(ext.add_prefix("ext_")); g["own"] = own; g.to_csv(os.path.join(OUT, "figure_transfer_scores.csv"))
fig, ax = plt.subplots(figsize=(3.5, 1.9))
for i, m in enumerate(["LR", "RF", "XGB"]):
    r = g.loc[m]; y = 2 - i
    ax.add_patch(Rectangle((0, y - 0.18), r.p99, 0.36, fc="#e3e3de", ec="none"))
    ax.scatter(r.mim, y, marker="s", s=24, color="#8d8d86", zorder=3)
    ax.plot([r.ext_min, r.ext_max + 0.004], [y, y], color=AQUA, lw=3, solid_capstyle="round", zorder=4); ax.scatter(r.ext_mean, y, s=32, color=AQUA, edgecolor="white", zorder=5)
    ax.scatter(r.own, y, s=22, facecolor="white", edgecolor=AQUA, lw=1.2, zorder=5)
    ax.plot([r.valF1, r.valF1], [y - 0.3, y + 0.3], color=ORANGE, lw=1.4, zorder=6); ax.plot([r.fpr1, r.fpr1], [y - 0.3, y + 0.3], color=BLUE, lw=1.4, ls=(0, (2, 1)), zorder=6)
    ax.text(1.09, y, "valF1: " + ("flagged" if r.ext_mean >= r.valF1 else "not flagged") + "\nfpr1: " + ("flagged" if r.ext_mean >= r.fpr1 else "not flagged"),
            va="center", fontsize=5.8, color=INK)
ax.set_yticks(range(3)); ax.set_yticklabels(["XGBoost", "RF", "LR"], fontsize=6.5); ax.set_xlim(-0.02, 1.36); ax.set_ylim(-0.5, 2.5)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xlabel("Anomaly score (feature variant P)"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
h = [Rectangle((0, 0), 1, 1, fc="#e3e3de"), plt.Line2D([], [], marker="s", ls="none", color="#8d8d86"), plt.Line2D([], [], marker="o", ls="none", color=AQUA),
     plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=AQUA), plt.Line2D([], [], color=ORANGE), plt.Line2D([], [], color=BLUE, ls=(0, (2, 1)))]
ax.legend(h, ["PQC-OAV legitimate (to p99)", "PQC-OAV mimicry", "client stacks", "testbed client", "valF1 threshold", "fpr1 threshold"],
          loc="lower center", ncol=3, frameon=False, fontsize=5.4, handlelength=1.2, bbox_to_anchor=(0.45, 1.0))
fig.tight_layout(); save(fig, "fig5_transfer_scores")
print(F.to_string(index=False)); print(g.round(4).to_string())

# ======================================================================== loss, envelope and supplementary figures
CICR = os.path.join(R, "cic_audit", "results"); TB = os.path.join(R, "testbed", "results")
GREY2 = "#dcdcd6"
# ---------- Fig. 4: loss calibration, (a) sweeps hs1-hs3 pooled + hs4, (b) mixture region
L = pd.read_csv(os.path.join(TB, "hs_pooled3", "LOSS_sweep_pooled.csv")); L.to_csv(os.path.join(OUT, "figure4a_loss_sweep.csv"), index=False)
L4 = pd.read_csv(os.path.join(TB, "hs4", "LOSS_sweep.csv"))
FIT = pd.read_csv(os.path.join(TB, "hs_pooled3", "LOSS_rate_fit.csv")).set_index("indicator")
ci = pd.read_csv(os.path.join(CICR, "AUDIT_cic_loss_indicators.csv"), index_col=0).iloc[:, 0]
PR = pd.read_csv(os.path.join(TB, "hs_pooled3", "LOSS_mixture_profile.csv")); PR.to_csv(os.path.join(OUT, "figure4b_mixture.csv"), index=False)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
x = 100 * L.loss_p; lo, hi = 100 * FIT.loc["tail_p99", "lo"], 100 * FIT.loc["tail_p99", "hi"]
ax.axvspan(lo, hi, color="#e9eef7", zorder=0)
ax.plot(x, 100 * L.dropped, "--s", color=AQUA, lw=1.4, ms=3, label="≥1 packet dropped (iptables counters)")
ax.plot(x, 100 * L.tail_p99, "-o", color=BLUE, lw=1.8, ms=3, label="duration > legitimate p99")
ax.plot(x, 100 * L.over_200ms, "-^", color=ORANGE, lw=1.8, ms=3, label="duration > 200 ms")
x4 = 100 * L4.loss_p
ax.plot(x4, 100 * L4.dropped, "s", mfc="white", mec=AQUA, ms=3.5); ax.plot(x4, 100 * L4.tail_p99, "o", mfc="white", mec=BLUE, ms=3.5)
ax.plot(x4, 100 * L4.over_200ms, "^", mfc="white", mec=ORANGE, ms=3.5, label="open symbols: no relay (hs4)")
ax.axhline(100 * ci["handshake_tail_loss"], color=BLUE, lw=1, ls=":"); ax.axhline(100 * ci["over_200ms_loss"], color=ORANGE, lw=1, ls=":")
ax.text(0.02, 0.60, f"Dotted: PQC-OAV high loss, {100*ci['handshake_tail_loss']:.1f}% and {100*ci['over_200ms_loss']:.1f}%\nShaded: implied rate (tail), 95% interval {lo:.2f}–{hi:.2f}%",
        color=INK, fontsize=5.6, ha="left", va="top", transform=ax.transAxes)
ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 0.2, 0.5, 1, 2, 3, 5, 10]); ax.set_xticklabels(["0", "0.2", "0.5", "1", "2", "3", "5", "10"])
ax.set_xlim(-0.03, 10.6); ax.set_ylim(0, 102); ax.set_xlabel("Configured random drop per direction (%)"); ax.set_ylabel("Loss sessions flagged (%)")
ax.grid(axis="y", color="#eeeeee"); ax.legend(loc="upper left", frameon=False, fontsize=5.4); ax.set_title("(a) handshake-only sweeps", fontsize=7, loc="left")
ok = PR.dropna(subset=["pi_lo"])
bx.fill_between(100 * ok.p, ok.pi_lo, ok.pi_hi, color="#e9eef7", lw=0, label="95% likelihood region")
bx.plot(100 * PR.p, PR.pi_hat, color=BLUE, lw=1.6, label="maximum-likelihood share")
bx.set_xscale("log"); bx.set_xlim(0.1, 10); bx.set_xticks([0.1, 0.3, 1, 3, 10]); bx.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
bx.set_ylim(0, 1.03); bx.set_xlabel("Loss rate p of affected sessions (%)"); bx.set_ylabel("Share π of sessions affected")
bx.grid(color="#eeeeee"); bx.legend(loc="upper right", frameon=False, fontsize=5.6); bx.set_title("(b) mixture: share × rate", fontsize=7, loc="left")
fig.tight_layout(); save(fig, "fig4_loss")

# ---------- Fig. 6: operating envelope
F_LOOKALIKE = 0.20
E = pd.read_csv(os.path.join(CICR, "RS_envelope_raw.csv")); E = E[E.task == "A_full"]
F1 = E.groupby("target_fpr")[["locked_recall", "locked_fpr"]].mean().reset_index(); F1.to_csv(os.path.join(OUT, "figure6_operating_envelope.csv"), index=False)
ceil = pd.read_csv(os.path.join(CICR, "AUDIT_ceiling_per_split.csv")).ceiling.mean()
fig, ax = plt.subplots(figsize=(3.5, 2.3))
ax.plot([0, 100 * F_LOOKALIKE], [100 * ceil, 100], ls="--", color=GREY, lw=1.4, label="Chance line (look-alike normals flagged at random)")
ax.plot(100 * F1.locked_fpr, 100 * F1.locked_recall, "-o", color=BLUE, lw=2, ms=3, mec="white", label="Measured (validation-locked thresholds)")
last = F1.iloc[-1]
ax.annotate(f"{100*last.locked_recall:.1f}% at {100*last.locked_fpr:.1f}%", (100 * last.locked_fpr, 100 * last.locked_recall), xytext=(-8, 6), textcoords="offset points",
            ha="right", va="bottom", fontweight="bold", color=INK)
ax.text(1.2, 100 * ceil - 1.3, f"Mean observable share {100*ceil:.1f}% (ten splits)", color=MUTED, fontsize=6.5)
ax.set_xlabel("False-alarm rate on legitimate test traffic (%)"); ax.set_ylabel("Test recall (%)")
ax.set_xlim(-0.3, 20.6); ax.set_ylim(75, 100.8); ax.grid(axis="y", color="#e6e6e6"); ax.legend(loc="upper left", frameon=False, fontsize=6.5)
fig.tight_layout(); save(fig, "fig6_operating_envelope")

# ---------- Fig. S1: distinct byte totals
BV = pd.read_csv(os.path.join(CICR, "AUDIT_byte_values.csv"))
order = sorted(BV.scenario_id.unique(), key=lambda s: (not s.startswith("normal_"), s))
lab = {s: s.replace("normal_", "").replace("_cert", "").replace("_", " ") for s in order}
fig, ax = plt.subplots(figsize=(3.5, 3.89))
for i, s in enumerate(order[::-1]):
    v = BV[BV.scenario_id == s]; legit = s.startswith("normal_")
    ax.scatter(v.e2c_total_bytes, [i] * len(v), s=12 + 60 * (v.sessions / v.sessions.max()) ** 0.5, color=GREY if legit else BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.text(30000, i, f"{len(v)}", va="center", ha="left", fontsize=6, color=MUTED)
ax.axvline(10412, color=ORANGE, lw=1, ls=":", zorder=1)
ax.text(9800, len(order) - 0.2, "10,412 B: hybrid PKI = ML-KEM-768 + RSA-2048", color=INK, fontsize=6, ha="right", va="bottom")
ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[s] for s in order[::-1]], fontsize=6)
ax.set_xscale("log"); ax.set_xlim(200, 60000); ax.set_ylim(-0.7, len(order) + 0.6); ax.set_xlabel("Total bytes per session (log scale); dot area = sessions")
ax.text(30000, len(order) - 0.2, "n values", fontsize=6, color=MUTED, va="bottom", ha="left"); ax.axhline(len(order) - 10.5, color="#dddddd", lw=0.8)
ax.text(210, len(order) - 10.3, "legitimate families (grey)", fontsize=6, color=MUTED, va="bottom"); ax.text(210, len(order) - 10.7, "labelled anomalies (blue)", fontsize=6, color=MUTED, va="top")
ax.grid(axis="x", color="#eeeeee"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
fig.tight_layout(); save(fig, "figS1_byte_totals")

# ---------- Fig. S2: C2ST PQC-OAV vs testbed
IA = pd.read_csv(os.path.join(CICR, "IA_table.csv")).set_index("scenario")
tbf = os.path.join(TB, "run1", "TB_H1H2_c2st_unrounded.csv")
T = pd.read_csv(tbf if os.path.exists(tbf) else os.path.join(TB, "run1", "TB_H1H2_c2st.csv"))
T = T[(T.kem == "pooled") & (T.fs == "T1_full")].set_index(["scenario", "variant"])
rows = [("Hybrid PKI", IA.loc["anomaly_hybrid_pki", "auc_rf"], T.loc[("hybrid_pki", "all"), "auc_rf"], True),
        ("Packet loss, all sessions", IA.loc["net_high_loss_pqc", "auc_rf"], T.loc[("high_loss", "all"), "auc_rf"], True),
        (f"a packet was resent ({100*T.loc[('high_loss','realised_loss'),'n_attack']/T.loc[('high_loss','all'),'n_attack']:.0f}%)", None, T.loc[("high_loss", "realised_loss"), "auc_rf"], False),
        (f"nothing resent ({100*T.loc[('high_loss','no_realised_loss'),'n_attack']/T.loc[('high_loss','all'),'n_attack']:.0f}%)", None, T.loc[("high_loss", "no_realised_loss"), "auc_rf"], False)]
fig, ax = plt.subplots(figsize=(3.5, 1.87))
for i, (lab_, c, t_, main) in enumerate(rows):
    y = len(rows) - 1 - i
    if c is not None:
        ax.plot([c, t_], [y, y], color=GREY2, lw=5, solid_capstyle="round", zorder=1)
        ax.scatter([c], [y], s=30, color=GREY, zorder=2); ax.annotate(f"{c:.2f}", (c, y), xytext=(4, -12), textcoords="offset points", color=MUTED)
    ax.scatter([t_], [y], s=30, color=BLUE, zorder=3); ax.annotate(f"{t_:.2f}", (t_, y), xytext=(8, -3), textcoords="offset points", fontweight="bold", color=INK)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r_[0] for r_ in rows][::-1])
for tl, r_ in zip(ax.get_yticklabels(), rows[::-1]):
    tl.set_fontweight("bold" if r_[3] else "normal"); tl.set_color("#555555" if r_[3] else MUTED)
ax.axvline(0.5, color="#888888", lw=1.2); ax.text(0.501, len(rows) - 0.55, "chance", color=MUTED, fontsize=6.5)
ax.axvline(0.9, color="#888888", lw=1.2, ls="--"); ax.text(0.898, len(rows) - 0.55, "pre-specified bar 0.90", color=MUTED, fontsize=6.5, ha="right")
ax.set_xlim(0.48, 1.06); ax.set_ylim(-0.5, len(rows) - 0.3); ax.grid(axis="x", color="#e6e6e6"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Two-sample test ROC-AUC (random forest, all features)")
ax.scatter([], [], color=GREY, label="PQC-OAV (its 32 features)"); ax.scatter([], [], color=BLUE, label="Testbed run 1 (its 23 features)")
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, fontsize=6.2)
fig.tight_layout(); save(fig, "figS2_c2st_pqcoav_vs_testbed")

# ---------- Fig. S3: planned H3 comparison
H = [pd.read_csv(os.path.join(TB, r, "TB_holdouts.csv")) for r in ["run1", "run2"]]
G2 = pd.read_csv(os.path.join(CICR, "TABLE_G2_kem_cic.csv"))
fsmap = {"T1_full": "S1_full", "T3_traffic_behaviour": "S3_traffic_behaviour"}; rows = []
for kem in ["mlkem1024", "mlkem768", "x25519", "x25519mlkem768"]:
    for fs in ["T1_full", "T3_traffic_behaviour"]:
        for thr in ["fpr1", "valF1"]:
            v = [h[(h.exp == "H3_kem_out") & (h.group == kem) & (h.fs == fs) & (h.threshold == thr)].held_flag_rate_mean.mean() for h in H]
            c = G2[(G2.group == kem) & (G2.fs == fsmap[fs]) & (G2.threshold == thr)].held_rate
            rows.append(dict(kem=kem, set=fs[:2], threshold=thr, run1=v[0], run2=v[1], cic=float(c.iloc[0]) if len(c) else np.nan))
F5 = pd.DataFrame(rows); F5.to_csv(os.path.join(OUT, "figureS3_h3_comparison.csv"), index=False)
kname = {"mlkem1024": "ML-KEM-1024", "mlkem768": "ML-KEM-768", "x25519": "X25519", "x25519mlkem768": "X25519MLKEM768"}
fig, ax = plt.subplots(figsize=(3.5, 3.31))
for i, r_ in enumerate(F5.itertuples()):
    y = len(F5) - 1 - i; vals = [v for v in [r_.run1, r_.run2, r_.cic] if v == v]
    ax.plot([100 * min(vals), 100 * max(vals)], [y, y], color="#e3e3de", lw=4, solid_capstyle="round", zorder=1)
    if r_.cic == r_.cic: ax.scatter(100 * r_.cic, y, marker="D", s=30, color=ORANGE, zorder=5, edgecolor="white", linewidth=0.6)
    ax.scatter(100 * r_.run1, y, s=22, color=BLUE, zorder=4, edgecolor="white", linewidth=0.6); ax.scatter(100 * r_.run2, y, s=22, facecolor="white", edgecolor=BLUE, linewidth=1.4, zorder=4)
    if r_.cic == r_.cic and r_.run1 < r_.cic: ax.text(103, y, "lower", fontsize=5.5, color=INK, va="center")
ax.set_yticks(range(len(F5))); ax.set_yticklabels([f"{kname[r_.kem]}  {r_.set}  {r_.threshold}" for r_ in F5.itertuples()][::-1], fontsize=6)
for k in range(1, 4): ax.axhline(len(F5) - 4 * k - 0.5, color="#dddddd", lw=0.8)
ax.set_xlim(-2, 112); ax.set_xlabel("Held-out legitimate sessions flagged (%), mean of three models")
ax.scatter([], [], s=22, color=BLUE, label="testbed run 1"); ax.scatter([], [], s=22, facecolor="white", edgecolor=BLUE, linewidth=1.4, label="testbed run 2")
ax.scatter([], [], marker="D", s=34, color=ORANGE, label="PQC-OAV D_corr (S1 / S3)")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=6)
ax.grid(axis="x", color="#eeeeee"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
fig.tight_layout(); save(fig, "figS3_h3_comparison")
