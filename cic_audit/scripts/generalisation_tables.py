"""Manuscript numbers derived from the generalisation tests.
Usage: python generalisation_tables.py RESULTS_DIR
Reads GV_summary.csv, GV_S5_summary.csv and RS_summary.csv from RESULTS_DIR and writes TABLE_G1_false_alarms.csv,
TABLE_generalisation.csv, TABLE_G2_kem_cic.csv and TABLE_G3_unseen_attacks.csv there.
Held-out rates are pooled over the three split seeds for each model, then averaged over the three models."""
import os, sys
import pandas as pd

R = sys.argv[1]
G = pd.concat([pd.read_csv(os.path.join(R, "GV_summary.csv")), pd.read_csv(os.path.join(R, "GV_S5_summary.csv"))])
RS = pd.read_csv(os.path.join(R, "RS_summary.csv"))
G["held_rate"] = G.held_flagged / G.held_n  # exact rate from counts (the stored held_rate is rounded to 4 dp)
pct = lambda x: round(100 * x, 1)

# Table 7: G1, S1, valF1, mean of three models, plus the per-model D_corr values quoted in the text
fam = ["normal_mlkem768_rsa_cert", "normal_mlkem768_mldsa65_cert", "normal_X25519_rsa_cert", "normal_X25519_ecdsa_p256_cert"]
g1 = G[(G.exp == "G1_normal_scenario") & (G.fs == "S1_full") & (G.threshold == "valF1") & G.group.isin(fam)]
T7 = g1.pivot_table(index="group", columns=["data", "model"], values="held_rate")
out7 = pd.DataFrame({"D_all_mean": T7["D_all"].mean(axis=1), "D_corr_mean": T7["D_corr"].mean(axis=1),
                     **{f"D_corr_{m}": T7[("D_corr", m)] for m in ["RF", "XGB", "LR"]}}).loc[fam]
out7.to_csv(os.path.join(R, "TABLE_G1_false_alarms.csv")); print("Table 7 (%)\n", (100 * out7).round(1).to_string())

# Table 9: known-attack recall (ten splits), unseen-attack recall (G3, unweighted over nine types), unseen-family false alarms (G2, nine holdouts)
rows = []
for fs, thr in [("S1_full", "valF1"), ("S1_full", "fpr1"), ("S3_traffic_behaviour", "valF1"), ("S4_timing_entropy", "valF1"),
                ("S5_crypto_reduced_legacy", "valF1"), ("S5_crypto_reduced_legacy", "fpr1")]:
    k = RS[(RS.data == "D_corr") & (RS.task == "A_full") & (RS.fs == fs) & (RS.threshold == thr)].recall_mean.mean()
    sub = G[(G.data == "D_corr") & (G.fs == fs) & (G.threshold == thr)]
    g3 = sub[sub.exp == "G3_attack"].groupby("group").held_rate.mean().mean()
    g2 = sub[sub.exp.isin(["G2_kem", "G2_cert"])].groupby("group").held_rate.mean().mean()
    rows.append(dict(fs=fs, threshold=thr, known_recall=k, unseen_recall=g3, unseen_family_false_alarms=g2))
T9 = pd.DataFrame(rows); T9.to_csv(os.path.join(R, "TABLE_generalisation.csv"), index=False)
# Appendix E: the same quantities per model
pm = []
for fs, thr in [("S1_full", "valF1"), ("S1_full", "fpr1"), ("S3_traffic_behaviour", "valF1"), ("S4_timing_entropy", "valF1"),
                ("S5_crypto_reduced_legacy", "valF1"), ("S5_crypto_reduced_legacy", "fpr1")]:
    for m in ["LR", "RF", "XGB"]:
        k = RS[(RS.data == "D_corr") & (RS.task == "A_full") & (RS.fs == fs) & (RS.threshold == thr) & (RS.model == m)].recall_mean.iloc[0]
        sub = G[(G.data == "D_corr") & (G.fs == fs) & (G.threshold == thr) & (G.model == m)]
        pm.append(dict(fs=fs, threshold=thr, model=m, known_recall=k, unseen_recall=sub[sub.exp == "G3_attack"].held_rate.mean(),
                       unseen_family_false_alarms=sub[sub.exp.isin(["G2_kem", "G2_cert"])].held_rate.mean()))
pd.DataFrame(pm).to_csv(os.path.join(R, "TABLE_generalisation_per_model.csv"), index=False)
print("Table 9 (%)\n", T9.assign(**{c: pct(T9[c]) for c in ["known_recall", "unseen_recall", "unseen_family_false_alarms"]}).to_string(index=False))

# Table 12 CIC column and Section 5.3 G2 text: G2_kem, D_corr, S1/S3, both thresholds, mean of three models
g2 = G[(G.exp == "G2_kem") & (G.data == "D_corr") & G.fs.isin(["S1_full", "S3_traffic_behaviour"])]
T12 = g2.groupby(["group", "fs", "threshold"]).held_rate.mean().reset_index(); T12.to_csv(os.path.join(R, "TABLE_G2_kem_cic.csv"), index=False)
print("G2 key-exchange holdouts, D_corr (%)\n", T12.assign(held_rate=pct(T12.held_rate)).to_string(index=False))

# Section 5.3 G3 text and the ECDSA P-256 exception (S5)
g3 = G[(G.exp == "G3_attack") & (G.data == "D_corr") & (G.fs == "S1_full")]
T3 = g3.pivot_table(index="group", columns=["threshold", "model"], values=["held_rate", "auc"])
T3.to_csv(os.path.join(R, "TABLE_G3_unseen_attacks.csv"))
s = g3.groupby(["group", "threshold"]).agg(recall=("held_rate", "mean"), auc=("auc", "mean")).unstack()
print("G3 unseen attacks, S1, mean of models\n", s.round(3).to_string())
p256 = G[(G.group == "ecdsa_p256") & (G.exp == "G2_cert") & (G.data == "D_corr") & (G.fs == "S5_crypto_reduced_legacy")]
print("ECDSA P-256 held out, S5 (%):", p256.groupby("threshold").held_rate.mean().mul(100).round(1).to_dict())
