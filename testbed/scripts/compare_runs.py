"""Side-by-side of the key pre-specified quantities for two testbed runs. Usage: compare_runs.py RUN1 OUT1 RUN2 OUT2"""
import os, sys
import numpy as np, pandas as pd

def key(run, out):
    d = pd.read_csv(f"{run}/features.csv"); n = d[d.label == 0]; L = d[d.scenario == "high_loss"]
    p99 = n.gap_max_ms.quantile(.99); ev = (L.retrans > 0) | (L.gap_max_ms > p99)
    T = pd.read_csv(f"{out}/TB_H1H2_c2st_unrounded.csv" if os.path.exists(f"{out}/TB_H1H2_c2st_unrounded.csv") else f"{out}/TB_H1H2_c2st.csv"); t1 = T[(T.fs == "T1_full") & (T.kem == "pooled")]
    g = lambda s, v, c: float(t1[(t1.scenario == s) & (t1.variant == v)][c].iloc[0])
    hy = T[(T.scenario == "hybrid_pki") & (T.fs == "T1_full") & (T.kem != "pooled")]
    H4 = pd.read_csv(f"{out}/TB_H4_cic_rule.csv").set_index("kem")["mean"]
    S = pd.read_csv(f"{out}/TB_H5_summary.csv"); x = S[(S.fs == "T1_full") & (S.model == "XGB") & (S.threshold == "valF1")].iloc[0]
    sc = pd.read_csv(f"{out}/TB_H5_scenario.csv"); sx = sc[(sc.fs == "T1_full") & (sc.model == "XGB") & (sc.threshold == "valF1")].set_index("scenario")["mean"]
    H = pd.read_csv(f"{out}/TB_holdouts.csv")
    h3 = H[(H.exp == "H3_kem_out") & (H.fs == "T1_full") & (H.threshold == "fpr1")].groupby("group").held_flag_rate_mean.mean()
    h3t4 = H[(H.exp == "H3_kem_out") & (H.fs == "T4_timing_transport") & (H.threshold == "fpr1")].groupby("group").held_flag_rate_mean.mean()
    ao = H[(H.exp == "H5_attack_out") & (H.fs == "T3_traffic_behaviour") & (H.threshold == "fpr1")].groupby("group").held_flag_rate_mean.mean()
    X = pd.read_csv(f"{out}/TBX_H3b_kem_all_out.csv"); xb = X[X.threshold == "fpr1"].groupby(["fs", "kem"]).held_normal_fpr_mean.mean()
    r = {
        "H1 hybrid PKI C2ST RF (min over KEMs)": hy.auc_rf.min(), "H1 hybrid PKI C2ST LR pooled": g("hybrid_pki", "all", "auc_lr"),
        "H2 loss, all, RF": g("high_loss", "all", "auc_rf"), "H2a loss, retransmission, RF": g("high_loss", "realised_loss", "auc_rf"),
        "H2b loss, no retransmission, RF": g("high_loss", "no_realised_loss", "auc_rf"),
        "loss sessions with retransmission": (L.retrans > 0).mean(), "loss sessions with no evidence": (~ev).mean(),
        "H4 X25519MLKEM768 normals flagged": H4.get("x25519mlkem768"), "H4 other normals flagged": H4.drop("x25519mlkem768").max(),
        "H5 XGB T1 recall": x.recall_mean, "H5 XGB T1 precision": x.precision_mean, "H5 XGB T1 FPR": x.fpr_mean,
        "H5 XGB T4 recall": S[(S.fs == "T4_timing_transport") & (S.model == "XGB") & (S.threshold == "valF1")].recall_mean.iloc[0],
        "H5 loss recall": sx["high_loss"], "H5 jitter recall": sx["high_jitter"],
    }
    for k in ["mlkem1024", "mlkem768", "x25519", "x25519mlkem768"]:
        r[f"H3 {k} held normals flagged T1 fpr1"] = h3[k]; r[f"H3 {k} T4 fpr1"] = h3t4[k]
        r[f"H3b {k} T1 fpr1"] = xb[("T1_full", k)]; r[f"H3b {k} T4 fpr1"] = xb[("T4_timing_transport", k)]
    for k, v in ao.items(): r[f"attack-out {k} T3 fpr1"] = v
    return pd.Series(r)

a = key(sys.argv[1], sys.argv[2]); b = key(sys.argv[3], sys.argv[4])
D = pd.DataFrame({"run1": a, "run2": b}); D["diff"] = D.run2 - D.run1
pd.set_option("display.width", 200); print(D.round(3).to_string())
D.round(4).to_csv(f"{sys.argv[4]}/REPLICATION_compare.csv")
