"""Data-quality checks on a testbed run (no models). Usage: python3 sanity.py RUN_DIR"""
import sys
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
run = sys.argv[1]; d = pd.read_csv(f"{run}/features.csv")
GN = {29: "x25519", 513: "mlkem768", 514: "mlkem1024", 4588: "x25519mlkem768"}
d["neg"] = d.sh_group.map(GN).fillna("none"); d["off"] = d.ch_group.map(GN).fillna("?")
print("sessions", len(d), "| unmatched", d.cport.isna().sum(), "| port reuse", d.cli_sport.duplicated().sum())
print("\n== counts, outcome, negotiated group ==")
print(d.groupby(["scenario", "kem"]).agg(n=("sid", "size"), success=("cli_outcome", lambda s: (s == "Success").mean()),
      offered=("off", lambda s: ",".join(sorted(set(s)))), negotiated=("neg", lambda s: ",".join(sorted(set(s)))),
      hrr=("n_client_hello", lambda s: (s > 1).mean())).round(3).to_string())
ok = d[d.label == 0]
bad = ok[(ok.off != ok.kem) | (ok.neg != ok.kem) | (ok.cli_outcome != "Success")]
print("\nnormal sessions not as intended:", len(bad))
print("\n== realised impairment ==")
for s in ["high_loss", "high_latency", "high_jitter", "data_exfil", "hybrid_pki", "downgrade_hrr"]:
    a = d[d.scenario == s]
    print(f"{s:14s} retrans>=1 {np.mean(a.retrans > 0):.2f} | hs_ms med {a.hs_ms.median():7.1f} | gap_cv med {a.gap_cv.median():.2f} | "
          f"c2s med {a.c2s_bytes.median():9.0f} | srv_flight med {a.srv_flight_bytes.median():7.0f}")
n = d[d.label == 0]
print(f"{'normals':14s} retrans>=1 {np.mean(n.retrans > 0):.3f} | hs_ms med {n.hs_ms.median():7.1f} | gap_cv med {n.gap_cv.median():.2f} | "
      f"c2s med {n.c2s_bytes.median():9.0f}")
print("\n== server flight bytes by certificate (successful sessions, no HRR) ==")
s = d[(d.cli_outcome == "Success") & (d.n_client_hello == 1)]
print(s.groupby(["cert", "kem"]).srv_flight_bytes.agg(["median", "min", "max"]).unstack("kem").astype("Int64").to_string())
print("\n== time order: is scenario confounded with capture time? ==")
d["t_bin"] = pd.qcut(d.t_start, 10, labels=False)
ct = pd.crosstab(d.t_bin, d.label, normalize="index").round(3); print(ct.T.to_string())
print("\n== behaviour distribution equal across scenarios (number of rounds) ==")
d["rounds_n"] = d["rounds"].str.count(",") + 1
print(d.groupby("scenario").rounds_n.mean().round(2).to_string())
