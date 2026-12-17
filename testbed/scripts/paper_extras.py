"""Small derived numbers quoted in the paper that no other script writes.
Usage (from the repository root): python testbed/scripts/paper_extras.py [CIC_FEATURES CIC_MANIFEST]
Writes testbed/results/PAPER_extras.csv."""
import os, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = os.path.join(R, "testbed")
rows = []
for r in ["run1", "run2"]:
    d = pd.read_csv(f"{T}/data/{r}/features.csv"); L = d[d.scenario == "high_loss"]; n = d[d.label == 0]
    rows += [(f"{r}: loss sessions with handshake > 200 ms", (L.hs_ms > 200).mean()), (f"{r}: legitimate with handshake > 200 ms", (n.hs_ms > 200).mean())]
    sf = d[(d.label == 0) & (d.kem == "mlkem768")].groupby("cert").srv_flight_bytes.median()
    if r == "run1":
        h = d[(d.scenario == "hybrid_pki") & (d.kem == "mlkem768")].srv_flight_bytes.median()
        rows += [("run1: ML-KEM-768 server first flight, RSA-2048 (B)", sf["rsa"]), ("run1: ... mixed chain (B)", h), ("run1: ... ML-DSA-65 (B)", sf["mldsa65"])]
m = pd.read_csv(f"{T}/results/run1/AUDIT_loss_mechanism_run1.csv")
rows += [("run1: mean payload packets per loss session", (m.c2s_pay + m.s2c_pay).mean()), ("run1: predicted share with no payload drop", m.p_no_payload_drop.mean()),
         ("run1: loss sessions without evidence", 1 - m.evidence.mean())]
h = pd.read_csv(f"{T}/data/hs1/features.csv"); L = h[h.scenario == "high_loss"]
b = h[(h.label == 0) & (h.kem == "mlkem768") & (h.cert == "mldsa65")]; q = b.duration_ms.quantile(.99)
dr = (L.drops_in + L.drops_out) > 0
rows += [("hs1: loss sessions with >=1 drop", int(dr.sum())), ("hs1: ... of which duration > legitimate p99", int((dr & (L.duration_ms > q)).sum())),
         ("hs1: legitimate p99 duration (ms)", q)]
tot_d = tot_t = 0
for r in ["hs1", "hs2"]:
    g = pd.read_csv(f"{T}/data/{r}/features.csv"); Lg = g[g.scenario == "high_loss"]
    bg = g[(g.label == 0) & (g.kem == "mlkem768") & (g.cert == "mldsa65")]; qg = bg.duration_ms.quantile(.99)
    dg = (Lg.drops_in + Lg.drops_out) > 0; tot_d += int(dg.sum()); tot_t += int((dg & (Lg.duration_ms > qg)).sum())
    rows.append((f"{r}: legitimate p99 duration, ML-KEM-768 + ML-DSA-65 (ms)", qg))
rows += [("hs1+hs2: loss sessions with >=1 drop", tot_d), ("hs1+hs2: ... of which duration > own-run legitimate p99", tot_t)]
lg = h[h.label == 0]
rows += [(f"hs1: median duration {k}+{c} (ms)", g.duration_ms.median()) for (k, c), g in lg[lg.kem == "x25519"].groupby(["kem", "cert"])]
rows += [(f"hs1: ClientHello length {k} (B)", g.ch_len.median()) for k, g in lg.groupby("kem")]
if len(sys.argv) > 2:
    sys.path.insert(0, os.path.join(R, "cic_audit", "scripts")); from common import load
    c = load(sys.argv[1], sys.argv[2]); p = c[c.scenario_id == "normal_X25519_ecdsa_p256_cert"]
    rows += [("CIC: Spearman run_idx vs flow duration, X25519 + ECDSA P-256", p[["run_idx", "e6b_flow_duration_ms"]].corr("spearman").iloc[0, 1])]
    rows += [(f"CIC: client record length {k} (B)", g.e2_client_record_len.median()) for k, g in c[c.label == 0].groupby("kem")]
E = pd.DataFrame(rows, columns=["quantity", "value"]); E.to_csv(f"{T}/results/PAPER_extras.csv", index=False); print(E.to_string(index=False))
