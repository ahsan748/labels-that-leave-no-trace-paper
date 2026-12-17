"""Testbed loss indicators and the payload-drop mechanism estimate.
Usage: python audit_loss.py RUN_DIR [--out=DIR] [--mechanism | --from-csv --mech=AUDIT_loss_mechanism_<run>.csv]
  --mechanism needs tshark and RUN_DIR/capture.pcap; --from-csv recomputes the estimate from the released per-session counts.
  Writes AUDIT_loss_indicators_<run>.csv (and AUDIT_loss_mechanism_<run>.csv with --mechanism) to --out (default RUN_DIR).
Indicators (all post hoc; 99th percentiles of legitimate sessions with the same key exchange x certificate):
  handshake_tail : hs_ms > p99            (closest analogue of CIC's handshake-only flows)
  full_session   : duration_ms > p99
  composite      : retrans > 0 or gap_max_ms > p99 of all legitimate sessions"""
import subprocess, sys
import numpy as np, pandas as pd

run = sys.argv[1]; d = pd.read_csv(f"{run}/features.csv"); n = d[d.label == 0]; L = d[d.scenario == "high_loss"].copy()
def tail(col, D):
    q = n.groupby(["kem", "cert"])[col].quantile(.99)
    return np.array([getattr(r, col) > q[(r.kem, r.cert)] for r in D.itertuples()])
g99 = n.gap_max_ms.quantile(.99)
res = {"handshake_tail_loss": tail("hs_ms", L).mean(), "handshake_tail_legit": tail("hs_ms", n).mean(),
       "full_session_loss": tail("duration_ms", L).mean(), "full_session_legit": tail("duration_ms", n).mean(),
       "composite_loss": ((L.retrans > 0) | (L.gap_max_ms > g99)).mean(), "retrans_loss": (L.retrans > 0).mean(),
       "retrans_legit": (n.retrans > 0).mean()}
import os
tag = os.path.basename(os.path.normpath(run)); outdir = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), run)
if "--mechanism" in sys.argv:
    # per-session payload-packet counts from the capture; written to AUDIT_loss_mechanism_<run>.csv so the estimate
    # can be recomputed without the capture (--from-csv)
    txt = subprocess.run(["tshark", "-r", f"{run}/capture.pcap", "-T", "fields", "-E", "separator=,", "-e", "frame.time_epoch",
                          "-e", "tcp.srcport", "-e", "tcp.dstport", "-e", "tcp.len", "-e", "tcp.analysis.retransmission"],
                         capture_output=True, text=True, check=True).stdout
    from io import StringIO
    P = pd.read_csv(StringIO(txt), names=["t", "sp", "dp", "len", "rtx"]); P["cport"] = np.where(P.dp == 4433, P.sp, P.dp)
    q = n.groupby(["kem", "cert"]).duration_ms.quantile(.99); rows = []
    for r in L.itertuples():
        s = P[(P.cport == r.cli_sport) & (P.t >= r.t_start - .5) & (P.t <= r.t_end + .5)]; fresh = (s.len > 0) & s.rtx.isna()
        c2s = int((fresh & (s.dp == 4433)).sum()); s2c = int((fresh & (s.sp == 4433)).sum())
        rows.append(dict(sid=r.sid, kem=r.kem, cert=r.cert, retrans=r.retrans, gap_max_ms=r.gap_max_ms, duration_ms=r.duration_ms,
                         dur_flag=bool(r.duration_ms > q[(r.kem, r.cert)]), evidence=bool(r.retrans > 0 or r.gap_max_ms > g99),
                         c2s_pay=c2s, s2c_pay=s2c, ack=int((s.len == 0).sum()), p_no_payload_drop=0.9 ** (c2s + s2c)))
    M = pd.DataFrame(rows); M.to_csv(f"{outdir}/AUDIT_loss_mechanism_{tag}.csv", index=False)
    res["predicted_no_payload_drop"] = float(M.p_no_payload_drop.mean())
elif "--from-csv" in sys.argv:
    M = pd.read_csv(next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--mech=")))
    res["predicted_no_payload_drop"] = float((0.9 ** (M.c2s_pay + M.s2c_pay)).mean())
S = pd.Series(res); S.to_csv(f"{outdir}/AUDIT_loss_indicators_{tag}.csv", header=["value"]); print(S.round(4).to_string())
