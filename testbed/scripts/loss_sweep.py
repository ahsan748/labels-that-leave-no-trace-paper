"""Loss-rate sweep on handshake-only flows (exploratory). Usage: python loss_sweep.py RUN_DIR [CIC_LOSS_INDICATORS_CSV] [OUT_DIR=RUN_DIR]
Indicators, all on the client-side capture, against the same family's legitimate handshake-only sessions
(ML-KEM-768 + ML-DSA-65, no impairment):
  tail_p99   flow duration > 99th percentile of legitimate (CIC analogue: e6b_flow_duration_ms > look-alike p99)
  over_200ms flow duration > 200 ms (timeout-scale recovery on a sub-millisecond link)
  retrans    at least one retransmission seen by the client
  dropped    at least one packet dropped by the iptables rules during the session (realised loss, from rule counters)
Writes OUT_DIR/LOSS_sweep.csv; if CIC indicators are given, also the loss rates at which the testbed curve crosses
CIC's values (linear interpolation between measured rates)."""
import os, sys
import numpy as np, pandas as pd
run = sys.argv[1]
d = pd.read_csv(f"{run}/features.csv")  # extract.py carries the per-session drop counters (drops_in, drops_out) from sessions.jsonl
base = d[(d.label == 0) & (d.kem == "mlkem768") & (d.cert == "mldsa65")]
q99 = base.duration_ms.quantile(.99)
def ind(x):
    return dict(n=len(x), tail_p99=(x.duration_ms > q99).mean(), over_200ms=(x.duration_ms > 200).mean(), retrans=(x.retrans > 0).mean(),
                dropped=((x.drops_in + x.drops_out) > 0).mean(), drops_mean=(x.drops_in + x.drops_out).mean(),
                success=(x.cli_outcome == "Success").mean(), duration_median_ms=x.duration_ms.median(), pkts_median=x.n_pkts.median())
rows = [dict(loss_p=0.0, **ind(base))] + [dict(loss_p=p, **ind(g)) for p, g in d[d.scenario == "high_loss"].groupby("loss_p")]
out = sys.argv[3] if len(sys.argv) > 3 else run
S = pd.DataFrame(rows); S["legit_p99_ms"] = q99; S.to_csv(f"{out}/LOSS_sweep.csv", index=False)
pd.set_option("display.width", 200); print(S.round(4).to_string(index=False))
if len(sys.argv) > 2:
    c = pd.read_csv(sys.argv[2], index_col=0).iloc[:, 0]
    for k, cv in [("tail_p99", c["handshake_tail_loss"] - c["handshake_tail_twin"] + S.tail_p99.iloc[0]), ("over_200ms", c["over_200ms_loss"])]:
        x, y = S.loss_p.to_numpy(), S[k].to_numpy()
        i = np.searchsorted(y, cv)
        est = np.nan if i == 0 or i >= len(y) else x[i - 1] + (cv - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
        print(f"CIC {k} = {cv:.4f} -> testbed loss rate ~{100*est:.2f}% (between {100*x[max(i-1,0)]:g}% and {100*x[min(i,len(x)-1)]:g}%)")
