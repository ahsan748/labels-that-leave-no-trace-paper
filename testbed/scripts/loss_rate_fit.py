"""Implied effective loss rate for CIC's high-loss evidence (exploratory).
Usage: python loss_rate_fit.py CIC_LOSS_INDICATORS_CSV OUT_DIR RUN_DIR [RUN_DIR ...]   (handshake-only runs, e.g. hs1 hs2)
For each run, the duration tail uses that run's own legitimate ML-KEM-768 + ML-DSA-65 99th percentile; counts are then pooled
over runs per configured rate. A monotone (isotonic) curve of share-flagged against rate is fitted and inverted at CIC's
observed share. The 95% interval comes from 2,000 bootstrap resamples of testbed sessions within each rate and a binomial
resample of CIC's 500 sessions. Writes OUT_DIR/LOSS_sweep_pooled.csv and OUT_DIR/LOSS_rate_fit.csv."""
import os, sys
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

cic_csv, out, runs = sys.argv[1], sys.argv[2], sys.argv[3:]; os.makedirs(out, exist_ok=True)
parts = []
for r in runs:
    d = pd.read_csv(f"{r}/features.csv")
    b = d[(d.label == 0) & (d.kem == "mlkem768") & (d.cert == "mldsa65")]; q = b.duration_ms.quantile(.99)
    x = pd.concat([b.assign(loss_p=0.0), d[d.scenario == "high_loss"]])
    parts.append(pd.DataFrame(dict(run=os.path.basename(os.path.normpath(r)), loss_p=x.loss_p.values,
                                   tail_p99=(x.duration_ms > q).values, over_200ms=(x.duration_ms > 200).values, retrans=(x.retrans > 0).values,
                                   dropped=((x.drops_in + x.drops_out) > 0).values)))
A = pd.concat(parts, ignore_index=True)
P = A.groupby("loss_p").agg(n=("run", "size"), dropped=("dropped", "mean"), retrans=("retrans", "mean"), tail_p99=("tail_p99", "mean"), over_200ms=("over_200ms", "mean")).reset_index()
L = A[A.loss_p > 0]; P.attrs = {}
print("loss sessions with >=1 drop:", int(L.dropped.sum()), "of which duration tail:", int((L.dropped & L.tail_p99).sum()))
P.to_csv(os.path.join(out, "LOSS_sweep_pooled.csv"), index=False)
pd.set_option("display.width", 200); print(P.round(4).to_string(index=False))

c = pd.read_csv(cic_csv, index_col=0).iloc[:, 0]
CIC = {"tail_p99": c["handshake_tail_loss"], "over_200ms": c["over_200ms_loss"]}
rates = np.sort(A.loss_p.unique()); grid = np.linspace(0, rates.max(), 20001)

def implied(df, k, target):
    sh = df.groupby("loss_p")[k].mean().reindex(rates).to_numpy(); w = df.groupby("loss_p").size().reindex(rates).to_numpy()
    f = np.interp(grid, rates, IsotonicRegression(increasing=True).fit(rates, sh, sample_weight=w).predict(rates))
    hit = np.nonzero(f >= target)[0]
    return grid[hit[0]] if len(hit) else np.nan

rng = np.random.RandomState(0); rows = []
groups = {p: g for p, g in A.groupby("loss_p")}
for k, target in CIC.items():
    est = implied(A, k, target); boot = []
    for _ in range(2000):
        bs = pd.concat([g.iloc[rng.randint(0, len(g), len(g))] for g in groups.values()])
        t = rng.binomial(500, target) / 500
        boot.append(implied(bs, k, t))
    boot = np.array(boot); boot = boot[~np.isnan(boot)]
    rows.append(dict(indicator=k, cic_share=target, implied_rate=est, lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), n_boot=len(boot)))
F = pd.DataFrame(rows); F.to_csv(os.path.join(out, "LOSS_rate_fit.csv"), index=False); print(F.round(4).to_string(index=False))
