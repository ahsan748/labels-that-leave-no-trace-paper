"""Two-parameter mixture model for CIC's high-loss evidence (post hoc).

Model: a fraction pi of CIC's 500 net_high_loss_pqc sessions experienced random loss at rate p on a path the capture
observes; the other 1 - pi experienced none. Each session falls into one of three duration categories:
  A  flow duration > 200 ms
  B  above the legitimate 99th percentile but <= 200 ms
  N  neither
The category probabilities q_k(p) come from the pooled handshake-only testbed runs (isotonic fits of the two cumulative
indicators against the drop rate, linear interpolation between measured rates); the mixture predicts
P_k = pi * q_k(p) + (1 - pi) * q_k(0). We compute the multinomial log-likelihood of CIC's counts on a grid of
(p, pi), with p restricted to the measured range (no extrapolation above the highest testbed rate), and report the
maximum-likelihood point and the 95% likelihood-ratio region (deviance <= chi2_2(0.95) = 5.99). The region is conditional
on the testbed curves; their sampling error is not propagated.

Usage: python loss_mixture.py CIC_LOSS_INDICATORS_CSV OUT_DIR RUN_DIR [RUN_DIR ...]
Writes OUT_DIR/LOSS_mixture_profile.csv (profile over p) and OUT_DIR/LOSS_mixture_summary.csv."""
import os, sys
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

cic_csv, out, runs = sys.argv[1], sys.argv[2], sys.argv[3:]; os.makedirs(out, exist_ok=True)
parts = []
for r in runs:
    d = pd.read_csv(f"{r}/features.csv")
    b = d[(d.label == 0) & (d.kem == "mlkem768") & (d.cert == "mldsa65")]; q = b.duration_ms.quantile(.99)
    x = pd.concat([b.assign(loss_p=0.0), d[d.scenario == "high_loss"]])
    parts.append(pd.DataFrame(dict(loss_p=x.loss_p.values, tail=(x.duration_ms > q).values, over=(x.duration_ms > 200).values)))
A = pd.concat(parts, ignore_index=True)
rates = np.sort(A.loss_p.unique()); w = A.groupby("loss_p").size().reindex(rates).to_numpy()
iso = lambda k: IsotonicRegression(increasing=True).fit(rates, A.groupby("loss_p")[k].mean().reindex(rates).to_numpy(), sample_weight=w).predict(rates)
tail_f, over_f = iso("tail"), iso("over")

def q(p):
    t, o = np.interp(p, rates, tail_f), np.interp(p, rates, over_f); o = np.minimum(o, t)
    return np.stack([o, t - o, 1 - t], axis=-1)  # A, B, N

c = pd.read_csv(cic_csv, index_col=0).iloc[:, 0]; n = 500
kA = round(n * c["over_200ms_loss"]); kT = round(n * c["handshake_tail_loss"]); k = np.array([kA, kT - kA, n - kT])
q0 = q(0.0)
P = np.unique(np.concatenate([np.geomspace(rates[1], rates[-1], 400), rates[1:]]))
PI = np.linspace(0.001, 1.0, 1000)
QP = q(P)                                                  # (len P, 3)
M = PI[None, :, None] * QP[:, None, :] + (1 - PI[None, :, None]) * q0[None, None, :]
LL = (k[None, None, :] * np.log(np.clip(M, 1e-12, 1))).sum(-1)
ll_max = LL.max(); i, j = np.unravel_index(LL.argmax(), LL.shape)
ll_sat = (k * np.log(np.clip(k / n, 1e-12, 1))).sum()       # saturated multinomial
inside = 2 * (ll_max - LL) <= 5.991
prof = pd.DataFrame(dict(p=P, pi_hat=PI[LL.argmax(1)], ll=LL.max(1), deviance=2 * (ll_max - LL.max(1)),
                         pi_lo=[PI[r].min() if r.any() else np.nan for r in inside], pi_hi=[PI[r].max() if r.any() else np.nan for r in inside]))
prof.to_csv(os.path.join(out, "LOSS_mixture_profile.csv"), index=False)
sing = LL[:, -1]                                            # pi = 1: single-rate model
ps = P[inside[:, -1]]
S = dict(cic_counts_A_B_N="/".join(map(str, k)), p_hat=P[i], pi_hat=PI[j], deviance_vs_saturated=2 * (ll_sat - ll_max),
         region_p_min=P[inside.any(1)].min(), region_p_max=P[inside.any(1)].max(),
         region_pi_min=PI[inside.any(0)].min(), region_pi_max=PI[inside.any(0)].max(),
         affected_sessions_min=n * PI[inside.any(0)].min(), affected_sessions_max=n * PI[inside.any(0)].max(),
         single_rate_p_lo=ps.min() if len(ps) else np.nan, single_rate_p_hi=ps.max() if len(ps) else np.nan,
         single_rate_best_p=P[sing.argmax()], single_rate_deviance=2 * (ll_max - sing.max()),
         highest_testbed_rate=rates[-1])
pd.Series(S).to_csv(os.path.join(out, "LOSS_mixture_summary.csv"), header=["value"])
pd.set_option("display.width", 200)
print(pd.Series(S).to_string())
print(prof.iloc[::40].round(4).to_string(index=False))
