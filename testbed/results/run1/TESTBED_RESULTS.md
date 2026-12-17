> **Historical working note (Day 3, 9 Oct 2026), kept unchanged below for the record.** It predates the manuscript. Where it differs, the manuscript and `audit/AUDIT_NOTES.md` are authoritative:
> - Verdict wording: "Confirmed" / "Not confirmed" and "pre-registered" were later replaced by "supported" / "not supported" and "pre-specified": the plan was hash-frozen but not publicly registered.
> - H1 logistic regression pooled is 0.67 with T1 (0.66 is the T2/T3 value).
> - Pooled loss C2ST, random forest, is 0.91 (unrounded 0.9146; "0.92" came from rounding the stored 0.915 a second time).
> - The H5 false-alarm rate is 1.25% (an exact tie; "1.3%" below).
> - Precision at prevalence is now computed from unrounded rates by `prevalence.py` (`TB_prevalence.csv`).

# Testbed results (Day 3, 9 Oct 2026)

Confirmatory analysis of the independent PQC-TLS testbed (run1: 5,601 sessions; 3,600 legitimate in 12 families, 2,001 attacks).
The protocol was frozen before any model saw testbed data: `tb_protocol.json`, SHA-256 `18c3a341a8c0e6f2be644f8c1955730ae195f7ece14c3a9cba04e1984907bc68`.
Analyses that were not in the protocol are marked **exploratory**.

Feature sets: T1 full (23); T2 without crypto identity (19); T3 traffic behaviour = size + timing + transport (15); T4 timing + transport (11).

## Verdicts

| Hypothesis | Prediction | Result | Verdict |
|---|---|---|---|
| H1 realised hybrid PKI is identifiable | C2ST AUC ≥ 0.90 (T1–T3) | RF 1.00 for every KEM; kNN 0.94–1.00; LR 0.66 pooled | **Confirmed** (CIC: 0.52) |
| H2a loss sessions with ≥1 retransmission | AUC ≥ 0.90 | 1.00 (RF, LR); kNN 0.99–1.00 | **Confirmed** |
| H2b loss sessions with no retransmission | AUC < 0.65 | RF 0.69–0.77 per KEM, pooled 0.76 (LR 0.79) | **Not confirmed** (see below) |
| H3 leave-one-legitimate-KEM-out (normals only) | false alarms lower than CIC | T1 62–100%; no clear gain over CIC | **Not confirmed** (design flaw, see below) |
| H4 CIC rule logic on modern hybrid traffic | 100% of X25519MLKEM768 normals flagged | 600/600 flagged; 0/3,000 of the other families | **Confirmed** |
| H5 detection, 10 stratified splits | report as is | XGB T1: recall 94.0% [91.0–96.9], precision 97.7%, FPR 1.3% | Reported |

## H1 — the hybrid PKI chain is visible when it actually exists
- Server first flight with ML-KEM-768: RSA 3,291 B, hybrid chain 8,042 B, ML-DSA-65 15,814 B. Same pattern for every KEM.
- C2ST against the twins (same KEM, RSA or ML-DSA-65 cert): RF AUC 1.000 for every KEM and pooled, T1–T3. kNN 0.94–1.00.
- LR pooled 0.66, because the hybrid chain sits *between* the two twins in size, which a linear model cannot separate. LR is 1.00 where the only twin is RSA.
- Timing + transport only (T4): RF 0.61–0.80. There is some timing signal (ML-DSA vs RSA signing), but most of it is size.
- Detection recall for hybrid_pki: 100% with T1–T3.
- **Contrast with CIC:** there, hybrid_pki was indistinguishable from its look-alike (AUC 0.52, permutation p 0.13). So CIC's sessions cannot contain a realised mixed chain of this kind.

## H2 — the "high loss" label vs loss that actually happened
- 10% random drop in both directions. Only 65.6% of loss sessions show a retransmission at the client-side capture.
- Pooled C2ST, all loss sessions, all features (T1): RF 0.92, LR 0.93, kNN 0.89 (CIC: 0.55). T2–T4 within 0.01.
- With a retransmission: AUC 1.00.
- Without one: RF 0.76 (LR 0.79, kNN 0.72), above the predicted < 0.65.
- **Why (exploratory diagnosis):**
  - 39% of these sessions have an inter-packet pause above the 99th percentile of legitimate sessions. That is a server packet dropped at the end of a burst: the client-side capture sees it arrive once, late (after the retransmission timeout), never twice.
  - The rest are smaller sessions (median 48 vs 56 packets), a selection effect: short sessions are less likely to hit a drop.
- Loss evidence (retransmission or such a pause): **79.1% of loss-labelled sessions; 20.9% show no evidence at all.**
- Detection recall for high_loss: 75.6–76.4%, just under that 79% ceiling.
- **Lesson:** a condition label ("this session ran under 10% loss") is not an observation. About one in five such sessions is indistinguishable from normal traffic by construction. This is the same mechanism as CIC's 82% plateau, now measured on data where the truth is known.

## H3 — leaving one legitimate key exchange out
- **Pre-registered (normals of the KEM held out, its attacks kept in training):** held-out legitimate sessions flagged, mean of RF/XGB/LR.
  - T1, threshold fpr1 / valF1: ML-KEM-1024 72/98%, ML-KEM-768 62/68%, X25519 99/100%, X25519MLKEM768 100/100%.
  - T3: 65/69%, 47/53%, 99/100%, 31/49%.
  - T4: 1–2% (fpr1), 5–19% (valF1).
- **Why it failed:** with attacks balanced across KEMs, holding out only the normals of a KEM leaves that KEM present *only among attacks* in training. The test builds the KEM–label confound in. CIC's G2 (and Alsubhi's family holdout) has the same design. In CIC it happens to look benign for ML-KEM-1024 (2.2%) only because no CIC attack uses ML-KEM-1024.
- **Exploratory H3b, all sessions of the KEM held out** (mean of models, fpr1 threshold):

  | Unseen KEM | T1 false alarms | T1 attack recall | T4 false alarms | T4 attack recall |
  |---|---|---|---|---|
  | ML-KEM-1024 | 12.9% | 76.5% | 1.6% | 48.1% |
  | ML-KEM-768 | 13.0% | 87.5% | 1.1% | 56.0% |
  | X25519 | 53.1% | 79.3% | 1.8% | 68.7% |
  | X25519MLKEM768 | 28.0% | 93.3% | 1.0% | 53.9% |

  - Size-based sets extrapolate badly to X25519 (much smaller handshakes than anything in training).
  - Timing + transport transfer to an unseen KEM with about 1–2% false alarms, at the cost of recall.
  - Results are strongly model-dependent (e.g. X25519 with T1: LR 0.4%, RF 83%).
- **Methodological point for the paper:** family-holdout tests must hold out the family's attacks as well, or report both versions.

## H4 — CIC's rule would flag the standard hybrid key exchange
- CIC encodes 0x11EC as "Unknown". That codepoint is X25519MLKEM768 (draft-ietf-tls-ecdhe-mlkem; client key share 1,216 B).
- Applying CIC's rule logic (key exchange outside X25519 / ML-KEM-768 / ML-KEM-1024 → anomaly) to the testbed: **600/600 legitimate X25519MLKEM768 sessions flagged**, 0 of the other 3,000.

## H5 — detection on the testbed (10 stratified splits; mean [95% interval])
- XGB, T1, valF1: precision 97.7%, recall 94.0% [91.0–96.9], FPR 1.3%, ROC-AUC 0.982.
- T2 and T3: the same within 0.3 points. T4: recall 71.6% (valF1) / 64.7% (fpr1).
- LR is much weaker (T1 recall 79%, T3 63%).
- Per-scenario recall (XGB, T1, valF1): latency 100, downgrade 100, hybrid PKI 100, mismatch 100, exfil 99.8, jitter 87.3, loss 75.6.
- **Leave-one-attack-out recall** (mean of models, T1, fpr1 / valF1):
  - latency 100/100, loss 48/49, jitter 17/9, exfil 2/2 (T3: 35/36), hybrid PKI 0.3/0.5, downgrade 0.6/2.6, mismatch 0/0.
  - Test FPR on known traffic stays at 1.2–4.0% (1.4–1.8% for T1–T2; T3 valF1 3.0%).
  - Same pattern as CIC (jitter 0/33%, downgrade 0/33%, latency 33/100%): supervised detectors don't generalise to unseen attack types. Failed handshakes need rules.

## Deviations and limitations
- Extractor fixes before any model run: see `DEVIATIONS.md`.
- H2b and H3 predictions failed. They are reported as such; the diagnosis and H3b are exploratory.
- Single host and a veth link (no real network path). Delay and jitter come from a user-space relay (kernel netem unavailable). One OpenSSL version (3.5.4). Synthetic application behaviour (lognormal sizes). One run (seed 0).
- CIC features cannot be recomputed exactly from pcaps (definitions not published), so there is no direct CIC → testbed transfer test (H6 not run, as pre-registered).

## Files
- `TB_H1H2_c2st.csv`, `TB_H4_cic_rule.csv`, `TB_H5_summary.csv`, `TB_H5_scenario.csv`, `TB_holdouts.csv`, `TBX_H3b_kem_all_out.csv` (exploratory).
- Scripts: `tb_analysis.py` (confirmatory), `tb_explore.py` (exploratory).
