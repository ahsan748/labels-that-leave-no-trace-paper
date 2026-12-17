# Testbed protocol log

- 2026-10-09 04:08 UTC: analysis protocol frozen (`tb_protocol.json`, SHA-256 18c3a341a8c0e6f2be644f8c1955730ae195f7ece14c3a9cba04e1984907bc68). No model had been trained on testbed data.
- 2026-10-09, after generation, before any model: two fixes to `extract.py` (data plumbing, not analysis):
  1. Ephemeral client ports were reused (1,011 sessions), so streams are matched to sessions by client port **and** start time (merge_asof, 5 s tolerance). All 5,601 sessions matched one-to-one.
  2. `srv_flight_bytes` / `hs_ms`: retransmitted segments are excluded when finding the end of the server flight. Before the fix, 41 high-loss sessions had a flight of 0 bytes because a retransmitted ClientHello segment was taken as the client's next flight.

## Reporting deviation found in the 11 Oct 2026 number check
- H5: the plan asks for seed × 200-bootstrap 95% intervals for precision, recall, F1, FPR, ROC-AUC, PR-AUC and per-scenario recall. `tb_analysis.py` computes intervals for recall and FPR only, and per-scenario recall as mean and s.d. over seeds. The manuscript reports intervals only for recall, so no printed number is affected.
- `tb_analysis.py` now also writes full-precision copies of the C2ST and H5 summaries (`*_unrounded.csv`). The analysis itself is unchanged; the rounded files reproduce exactly.
