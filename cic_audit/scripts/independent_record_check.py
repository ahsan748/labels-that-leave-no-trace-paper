#!/usr/bin/env python3
"""Independent re-implementation of the record-level checks.

Standard library only. Reads raw_sessions.jsonl directly and shares no code
with the pandas pipeline (audit_records.py, byte_accounting.py,
record_supported_labels.py), so agreement between the two is a real
cross-check rather than a rerun of the same code.

Checks
  C1  Hybrid PKI vs ML-KEM-768 + RSA-2048: per-field value sets.
  C2  Single-frame accounting for flows that end before a ServerHello:
      e2c_total_bytes == client_record_len + 5 (TLS record header)
                         + 66 (Ethernet 14 + IPv4 20 + TCP 32 with timestamps).
  C3  Exfiltration: no ServerHello, no server record, no room for
      application data beyond the ClientHello frame.
  C4  Cross-family byte deltas against key-share / ciphertext size changes.
  C5  Seeded random sample of records written verbatim for manual inspection.

Usage: python3 -I independent_record_check.py RAW_JSONL OUT_DIR
"""
import collections
import json
import os
import random
import sys

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

FIELDS = ["e1_alg_suite", "client_size", "client_record_len",
          "server_record_len", "e2c_total_bytes", "sig_alg", "parsed",
          "e8_proto_context", "e9_conn_outcome", "e7_replay_flags"]


def scen(r):
    return r["scenario_id"].split("\\")[-1].rsplit("_run", 1)[0]


def flat(r):
    k = r["e2_struct_ke"]
    c = r["e3_cert_info"]
    return {"e1_alg_suite": r["e1_alg_suite"], "client_size": k["client_size"],
            "client_record_len": k["client_record_len"],
            "server_record_len": k["server_record_len"],
            "e2c_total_bytes": r["e2c_total_bytes"], "sig_alg": c["sig_alg"],
            "parsed": c["parsed"], "e8_proto_context": r["e8_proto_context"],
            "e9_conn_outcome": r["e9_conn_outcome"],
            "e7_replay_flags": r["e7_replay_flags"],
            "duration": r["e6b_flow_duration_ms"], "ts": r["timestamp"],
            "e5": r["e5_entropy_c"], "e6": r["e6_time_char"]}


by = collections.defaultdict(list)
raw_by = collections.defaultdict(list)
with open(RAW) as f:
    for line in f:
        r = json.loads(line)
        by[scen(r)].append(flat(r))
        raw_by[scen(r)].append(line.rstrip("\n"))

lines = []
P = lines.append
P("n_sessions=%d n_scenarios=%d" % (sum(map(len, by.values())), len(by)))

# C1 -----------------------------------------------------------------------
P("\n[C1] hybrid_pki vs normal_mlkem768_rsa: value sets per field")
h, n = by["anomaly_hybrid_pki"], by["normal_mlkem768_rsa_cert"]
c1_ok = True
for fld in FIELDS:
    hs = collections.Counter(x[fld] for x in h)
    ns = collections.Counter(x[fld] for x in n)
    same = set(hs) == set(ns)
    c1_ok &= same
    P("  %-18s hybrid=%s normal=%s same_values=%s" % (fld, dict(hs), dict(ns), same))
P("  C1 identical value sets on all fields: %s" % c1_ok)
hd = sorted(x["duration"] for x in h)
nd = sorted(x["duration"] for x in n)
P("  duration median hybrid=%.3f normal=%.3f" % (hd[len(hd) // 2], nd[len(nd) // 2]))
P("  hybrid timestamps %s .. %s; normal %s .. %s" % (
    min(x["ts"] for x in h)[:10], max(x["ts"] for x in h)[:10],
    min(x["ts"] for x in n)[:10], max(x["ts"] for x in n)[:10]))
keyset = lambda x: (x["duration"], x["e5"], x["e6"], x["e2c_total_bytes"])
P("  exact (duration,e5,e6,total) duplicates hybrid vs normal: %d" %
  len(set(map(keyset, h)) & set(map(keyset, n))))

# C2 -----------------------------------------------------------------------
P("\n[C2] single-frame identity total == CH + 5 + 66 for flows without a server record")
c2 = []
for s, rows in sorted(by.items()):
    no_srv = [x for x in rows if x["server_record_len"] in ("N/A", 0, None)]
    if not no_srv:
        continue
    ok = sum(1 for x in no_srv if isinstance(x["client_record_len"], int)
             and x["e2c_total_bytes"] == x["client_record_len"] + 71)
    zero_dur = sum(1 for x in no_srv if x["duration"] == 0.0)
    tot = collections.Counter(x["e2c_total_bytes"] for x in no_srv)
    c2.append((s, len(rows), len(no_srv), ok, zero_dur, dict(tot)))
    P("  %-36s n=%4d no_server=%4d identity_holds=%4d zero_duration=%4d totals=%s"
      % (s, len(rows), len(no_srv), ok, zero_dur, dict(tot)))
over = [(s, t) for s, _, _, _, _, tots in c2 for t in tots if t > 1514]
P("  totals above a 1514-B Ethernet frame (MTU 1500): %s" % over)

# C2b ----------------------------------------------------------------------
P("\n[C2b] two-record identity total == (CH + 71) + (server record + 71) where a server record is released")
c2b = []
for s, rows in sorted(by.items()):
    two = [x for x in rows if isinstance(x["client_record_len"], int) and isinstance(x["server_record_len"], int)]
    if not two:
        continue
    ok = sum(1 for x in two if x["e2c_total_bytes"] == x["client_record_len"] + 71 + x["server_record_len"] + 71)
    if ok:
        c2b.append((s, len(two), ok))
        P("  %-36s with_server_record=%4d identity_holds=%4d" % (s, len(two), ok))
P("  (successful handshakes carry further frames and never satisfy the two-record identity)")
with open(os.path.join(OUT, "INDEP_two_record.csv"), "w") as f:
    f.write("scenario,with_server_record,identity_holds\n")
    for row in c2b:
        f.write("%s,%d,%d\n" % row)

# C3 -----------------------------------------------------------------------
P("\n[C3] exfiltration")
e = by["threat_data_exfil"]
P("  n=%d outcomes=%s server_record_len=%s sig=%s" % (
    len(e), dict(collections.Counter(x["e9_conn_outcome"] for x in e)),
    dict(collections.Counter(x["server_record_len"] for x in e)),
    dict(collections.Counter(x["sig_alg"] for x in e))))
resid = collections.Counter(x["e2c_total_bytes"] - x["client_record_len"] - 71 for x in e)
P("  bytes beyond the ClientHello frame: %s" % dict(resid))

# C4 -----------------------------------------------------------------------
P("\n[C4] cross-family deltas of the modal total (same certificate)")
mode = {s: collections.Counter(x["e2c_total_bytes"] for x in rows).most_common(1)[0]
        for s, rows in by.items() if s.startswith("normal_")}
for s, (v, c) in sorted(mode.items()):
    P("  %-36s modal_total=%6d (%d of %d)" % (s, v, c, len(by[s])))
# predicted delta = observed ClientHello record delta (from the records)
#                 + server key-share delta from the standards:
#   ML-KEM-768 -> 1024 ciphertext 1088 -> 1568 (+480)       [FIPS 203]
#   X25519 (32 B) -> ML-KEM-768 ciphertext (1088 B) (+1056)
chmode = {s: collections.Counter(x["client_record_len"] for x in rows).most_common(1)[0][0]
          for s, rows in by.items() if s.startswith("normal_")}
pairs = [("normal_mlkem768_rsa_cert", "normal_mlkem1024_rsa_cert", 480),
         ("normal_mlkem768_mldsa65_cert", "normal_mlkem1024_mldsa65_cert", 480),
         ("normal_mlkem768_mldsa87_cert", "normal_mlkem1024_mldsa87_cert", 480),
         ("normal_X25519_rsa_cert", "normal_mlkem768_rsa_cert", 1056)]
c4 = []
for a, b, sdelta in pairs:
    d = mode[b][0] - mode[a][0]
    pred = (chmode[b] - chmode[a]) + sdelta
    c4.append((a, b, d, pred, d - pred))
    P("  %s -> %s observed=%d predicted=%d (CH %+d, server share %+d) residual=%d"
      % (a, b, d, pred, chmode[b] - chmode[a], sdelta, d - pred))

# C5 -----------------------------------------------------------------------
rng = random.Random(20261015)
with open(os.path.join(OUT, "INDEP_sample_records.txt"), "w") as f:
    for s in ["anomaly_hybrid_pki", "normal_mlkem768_rsa_cert", "threat_data_exfil",
              "model_gray_rsa_mimicry", "net_high_loss_pqc", "net_high_jitter_classic"]:
        f.write("### %s (5 of %d, seed 20261015)\n" % (s, len(raw_by[s])))
        for line in rng.sample(raw_by[s], 5):
            f.write(line + "\n")
        f.write("\n")

with open(os.path.join(OUT, "INDEP_record_checks.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "INDEP_single_frame.csv"), "w") as f:
    f.write("scenario,n,no_server_record,identity_holds,zero_duration\n")
    for s, a, b, c, d, _ in c2:
        f.write("%s,%d,%d,%d,%d\n" % (s, a, b, c, d))
with open(os.path.join(OUT, "INDEP_cross_family_deltas.csv"), "w") as f:
    f.write("from,to,observed,predicted,residual\n")
    for row in c4:
        f.write("%s,%s,%d,%d,%d\n" % row)
print("\n".join(lines))
