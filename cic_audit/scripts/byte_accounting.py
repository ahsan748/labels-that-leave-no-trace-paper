"""Frame-level accounting of CIC-PQC_OAV byte totals. Usage: python byte_accounting.py RAW_SESSIONS_JSONL OUT_DIR
Reads the released raw_sessions.jsonl and writes AUDIT_byte_accounting.csv: per scenario, outcome and total-byte value, the
session count, ClientHello record length, first server record length, rest = total - (ClientHello record + 5 + 66), the
session indices (run numbers) of failed sessions, and median flow duration and header entropy; plus a field-by-field
comparison of anomaly_hybrid_pki with normal_mlkem768_rsa_cert (AUDIT_hybrid_vs_rsa.csv)."""
import json, os, sys
import pandas as pd
raw, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); rows = []
with open(raw) as f:
    for line in f:
        r = json.loads(line); k = r["e2_struct_ke"]; sid = r["scenario_id"].replace("\\", "/").split("/")[-1]
        scen, _, run = sid.rpartition("_run")
        rows.append(dict(scenario=scen, run=int(run), outcome=r["e9_conn_outcome"], total=r["e2c_total_bytes"],
                         ch_record=pd.to_numeric(k.get("client_record_len"), errors="coerce"), server_record=pd.to_numeric(k.get("server_record_len"), errors="coerce"),
                         client_size=pd.to_numeric(k.get("client_size"), errors="coerce"), alg=r["e1_alg_suite"], cert=json.dumps(r["e3_cert_info"]),
                         ctx=r["e8_proto_context"], replay=json.dumps(r["e7_replay_flags"]), duration_ms=r["e6b_flow_duration_ms"], entropy_h=r["e4_entropy_h"]))
d = pd.DataFrame(rows)
A = d.groupby(["scenario", "outcome", "total"]).agg(sessions=("run", "size"), ch_record=("ch_record", "median"), server_record=("server_record", "median"),
        duration_median_ms=("duration_ms", "median"), entropy_h_median=("entropy_h", "median"),
        runs=("run", lambda x: " ".join(map(str, sorted(x))) if len(x) <= 20 else "")).reset_index()
A["rest"] = A.total - (A.ch_record + 5 + 66)
A.to_csv(os.path.join(out, "AUDIT_byte_accounting.csv"), index=False); print(A[A.scenario.str.contains("exfil|mimicry|mismatch|tls12|hybrid|mlkem768_rsa|mldsa87")].to_string(index=False))
h, r = d[d.scenario == "anomaly_hybrid_pki"], d[d.scenario == "normal_mlkem768_rsa_cert"]
C = pd.DataFrame([dict(field=c, hybrid_values=" | ".join(map(str, sorted(h[c].astype(str).unique()))), rsa_values=" | ".join(map(str, sorted(r[c].astype(str).unique()))))
                  for c in ["total", "ch_record", "server_record", "client_size", "alg", "cert", "ctx", "replay", "outcome"]]
                 + [dict(field="duration_ms (median)", hybrid_values=h.duration_ms.median(), rsa_values=r.duration_ms.median()),
                    dict(field="entropy_h (median)", hybrid_values=h.entropy_h.median(), rsa_values=r.entropy_h.median())])
C.to_csv(os.path.join(out, "AUDIT_hybrid_vs_rsa.csv"), index=False); print(C.to_string(index=False))
