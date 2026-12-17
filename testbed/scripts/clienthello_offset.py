"""Validate the constant ClientHello-length offset used by the transfer test.
Usage: python clienthello_offset.py CIC_FEATURES CIC_MANIFEST TESTBED_FEATURES_CSV [TESTBED_FEATURES_CSV ...] OUT_CSV
For every legitimate key-exchange x certificate family present in both datasets, compares CIC's released ClientHello
record length (e2_client_record_len) with the testbed's ClientHello length (ch_len), and reports all distinct values
and their difference. Testbed runs are pooled."""
import sys
import pandas as pd
f, m, *tb, out = sys.argv[1:]
C = pd.read_csv(f); M = pd.read_csv(m); M["ID"] = M.ID.astype(str).str.replace(r"\.pcap$", "", regex=True)
C = C.merge(M[["ID", "scenario_id"]], on="ID")
C = C[C.label == 0]
T = pd.concat([pd.read_csv(p) for p in tb]); T = T[T.label == 0]
name = lambda k, c: f"normal_{ {'x25519':'X25519','mlkem768':'mlkem768','mlkem1024':'mlkem1024'}.get(k, k)}_{c}_cert"
rows = []
for (k, c), g in T.groupby(["kem", "cert"]):
    cic = C[C.scenario_id == name(k, c)]
    tb_vals = sorted(g.ch_len.dropna().astype(int).unique())
    cic_vals = sorted(cic.e2_client_record_len.dropna().astype(int).unique()) if len(cic) else []
    rows.append(dict(kem=k, cert=c, testbed_sessions=len(g), testbed_ch_len=";".join(map(str, tb_vals)), cic_sessions=len(cic),
                     cic_client_record_len=";".join(map(str, cic_vals)) if cic_vals else "not in CIC",
                     offset=";".join(str(a - b) for a in cic_vals for b in tb_vals) if cic_vals else ""))
R = pd.DataFrame(rows); R.to_csv(out, index=False); print(R.to_string(index=False))
