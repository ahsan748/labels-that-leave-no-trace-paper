"""Apply the pre-adoption checklist to a second dataset (post hoc).

Dataset: the NF-CSE-CIC-IDS2018-v3 part of the Junaid et al. derivative (IEEE DataPort, 10.21227/z1pd-km83), a classical
NetFlow NIDS benchmark with nine appended "post-quantum" columns. Only aggregate results are written; no rows.
Checklist items that need raw captures or per-scenario labels (label validity, observability per scenario) cannot be
applied to this file and are reported as not applicable.

Usage: python3 -I checklist_second_dataset.py NF_CSV OUT_DIR"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
d = pd.read_csv(src)
APP = ["is_pq", "kyber_keygen_time", "kyber_encap_time", "kyber_decap_time", "kyber_pubkey_size", "kyber_ciphertext_size",
       "hybrid_handshake_time", "handshake_overhead_ratio", "handshake_duration"]
FLOW = [c for c in d.columns if c not in APP + ["Label"]]
y = d.Label.astype(int)
R = []
add = lambda item, check, value, note="": R.append(dict(item=item, check=check, value=value, note=note))

add("context", "rows", len(d)); add("context", "anomalous share", round(float(y.mean()), 4))
# Duplicates and label conflicts on the original flow columns
g = d.groupby(FLOW, dropna=False).Label
size, nlab = g.transform("size"), g.transform("nunique")
add("duplicates", "rows whose flow columns duplicate another row", int((size > 1).sum()), "exact match on all original flow columns")
add("duplicates", "distinct flow vectors", int(g.ngroups))
add("duplicates", "rows in label-conflicting groups (same flow vector, both labels)", int((nlab > 1).sum()))
add("duplicates", "label-conflicting groups", int(d[nlab > 1].groupby(FLOW, dropna=False).ngroups))
# Physically impossible values (unsigned wrap-around of a negative duration)
for c in ["FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT"]:
    add("impossible values", f"{c} > 4,000,000 ms (about 2^32 us)", int((d[c] > 4_000_000).sum()))
fd = d.FLOW_DURATION_MILLISECONDS; wrap = fd > 4_000_000
add("impossible values", "FLOW_DURATION_MILLISECONDS: rows equal to 0 / wrapped / other", f"{int((fd == 0).sum())}/{int(wrap.sum())}/{int(((fd != 0) & ~wrap).sum())}")
add("impossible values", "max of 2^32/1000 - FLOW_DURATION among wrapped rows (ms)", round(float((2**32 / 1000 - fd[wrap]).max()), 1))
add("impossible values", "anomalous share: wrapped rows / zero-duration rows", f"{y[wrap].mean():.4f}/{y[fd == 0].mean():.4f}", "a label shortcut")
add("impossible values", "ROC-AUC of FLOW_DURATION_MILLISECONDS for the label", round(float(roc_auc_score(y, fd)), 4))
# Appended (synthetic) columns: information about the label and about the flows
for c in APP:
    v = d[c].astype(float)
    if v.nunique() > 1:
        a = roc_auc_score(y, v); add("synthesis", f"ROC-AUC of {c} for the label", round(max(a, 1 - a), 4))
pq = d.is_pq.astype(int)
add("synthesis", "is_pq share, all rows", round(float(pq.mean()), 4))
for p, name in [(17, "UDP"), (6, "TCP"), (1, "ICMP")]:
    m = d.PROTOCOL == p
    if m.any(): add("synthesis", f"is_pq share among {name} flows", round(float(pq[m].mean()), 4), f"n={int(m.sum())}")
for l7, name in [(5.0, "DNS"), (7.0, "HTTP"), (91.0, "TLS")]:
    m = d.L7_PROTO.round(0) == l7
    if m.any(): add("synthesis", f"is_pq share among L7 {name} flows", round(float(pq[m].mean()), 4), f"n={int(m.sum())}")
k = d[pq == 1]
add("synthesis", "pubkey / ciphertext sizes where is_pq=1",
    "/".join(f"{int(a)}x{int(b)}" for a, b in k[["kyber_pubkey_size", "kyber_ciphertext_size"]].drop_duplicates().to_numpy()[:5]),
    "800/768 are ML-KEM-512 sizes")
neg = (d[["kyber_keygen_time", "kyber_encap_time", "kyber_decap_time", "hybrid_handshake_time"]] < 0).any(axis=1)
add("synthesis", "rows with a negative cryptographic time", int(neg.sum()))
# Coverage of standardised post-quantum groups
add("coverage", "rows whose key size matches ML-KEM-768 (1,184 B) or X25519MLKEM768 (1,216 B)",
    int(d.kyber_pubkey_size.isin([1184, 1216]).sum()))
# Prevalence
add("prevalence", "anomalous share in the file vs a 5% / 1% deployment", round(float(y.mean()), 4), "precision must be projected")
add("label validity", "per-flow evidence for the label", "not applicable", "no captures or per-attack labels in the file")
add("observability", "two-sample test per scenario", "not applicable", "binary label only")
pd.DataFrame(R).to_csv(os.path.join(out, "CHECKLIST_nf_ids2018.csv"), index=False)
pd.set_option("display.width", 220, "display.max_colwidth", 80); print(pd.DataFrame(R).to_string(index=False))
