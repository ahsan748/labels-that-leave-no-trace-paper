"""Holm correction of the exploratory permutation p-values of the C2ST.
Usage: python multiple_testing.py RESULTS_DIR
Reads IA_table.csv (plain 5-fold permutation p, 100 permutations) and AUDIT_c2st_grouped.json (fingerprint-grouped
permutation p) and applies Holm's step-down correction within each family of tests (the scenarios that were tested,
i.e. those with AUC < 0.95). Writes AUDIT_c2st_pvalues_holm.csv. With 100 permutations the smallest attainable p is 1/101."""
import json, os, sys
import numpy as np, pandas as pd
R = sys.argv[1]
IA = pd.read_csv(os.path.join(R, "IA_table.csv")).set_index("scenario")
G = json.load(open(os.path.join(R, "AUDIT_c2st_grouped.json")))
def holm(p):
    p = pd.Series(p); order = p.sort_values().index; m = len(p); adj = {}; run = 0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k])); adj[k] = run
    return pd.Series(adj)[p.index]
rows = []
for fam, ser in [("plain 5-fold", IA.perm_p_rf.dropna()), ("fingerprint-grouped", pd.Series({k: v["perm_p_fp_grouped"] for k, v in G.items()}))]:
    for k, (p, q) in pd.DataFrame(dict(p=ser, q=holm(ser))).iterrows():
        rows.append(dict(test=fam, scenario=k, p_uncorrected=p, p_holm=q, tests_in_family=len(ser), min_attainable_p=1 / 101))
T = pd.DataFrame(rows); T.to_csv(os.path.join(R, "AUDIT_c2st_pvalues_holm.csv"), index=False); print(T.round(4).to_string(index=False))
