"""Sensitivity of the fingerprint-disjoint split to the rounding used in the fingerprint.
Usage: python fp_sens.py CIC_FEATURES CIC_MANIFEST OUT_CSV
For each number of decimals, reports the number of fingerprint groups and whether the grouping (the partition of
sessions into groups) is identical to the 3-decimal grouping used in the paper. Identical groupings give identical splits."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import load, fingerprint
d = load(sys.argv[1], sys.argv[2]); base = pd.Series(fingerprint(d, 3))
rows = []
for dec in [1, 2, 3, 4, 6, 9]:
    k = pd.Series(fingerprint(d, dec)); df = pd.DataFrame(dict(b=base, k=k))
    same = df.groupby("b").k.nunique().max() == 1 and df.groupby("k").b.nunique().max() == 1
    vc = k.value_counts()
    rows.append(dict(decimals=dec, groups=int(k.nunique()), sessions_in_shared_groups=int(k.map(vc).gt(1).sum()),
                     largest_group=int(vc.max()), same_partition_as_3dp=bool(same)))
R = pd.DataFrame(rows); print(R.to_string(index=False)); R.to_csv(sys.argv[3], index=False)
