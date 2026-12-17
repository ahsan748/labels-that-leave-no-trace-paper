#!/usr/bin/env python3
"""Compare the CIC-PQC_OAV release with its dataset web page.

Standard library only. The page values below were transcribed by hand from
https://www.unb.ca/cic/datasets/pqc-oav-dataset-2025.html (accessed 14 Oct
2026). The release values are computed from the files as downloaded.

Usage: python3 -I documentation_check.py FEATURES_CSV MANIFEST_CSV RAW_JSONL OUT_DIR
"""
import collections
import csv
import hashlib
import json
import os
import statistics
import sys

FEAT, MAN, RAW, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)

PAGE = {  # (mean, median, min, max) as printed on the page; None = not printed
    "e6b_flow_duration_ms": (210.45, 148.2, None, 12050.1),
    "e2c_total_bytes": (4102.3, 5316, None, 18450),
    "e5_entropy_c": (5.82, 5.91, None, 7.99),
    "e2_client_record_len": (245.1, 180, 64, 1024),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


rows = list(csv.DictReader(open(FEAT)))
out = [("field", "statistic", "page", "release", "n_release")]
for fld, page in PAGE.items():
    v = []
    for r in rows:
        try:
            v.append(float(r[fld]))
        except (ValueError, KeyError):
            pass
    rel = (statistics.mean(v), statistics.median(v), min(v), max(v))
    for name, p, q in zip(("mean", "median", "min", "max"), page, rel):
        out.append((fld, name, "" if p is None else p, round(q, 2), len(v)))

with open(os.path.join(OUT, "DOC_page_vs_release.csv"), "w", newline="") as f:
    csv.writer(f).writerows(out)

# taxonomy and label mapping
tax = collections.Counter((r["taxonomy"], r["label"]) for r in rows)
man = list(csv.DictReader(open(MAN)))
scen = collections.Counter((m["taxonomy_class"], m["scenario_id"], m["subtype"],
                            m["operational_class"], m["anomaly_label"]) for m in man)
# group of each scenario from the raw file
grp = {}
for line in open(RAW):
    r = json.loads(line)
    g, s = r["scenario_id"].split("\\")[0], r["scenario_id"].split("\\")[-1].rsplit("_run", 1)[0]
    grp[s] = g
with open(os.path.join(OUT, "DOC_taxonomy.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(("release_group", "scenario_id", "taxonomy_class", "subtype",
                "operational_class", "anomaly_label", "n"))
    for (tc, s, st, oc, al), n in sorted(scen.items(), key=lambda x: (grp.get(x[0][1], ""), x[0][1])):
        w.writerow((grp.get(s, ""), s, tc, st, oc, al, n))

with open(os.path.join(OUT, "DOC_hashes.txt"), "w") as f:
    for p in (FEAT, MAN, RAW):
        f.write("%s  %s  (mtime %s)\n" % (sha(p), os.path.basename(p),
                __import__("time").strftime("%Y-%m-%d", __import__("time").gmtime(os.path.getmtime(p)))))
for r in out:
    print(*r, sep="\t")
print()
for k, v in sorted(tax.items()):
    print(k, v)
print(open(os.path.join(OUT, "DOC_hashes.txt")).read())
