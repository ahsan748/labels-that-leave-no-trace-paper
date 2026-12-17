"""Compare a fresh rerun tree with the saved results, cell by cell.
Usage: python compare_outputs.py REPO_DIR RERUN_DIR [--tol 0.002]
Maps RERUN_DIR/cic -> REPO_DIR/cic_audit/results and RERUN_DIR/tb/<run> -> REPO_DIR/testbed/results/<run> (including subfolders; CSV and JSON files).
Numeric cells must agree within --tol (model metrics can differ by floating-point noise under multithreading);
other cells must be identical. Writes RERUN_DIR/COMPARE_summary.csv and prints one line per file."""
import glob, json, os, sys
import numpy as np, pandas as pd

repo, rerun = sys.argv[1], sys.argv[2]
tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 0.002
pairs = [(os.path.join(rerun, "cic"), os.path.join(repo, "cic_audit", "results"))]
pairs += [(d, os.path.join(repo, "testbed", "results", os.path.basename(d))) for d in sorted(glob.glob(os.path.join(rerun, "tb", "*")))]

def flat_json(p):
    def walk(o, k=""):
        if isinstance(o, dict):
            for a, b in o.items(): yield from walk(b, f"{k}/{a}")
        elif isinstance(o, list):
            for i, b in enumerate(o): yield from walk(b, f"{k}[{i}]")
        else: yield k, o
    return pd.Series(dict(walk(json.load(open(p)))))

rows = []
for new_dir, old_dir in pairs:
    for f in sorted(glob.glob(os.path.join(new_dir, "**", "*.csv"), recursive=True) + glob.glob(os.path.join(new_dir, "**", "*.json"), recursive=True)):
        old = os.path.join(old_dir, os.path.relpath(f, new_dir))
        if not os.path.exists(old):
            rows.append(dict(file=os.path.relpath(old, repo), cells=0, identical=0, within_tol=0, outside_tol=0, max_abs_diff=np.nan, status="no saved file")); continue
        if f.endswith(".json"):
            a, b = flat_json(f), flat_json(old); A, B = a.to_frame().T, b.to_frame().T
        else:
            A, B = pd.read_csv(f), pd.read_csv(old)
        if list(A.columns) != list(B.columns) or A.shape != B.shape:
            rows.append(dict(file=os.path.relpath(old, repo), cells=int(B.size), identical=0, within_tol=0, outside_tol=int(B.size), max_abs_diff=np.nan, status=f"shape/columns differ {A.shape} vs {B.shape}")); continue
        ident = within = outside = 0; mx = 0.0
        for c in B.columns:
            x, y = A[c], B[c]
            xn, yn = pd.to_numeric(x, errors="coerce").astype(float), pd.to_numeric(y, errors="coerce").astype(float)
            num = xn.notna() & yn.notna()
            same = (x.astype(str) == y.astype(str)) | (x.isna() & y.isna())
            d = (xn - yn).abs().where(num & ~same, 0.0)
            ident += int(same.sum()); within += int((~same & num & (d <= tol)).sum()); outside += int((~same & ~(num & (d <= tol))).sum())
            mx = max(mx, float(d.max()) if len(d) else 0.0)
        rows.append(dict(file=os.path.relpath(old, repo), cells=int(B.size), identical=ident, within_tol=within, outside_tol=outside, max_abs_diff=mx,
                         status="OK" if outside == 0 else "DIFFERS"))
S = pd.DataFrame(rows); S.to_csv(os.path.join(rerun, "COMPARE_summary.csv"), index=False)
pd.set_option("display.width", 220); print(S.to_string(index=False))
print(f"{(S.status == 'OK').sum()} of {len(S)} files reproduce within ±{tol}")
