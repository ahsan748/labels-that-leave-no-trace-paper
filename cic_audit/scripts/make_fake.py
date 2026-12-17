"""Synthetic stand-in with the CIC-PQC_OAV layout, only to test day1_check.py."""
import numpy as np, pandas as pd, sys
rng = np.random.RandomState(0)
out = sys.argv[1]
n_norm, kinds = 35000, {"downgrade": 1500, "fuzzing_corrupt_keys": 1500, "high_latency_jitter": 1010, "side_channel_mimicry": 1000}
rows = []
def base(n, jitter=False):
    d = pd.DataFrame({
        "e2c_total_bytes": rng.normal(5000, 800, n), "e2s_total_bytes": rng.normal(9000, 1200, n),
        "e4_entropy_h": rng.normal(7.9, 0.05, n), "e5_entropy_c": rng.normal(7.95, 0.03, n),
        "e6b_flow_duration_ms": rng.gamma(2, 20, n) + (rng.uniform(100, 500, n) if jitter else 0),
        "e3_cert_parsed": 1, "e9_conn_outcome_Success": 1,
    })
    suite = rng.choice(["x25519", "mlkem768", "mlkem1024"], n)
    for s in ["x25519", "mlkem768", "mlkem1024"]:
        d[f"e1_alg_suite_{s}"] = (suite == s).astype(int)
    for i in range(20):
        d[f"f_extra_{i}"] = rng.normal(0, 1, n)
    return d
nj = 3500
N = pd.concat([base(n_norm - nj), base(nj, jitter=True)]); N["taxonomy"] = "normal"; N["label"] = 0
parts = [N]
for k, n in kinds.items():
    d = base(n, jitter=(k == "high_latency_jitter"))
    if k == "downgrade":
        d["e9_conn_outcome_Success"] = 0
    if k == "fuzzing_corrupt_keys":
        for s in ["x25519", "mlkem768", "mlkem1024"]: d[f"e1_alg_suite_{s}"] = 0
    if k == "side_channel_mimicry":
        d["e5_entropy_c"] -= 0.4
    d["taxonomy"] = k; d["label"] = 1; parts.append(d)
df = pd.concat(parts, ignore_index=True)
df.insert(0, "session_id", [f"s{i:05d}" for i in range(len(df))])
split = np.empty(len(df), dtype=object)
for lab in (0, 1):
    idx = np.where(df.label == lab)[0]; rng.shuffle(idx); n = len(idx)
    split[idx[:int(.6*n)]] = "train"; split[idx[int(.6*n):int(.8*n)]] = "val"; split[idx[int(.8*n):]] = "test"
df["split"] = split
df.to_csv(f"{out}/fake_features.csv", index=False)
man = df[["session_id", "taxonomy"]].rename(columns={"taxonomy": "scenario"})
man["scenario_group"] = man.scenario.map({"normal": "baseline", "downgrade": "protocol_violation",
    "fuzzing_corrupt_keys": "data_integrity_fuzzing", "high_latency_jitter": "network_conditions", "side_channel_mimicry": "adversarial"})
man.to_csv(f"{out}/fake_manifest.csv", index=False)
print(df.shape)
