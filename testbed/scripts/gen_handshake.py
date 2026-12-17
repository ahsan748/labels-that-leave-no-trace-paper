"""Handshake-only testbed run: mirrors CIC's handshake-length flows and sweeps the loss rate.
Each session is one TLS 1.3 handshake followed by an 8-byte end-of-session record and close_notify (no application rounds).
  * legitimate: every NORMAL family of gen.py (12 families) x --legit sessions, no impairment
  * loss sweep: ML-KEM-768 + ML-DSA-65 (CIC's look-alike family for net_high_loss_pqc) x --per-rate sessions at each rate,
    plus --baseline extra legitimate sessions of that family for a stable 99th percentile
iptables DROP rules (statistic, random) on the server veth (INPUT and OUTPUT, i.e. the client<->relay leg the client capture
observes) are inserted per session; their packet counters are read before removal and stored as realised drops.
Usage (root, after netsetup.sh): python3 gen_handshake.py --out hs1 [--legit 50 --baseline 250 --per-rate 200 --seed 2 --rates 0.005,0.01,...]
  hs1: defaults; hs2 (dense low-rate sweep): --legit 0 --baseline 500 --per-rate 800 --seed 3 --rates 0.005,0.01,0.015,0.02,0.03
  hs3 (low rates): --legit 0 --baseline 500 --per-rate 1000 --seed 4 --rates 0.001,0.002,0.003,0.004
  hs4 (no relay): --direct --legit 0 --baseline 400 --per-rate 400 --seed 5 --rates 0.005,0.01,0.02
  --direct: the client connects straight to the ML-KEM-768 + ML-DSA-65 server (no TCP-terminating relay), so the TCP
  connection is end to end and drops in both directions fall on the only TCP path; only that family is generated.
Then: python3 extract.py hs1"""
import argparse, json, os, re, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen
from gen import APP, CERTS, ENV, SRV_IP, RELAY_PORT, CTRL, SERVERS, PORT, NORMAL, GROUP, nsx

RATES = [0.005, 0.01, 0.02, 0.05, 0.10]


def plan(n_legit, n_base, per_rate, seed, rates=RATES):
    rng = np.random.RandomState(seed); S = []
    for kem, cert in NORMAL:
        S += [dict(scenario=f"normal_{kem}_{cert}", label=0, kem=kem, cert=cert, server=cert, groups=GROUP[kem], net="none", loss_p=0.0)] * n_legit
    S += [dict(scenario="normal_mlkem768_mldsa65", label=0, kem="mlkem768", cert="mldsa65", server="mldsa65", groups="MLKEM768", net="none", loss_p=0.0)] * n_base
    for p in rates:
        S += [dict(scenario="high_loss", label=1, kem="mlkem768", cert="mldsa65", server="mldsa65", groups="MLKEM768", net="loss", loss_p=p)] * per_rate
    order = rng.permutation(len(S))
    return [dict(S[j], rounds="", sid=f"hs{n:05d}") for n, j in enumerate(order)]


def ipt(args):
    return subprocess.run(["ip", "netns", "exec", "tbs", "iptables"] + args, capture_output=True, text=True)


def rules(p):
    return [[chain, flag, "vs", "-p", "tcp", "-m", "statistic", "--mode", "random", "--probability", str(p), "-j", "DROP"]
            for chain, flag in [("INPUT", "-i"), ("OUTPUT", "-o")]]


def drops():
    out = {}
    for chain in ["INPUT", "OUTPUT"]:
        txt = ipt(["-L", chain, "-v", "-x", "-n"]).stdout
        out[chain] = sum(int(l.split()[0]) for l in txt.splitlines() if " DROP " in f" {l} " and "statistic" in l)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--legit", type=int, default=50)
    ap.add_argument("--baseline", type=int, default=250); ap.add_argument("--per-rate", type=int, default=200); ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--rates", default=",".join(str(r) for r in RATES), help="comma-separated drop probabilities")
    ap.add_argument("--direct", action="store_true", help="no relay: connect to the ML-DSA-65 server port directly")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rates = [float(x) for x in a.rates.split(",")]
    P = plan(a.legit, a.baseline, a.per_rate, a.seed, rates)
    dport = PORT["mldsa65"] if a.direct else RELAY_PORT
    json.dump(dict(mode="handshake_only", direct=a.direct, srv_port=dport, servers=SERVERS, ports=PORT, normal=NORMAL, rates=rates, seed=a.seed, n=len(P)), open(f"{a.out}/config.json", "w"), indent=1)
    procs = [nsx("tbs", [APP, "srv", str(PORT[n]), f"{CERTS}/{f}.leaf.pem", f"{CERTS}/{f}.leaf.key", f"{CERTS}/{f}.chain.pem", g, "1.3", "1.3"],
                 stderr=open(f"{a.out}/srv_{n}.log", "w")) for n, f, g in SERVERS]
    json.dump({"mode": "none", "backend": PORT["rsa"]}, open(CTRL, "w"))
    if not a.direct: procs.append(nsx("tbs", [sys.executable, f"{gen.TB}/scripts/relay.py", str(RELAY_PORT), str(PORT["rsa"]), CTRL], stdout=open(f"{a.out}/relay.log", "w"), stderr=subprocess.STDOUT))
    cap = nsx("tbc", ["tcpdump", "-i", "vc", "-s", "0", "-U", "-w", f"{a.out}/capture.pcap", "tcp", "port", str(dport)], stderr=open(f"{a.out}/tcpdump.log", "w"))
    time.sleep(1.5); meta = open(f"{a.out}/sessions.jsonl", "w"); t0 = time.time()
    try:
        for i, s in enumerate(P):
            json.dump({"mode": "none", "backend": PORT[s["server"]]}, open(CTRL, "w"))
            if s["loss_p"]:
                for r in rules(s["loss_p"]): ipt(["-A"] + r)
            ts = time.time()
            r = subprocess.run(["ip", "netns", "exec", "tbc", APP, "cli", SRV_IP, str(dport), f"{CERTS}/{s['cert']}.ca.pem", s["groups"], "1.3", "1.3", s["rounds"]],
                               env=ENV, capture_output=True, text=True, timeout=90)
            te = time.time(); dr = {"INPUT": 0, "OUTPUT": 0}
            if s["loss_p"]:
                time.sleep(0.3)  # let late retransmissions/FINs pass through the rules before reading counters
                dr = drops()
                for r_ in rules(s["loss_p"]): ipt(["-D"] + r_)
            try: res = json.loads(r.stdout.strip().splitlines()[-1])
            except Exception: res = {"outcome": "ParseError"}
            meta.write(json.dumps(dict(s, t_start=ts, t_end=te, drops_in=dr["INPUT"], drops_out=dr["OUTPUT"], **{f"cli_{k}": v for k, v in res.items()})) + "\n"); meta.flush()
            time.sleep(0.05)
            if i % 200 == 0: print(f"[{time.time()-t0:6.0f}s] {i}/{len(P)} {s['scenario']} p={s['loss_p']} {res.get('outcome')}", flush=True)
    finally:
        time.sleep(1); cap.terminate(); cap.wait()
        for p in procs: p.terminate()
        for p in rates:
            for r in rules(p): ipt(["-D"] + r)
    print(f"DONE {len(P)} sessions in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
