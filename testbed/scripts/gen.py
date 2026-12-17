"""PQC-TLS testbed traffic generator (confirmatory data set for the CIC-PQC_OAV audit).

Design decisions (fixed before any testbed data were seen):
  * Every session: fresh client process -> relay (server namespace) -> TLS server. Same relay for all.
  * Session order is randomly interleaved across scenarios (CIC recorded scenarios in time blocks).
  * Application behaviour (rounds, sizes, think times) is drawn from the SAME distribution for every
    scenario; only the labelled factor differs (except exfil, where the upload is the factor).
  * Attacks are balanced across key-exchange groups, so KEM identity carries no label information.
  * Labels are by construction; the realised effect (e.g. whether a loss session actually lost a
    packet) is measured afterwards from the capture, never assumed.
Usage: python3 gen.py --out DIR [--normal 300] [--attack 80] [--seed 0] [--limit N]
"""
import argparse, json, os, random, subprocess, sys, time
import numpy as np

TB = os.environ.get("TB_DIR", os.path.expanduser("~/tb")); APP = f"{TB}/bin/tlsapp"; CERTS = f"{TB}/certs"
ENV = dict(os.environ, LD_LIBRARY_PATH="/opt/ossl35/lib")
SRV_IP, RELAY_PORT, CTRL = "172.18.0.2", 4433, "/tmp/tb_relay_ctrl.json"

GROUP = {"x25519": "X25519", "mlkem768": "MLKEM768", "mlkem1024": "MLKEM1024", "x25519mlkem768": "X25519MLKEM768"}
ALL_GROUPS = "X25519MLKEM768:X25519:MLKEM768:MLKEM1024:SecP256r1MLKEM768"
FAMS = ["rsa", "rsa3072", "ecdsa_p256", "ecdsa_p384", "mldsa65", "mldsa87", "hybridpki"]
# backend servers: (name, cert family, server group policy)
SERVERS = [(f, f, ALL_GROUPS) for f in FAMS] + [("classic_rsa", "rsa", "X25519"), ("nombkem1024_rsa", "rsa", "X25519:MLKEM768:X25519MLKEM768")]
PORT = {name: 5000 + i for i, (name, _, _) in enumerate(SERVERS)}

# legitimate KEM x certificate families: CIC's 10 + the deployed hybrid group X25519MLKEM768 (2 families)
NORMAL = [("x25519", c) for c in ["rsa", "rsa3072", "ecdsa_p256", "ecdsa_p384"]] + \
         [("mlkem768", c) for c in ["rsa", "mldsa65", "mldsa87"]] + \
         [("mlkem1024", c) for c in ["rsa", "mldsa65", "mldsa87"]] + \
         [("x25519mlkem768", c) for c in ["rsa", "ecdsa_p256"]]
KEMS = ["x25519", "mlkem768", "mlkem1024", "x25519mlkem768"]
CERTS_FOR_KEM = {k: [c for kk, c in NORMAL if kk == k] for k in KEMS}

IMPAIR = {"latency": {"mode": "latency", "base_ms": 150, "sd_ms": 10},
          "jitter": {"mode": "jitter", "base_ms": 20, "sd_ms": 40}}
LOSS_P = 0.10


def behaviour(rng, exfil=False):
    k = int(min(6, 1 + rng.poisson(1.5)))
    rounds = []
    for _ in range(k):
        up = int(np.clip(rng.lognormal(np.log(400), 0.8), 16, 20000))
        rs = int(np.clip(rng.lognormal(np.log(6000), 1.2), 64, 300000))
        th = int(np.clip(rng.exponential(30), 0, 300))
        rounds.append([up, rs, th])
    if exfil:
        j = rng.randint(k); rounds[j][0] = int(np.clip(rng.lognormal(np.log(1.5e6), 0.6), 2e5, 8e6)); rounds[j][1] = int(rng.randint(64, 512))
    return ",".join(f"{u}:{r}:{t}" for u, r, t in rounds)


def plan(n_norm, n_att, seed):
    rng = np.random.RandomState(seed); S = []
    for kem, cert in NORMAL:
        for _ in range(n_norm):
            S.append(dict(scenario=f"normal_{kem}_{cert}", label=0, kem=kem, cert=cert, server=cert, groups=GROUP[kem], net="none"))
    for kem in KEMS:
        for _ in range(n_att):
            S.append(dict(scenario="hybrid_pki", label=1, kem=kem, cert="hybridpki", server="hybridpki", groups=GROUP[kem], net="none"))
            for att in ["loss", "latency", "jitter", "exfil"]:
                c = CERTS_FOR_KEM[kem][rng.randint(len(CERTS_FOR_KEM[kem]))]
                S.append(dict(scenario={"loss": "high_loss", "latency": "high_latency", "jitter": "high_jitter", "exfil": "data_exfil"}[att],
                              label=1, kem=kem, cert=c, server=c, groups=GROUP[kem], net=att if att != "exfil" else "none", exfil=att == "exfil"))
    # downgrade: client prefers a PQC/hybrid group (key share sent for it), server only accepts X25519 -> HelloRetryRequest
    per = int(round(n_att * 4 / 3))
    for kem in ["mlkem768", "mlkem1024", "x25519mlkem768"]:
        for _ in range(per):
            S.append(dict(scenario="downgrade_hrr", label=1, kem=kem, cert="rsa", server="classic_rsa", groups=f"{GROUP[kem]}:X25519", net="none"))
    # KEM mismatch: client offers only ML-KEM-1024, server does not support it -> handshake failure (rule-type)
    for _ in range(n_att):
        S.append(dict(scenario="kem_mismatch", label=1, kem="mlkem1024", cert="rsa", server="nombkem1024_rsa", groups="MLKEM1024", net="none"))
    for i, s in enumerate(S):
        s["rounds"] = behaviour(rng, s.pop("exfil", False))
    order = rng.permutation(len(S))
    return [dict(S[j], sid=f"tb{n:05d}") for n, j in enumerate(order)]


def nsx(ns, cmd, **kw):
    return subprocess.Popen(["ip", "netns", "exec", ns] + cmd, env=ENV, **kw)


def iptables_loss(on):
    for chain, flag in [("INPUT", "-i"), ("OUTPUT", "-o")]:
        rule = [chain, flag, "vs", "-p", "tcp", "-m", "statistic", "--mode", "random", "--probability", str(LOSS_P), "-j", "DROP"]
        subprocess.run(["ip", "netns", "exec", "tbs", "iptables", "-A" if on else "-D"] + rule, check=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--normal", type=int, default=300)
    ap.add_argument("--attack", type=int, default=80); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    P = plan(a.normal, a.attack, a.seed)
    if a.limit: P = P[:a.limit]
    json.dump(dict(servers=SERVERS, ports=PORT, normal=NORMAL, impair=IMPAIR, loss_p=LOSS_P, seed=a.seed, n=len(P)),
              open(f"{a.out}/config.json", "w"), indent=1)
    procs = []
    for name, fam, groups in SERVERS:
        chain = f"{CERTS}/{fam}.chain.pem"
        procs.append(nsx("tbs", [APP, "srv", str(PORT[name]), f"{CERTS}/{fam}.leaf.pem", f"{CERTS}/{fam}.leaf.key", chain, groups, "1.3", "1.3"],
                         stderr=open(f"{a.out}/srv_{name}.log", "w")))
    json.dump({"mode": "none", "backend": PORT["rsa"]}, open(CTRL, "w"))
    procs.append(nsx("tbs", [sys.executable, f"{TB}/scripts/relay.py", str(RELAY_PORT), str(PORT["rsa"]), CTRL], stdout=open(f"{a.out}/relay.log", "w"), stderr=subprocess.STDOUT))
    cap = nsx("tbc", ["tcpdump", "-i", "vc", "-s", "0", "-U", "-w", f"{a.out}/capture.pcap", "tcp", "port", str(RELAY_PORT)], stderr=open(f"{a.out}/tcpdump.log", "w"))
    time.sleep(1.5)
    meta = open(f"{a.out}/sessions.jsonl", "w"); t0 = time.time()
    try:
        for i, s in enumerate(P):
            ctl = dict(IMPAIR.get(s["net"], {"mode": "none"})); ctl["backend"] = PORT[s["server"]]
            json.dump(ctl, open(CTRL, "w"))
            if s["net"] == "loss": iptables_loss(True)
            ca = f"{CERTS}/{'rsa' if s['server'] in ('classic_rsa', 'nombkem1024_rsa') else s['cert']}.ca.pem"
            ts = time.time()
            r = subprocess.run(["ip", "netns", "exec", "tbc", APP, "cli", SRV_IP, str(RELAY_PORT), ca, s["groups"], "1.3", "1.3", s["rounds"]],
                               env=ENV, capture_output=True, text=True, timeout=90)
            te = time.time()
            if s["net"] == "loss": iptables_loss(False)
            try: res = json.loads(r.stdout.strip().splitlines()[-1])
            except Exception: res = {"outcome": "ParseError", "raw": r.stdout[-200:], "stderr": r.stderr[-200:]}
            meta.write(json.dumps(dict(s, t_start=ts, t_end=te, **{f"cli_{k}": v for k, v in res.items()})) + "\n"); meta.flush()
            time.sleep(0.05)
            if i % 200 == 0: print(f"[{time.time()-t0:6.0f}s] {i}/{len(P)} {s['scenario']} {res.get('outcome')} {res.get('group')}", flush=True)
    finally:
        time.sleep(1); cap.terminate(); cap.wait()
        for p in procs: p.terminate()
        iptables_loss(False)
    print(f"DONE {len(P)} sessions in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
