"""Capture ClientHellos of several TLS client stacks on the testbed (post hoc).

Each client configuration connects N times to the testbed's OpenSSL 3.5.4 server (RSA-2048 chain, all groups enabled)
from the client namespace; one capture per configuration. Clients:
  tlsapp_*        the testbed's own C client (OpenSSL 3.5.4), one group, SNI "server.testbed"
  sclient_*       openssl s_client (3.5.4), defaults or one group, with and without SNI
  python35_*      CPython ssl with OpenSSL 3.5.4 loaded through LD_LIBRARY_PATH, defaults or one group (OPENSSL_CONF)
  go_default      Go 1.24.7 crypto/tls, default configuration
  chromium        headless Chromium (Playwright build), default configuration, fresh profile per connection
Usage (root, after netsetup.sh, no other testbed run active): python3 client_hellos.py OUT_DIR [N]
Then: python3 client_hellos_extract.py OUT_DIR"""
import json, os, shutil, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import APP, CERTS, ENV, SRV_IP, nsx

OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
os.makedirs(OUT, exist_ok=True)
PORT = 6000; HOST = "server.testbed"; OSSL = "/opt/ossl35/bin/openssl"; CA = f"{CERTS}/rsa.ca.pem"
CHROME = "/opt/pw-browsers/chromium-1194/chrome-linux/chrome"
ALL = "X25519MLKEM768:X25519:MLKEM768:MLKEM1024:SecP256r1MLKEM768:secp256r1:secp384r1"

PYCODE = ("import socket,ssl,sys,json\n"
          "c=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT);c.check_hostname=False;c.verify_mode=ssl.CERT_NONE\n"
          "s=c.wrap_socket(socket.create_connection((sys.argv[1],int(sys.argv[2]))),server_hostname=sys.argv[3])\n"
          "print(json.dumps(dict(outcome='Success',version=s.version(),lib=ssl.OPENSSL_VERSION)));s.close()\n")


def conf(groups):
    p = os.path.join(OUT, f"ossl_{groups or 'default'}.cnf")
    with open(p, "w") as f:
        f.write("openssl_conf = c\n[c]\nssl_conf = s\n[s]\nsystem_default = d\n[d]\n" + (f"Groups = {groups}\n" if groups else ""))
    return p


def clients():
    C = {}
    for g in ["X25519", "MLKEM768", "MLKEM1024", "X25519MLKEM768"]:
        C[f"tlsapp_{g}"] = lambda g=g: [APP, "cli", SRV_IP, str(PORT), CA, g, "1.3", "1.3", ""], {}
    sc = [OSSL, "s_client", "-connect", f"{SRV_IP}:{PORT}", "-CAfile", CA, "-brief"]
    C["sclient_default"] = lambda: sc + ["-servername", HOST], {}
    C["sclient_default_nosni"] = lambda: sc + ["-noservername"], {}
    for g in ["X25519", "MLKEM768", "MLKEM1024", "X25519MLKEM768"]:
        C[f"sclient_{g}"] = lambda g=g: sc + ["-servername", HOST, "-groups", g], {}
        C[f"sclient_{g}_nosni"] = lambda g=g: sc + ["-noservername", "-groups", g], {}
    for g in [None, "X25519", "MLKEM768", "MLKEM1024", "X25519MLKEM768"]:
        C[f"python35_{g or 'default'}"] = (lambda g=g: [sys.executable, "-I", "-c", PYCODE, SRV_IP, str(PORT), HOST],
                                            {"OPENSSL_CONF": conf(g)})
    C["go_default"] = lambda: [os.path.join(os.environ.get("TB_DIR", os.path.expanduser("~/tb")), "bin", "goclient"), f"{SRV_IP}:{PORT}", HOST], {}
    C["chromium"] = lambda: None, {}
    return C


def run_chromium(tag):
    d = tempfile.mkdtemp(prefix="chr_", dir="/tmp")
    cmd = [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-proxy-server", "--ignore-certificate-errors", f"--user-data-dir={d}",
           f"--host-resolver-rules=MAP {HOST} {SRV_IP}", "--no-first-run", "--disable-background-networking",
           "--disable-component-update", "--disable-quic", f"--explicitly-allowed-ports={PORT}", "--timeout=4000", "--dump-dom", f"https://{HOST}:{PORT}/"]
    r = subprocess.run(["ip", "netns", "exec", "tbc"] + cmd, capture_output=True, text=True, timeout=40)
    shutil.rmtree(d, ignore_errors=True)
    return "Done" if r.returncode in (0, 1) else f"rc={r.returncode}"


def main():
    srv = nsx("tbs", [APP, "srv", str(PORT), f"{CERTS}/rsa.leaf.pem", f"{CERTS}/rsa.leaf.key", f"{CERTS}/rsa.chain.pem", ALL, "1.3", "1.3"],
              stdout=subprocess.DEVNULL, stderr=open(f"{OUT}/srv.log", "w"))
    time.sleep(1.0); meta = open(f"{OUT}/runs.jsonl", "a")
    try:
        only = os.environ.get("ONLY", "").split(",") if os.environ.get("ONLY") else None
        for name, (mk, extra) in clients().items():
            if only and name not in only: continue
            cap = nsx("tbc", ["tcpdump", "-i", "vc", "-s", "0", "-U", "-w", f"{OUT}/{name}.pcap", "tcp", "port", str(PORT)],
                      stderr=subprocess.DEVNULL)
            time.sleep(1.0); res = []
            for i in range(N if name != "chromium" else min(N, 10)):
                if name == "chromium":
                    res.append(run_chromium(name)); continue
                env = dict(ENV, **extra)
                if name.startswith("python35"): env["LD_LIBRARY_PATH"] = "/opt/ossl35/lib"
                r = subprocess.run(["ip", "netns", "exec", "tbc"] + mk(), env=env, input="", capture_output=True, text=True, timeout=30)
                res.append((r.stdout.strip().splitlines() or [""])[-1][:200]); time.sleep(0.05)
            time.sleep(1.0); cap.terminate(); cap.wait()
            meta.write(json.dumps(dict(client=name, n=len(res), last=res[-1] if res else "")) + "\n"); meta.flush()
            print(name, len(res), res[-1] if res else "", flush=True)
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
