"""Dissect the ClientHellos captured by client_hellos.py (post hoc).
Writes OUT_DIR/CH_clienthellos.csv (one row per ClientHello) and OUT_DIR/CH_summary.csv (one row per client configuration,
with the extension types and per-extension lengths of its most common ClientHello).
Usage: python3 client_hellos_extract.py OUT_DIR"""
import glob, io, os, subprocess, sys
import pandas as pd

OUT = sys.argv[1]; PORT = 6000
F = ["frame.number", "tcp.stream", "tls.record.length", "tls.handshake.type", "tls.handshake.length", "tls.handshake.extension.type",
     "tls.handshake.extension.len", "tls.handshake.extensions_key_share_group", "tls.handshake.extensions_key_share_key_exchange_length",
     "tls.handshake.extensions_server_name", "tls.handshake.extensions_supported_group", "tls.handshake.ciphersuite"]


def tshark(p, flt):
    cmd = ["tshark", "-r", p, "-d", f"tcp.port=={PORT},tls", "-Y", flt, "-T", "fields", "-E", "separator=\t", "-E", "occurrence=a",
           "-E", "aggregator=;"] + sum([["-e", f] for f in F], [])
    t = subprocess.run(cmd, capture_output=True, text=True).stdout
    return pd.read_csv(io.StringIO(t), sep="\t", names=F, dtype=str, keep_default_na=False, quoting=3)


def ints(v):
    out = []
    for x in str(v).split(";"):
        try: out.append(int(x, 0))
        except ValueError: pass
    return out


rows = []
for p in sorted(glob.glob(f"{OUT}/*.pcap")):
    name = os.path.basename(p)[:-5]
    ch = tshark(p, "tls.handshake.type == 1"); sh = tshark(p, "tls.handshake.type == 2")
    sel = {r["tcp.stream"]: (ints(r["tls.handshake.extensions_key_share_group"]) or [None])[0] for _, r in sh.iterrows()}
    for _, r in ch.iterrows():
        types, lens = ints(r["tls.handshake.extension.type"]), ints(r["tls.handshake.extension.len"])
        hl = [h for h, t in zip(ints(r["tls.handshake.length"]), ints(r["tls.handshake.type"])) if t == 1]
        rl = ints(r["tls.record.length"])
        ks_g, ks_l = ints(r["tls.handshake.extensions_key_share_group"]), ints(r["tls.handshake.extensions_key_share_key_exchange_length"])
        grease = lambda v: (v & 0x0F0F) == 0x0A0A
        rows.append(dict(client=name, stream=r["tcp.stream"], record_len=rl[0] if rl else None, hs_len=hl[0] if hl else None,
                         n_ext=len(types), ext_types=" ".join(f"{t:#06x}" if grease(t) else str(t) for t in types),
                         ext_lens=" ".join(map(str, lens)),
                         ks_groups=" ".join(f"{g:#06x}" for g in ks_g), ks_lens=" ".join(map(str, ks_l)),
                         first_real_ks_len=next((l for g, l in zip(ks_g, ks_l) if not grease(g)), None),
                         sni=r["tls.handshake.extensions_server_name"], n_suites=len(ints(r["tls.handshake.ciphersuite"])),
                         n_groups=len(ints(r["tls.handshake.extensions_supported_group"])),
                         grease=any(grease(t) for t in types), padding_len=sum(l for t, l in zip(types, lens) if t == 21),
                         selected_group=f"{sel[r['tcp.stream']]:#06x}" if sel.get(r["tcp.stream"]) is not None else ""))
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/CH_clienthellos.csv", index=False)
S = (D.groupby("client").agg(n=("record_len", "size"), record_len_values=("record_len", lambda x: " ".join(map(str, sorted(set(x))))),
                              record_len_mode=("record_len", lambda x: x.mode().iloc[0]), ks_groups=("ks_groups", lambda x: x.mode().iloc[0]),
                              ks_lens=("ks_lens", lambda x: x.mode().iloc[0]), first_real_ks_len=("first_real_ks_len", lambda x: x.mode().iloc[0]),
                              n_ext=("n_ext", lambda x: x.mode().iloc[0]), sni=("sni", lambda x: x.mode().iloc[0]), grease=("grease", "max"),
                              padding_len=("padding_len", "max"), n_suites=("n_suites", lambda x: x.mode().iloc[0]),
                              n_groups=("n_groups", lambda x: x.mode().iloc[0]), selected=("selected_group", lambda x: " ".join(sorted(set(x)))),
                              ext_types=("ext_types", lambda x: x.mode().iloc[0]), ext_lens=("ext_lens", lambda x: x.mode().iloc[0]),
                              distinct_ext_orders=("ext_types", "nunique")).reset_index())
S.to_csv(f"{OUT}/CH_summary.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(S.drop(columns=["ext_types", "ext_lens"]).to_string(index=False))
