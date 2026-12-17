"""Per-session features from the testbed capture (tshark), CIC-like but defined from the wire.

One row per TCP stream, joined to sessions.jsonl by the client source port.
Feature groups (mirroring the CIC groups):
  crypto_identity : ch_group (first key-share group), ch_keyshare_len, ch_len, sh_group, n_client_hello (2 = HRR)
  size            : c2s_bytes, s2c_bytes, srv_flight_bytes (server bytes between ClientHello and the client's
                    next flight; contains the encrypted certificate chain), srv_first_rec_len
  timing          : duration_ms, hs_ms (ClientHello -> client's 2nd flight), gap_mean/std/max_ms, gap_cv
  transport       : n_pkts, retrans, dup_ack, n_rst
  outcome         : alert, app_data_records, tls_version
Usage: python3 extract.py RUN_DIR
"""
import io, json, subprocess, sys
import numpy as np, pandas as pd

FIELDS = ["frame.time_epoch", "frame.time_relative", "tcp.stream", "tcp.srcport", "tcp.dstport", "tcp.len", "tcp.flags.syn", "tcp.flags.reset",
          "tcp.analysis.retransmission", "tcp.analysis.duplicate_ack", "tls.record.content_type", "tls.record.length",
          "tls.handshake.type", "tls.handshake.length", "tls.handshake.extensions_key_share_group",
          "tls.handshake.extensions_key_share_key_exchange_length", "tls.handshake.extensions.supported_version", "tls.alert_message.desc"]
SRV_PORT = 4433


def first(v, conv=int):
    if not isinstance(v, str) or v == "": return np.nan
    try: return conv(v.split(";")[0].split(",")[0], 0) if conv is int else conv(v.split(";")[0].split(",")[0])
    except Exception: return np.nan


def ints(v):
    if not isinstance(v, str) or v == "": return []
    out = []
    for x in v.replace(",", ";").split(";"):
        try: out.append(int(x, 0))
        except Exception: pass
    return out


def main(run):
    global SRV_PORT
    try: SRV_PORT = int(json.load(open(f"{run}/config.json")).get("srv_port", SRV_PORT))  # direct (no-relay) runs
    except FileNotFoundError: pass
    cmd = ["tshark", "-r", f"{run}/capture.pcap", "-o", f"tls.keys_list:", "-d", f"tcp.port=={SRV_PORT},tls", "-T", "fields",
           "-E", "separator=\t", "-E", "occurrence=a", "-E", "aggregator=;"] + sum([["-e", f] for f in FIELDS], [])
    txt = subprocess.run(cmd, capture_output=True, text=True).stdout
    P = pd.read_csv(io.StringIO(txt), sep="\t", names=FIELDS, dtype=str, keep_default_na=False, quoting=3)
    P["t"] = P["frame.time_relative"].astype(float); P["len"] = P["tcp.len"].replace("", "0").astype(int)
    P["c2s"] = P["tcp.dstport"].astype(int) == SRV_PORT
    P["cport"] = np.where(P.c2s, P["tcp.srcport"], P["tcp.dstport"]).astype(int)
    rows = []
    for sid, g in P.groupby("tcp.stream", sort=False):
        g = g.sort_values("t"); c = g[g.c2s]; s = g[~g.c2s]
        hs_types = g["tls.handshake.type"]
        has = lambda k: hs_types.apply(lambda v: str(k) in v.replace(",", ";").split(";"))
        ch_rows = g[g.c2s & has(1)]
        sh_rows = g[~g.c2s & has(2)]
        r = dict(cport=int(g.cport.iloc[0]), t_first=float(g["frame.time_epoch"].astype(float).min()), n_pkts=len(g), c2s_bytes=int(c.len.sum()), s2c_bytes=int(s.len.sum()),
                 duration_ms=1e3 * (g.t.max() - g.t.min()), retrans=int((g["tcp.analysis.retransmission"] != "").sum()),
                 dup_ack=int((g["tcp.analysis.duplicate_ack"] != "").sum()), n_rst=int((g["tcp.flags.reset"] == "1").sum()),
                 n_client_hello=len(ch_rows))
        if len(ch_rows):
            ch = ch_rows.iloc[0]
            r["ch_group"] = first(ch["tls.handshake.extensions_key_share_group"])
            r["ch_keyshare_len"] = first(ch["tls.handshake.extensions_key_share_key_exchange_length"])
            hl = ints(ch["tls.handshake.length"]); r["ch_len"] = hl[0] if hl else np.nan
            t_ch = ch.t
            # server flight: first-transmission server payload from the (last) ServerHello segment's flight start
            # until the client's next NEW (non-retransmitted) payload-bearing packet. Retransmissions are excluded
            # on both sides (fix applied 9 Oct before any model was run: a retransmitted ClientHello segment had
            # been taken as the client's next flight).
            t_last_ch = ch_rows.t.max()
            c_new = c[(c.len > 0) & (c["tcp.analysis.retransmission"] == "")]
            s_new = s[(s.len > 0) & (s["tcp.analysis.retransmission"] == "")]
            t_sh = sh_rows.t.max() if len(sh_rows) else t_last_ch
            t_start_flight = s_new[(s_new.t > t_last_ch) & (s_new.t <= t_sh)].t.min() if len(sh_rows) else t_last_ch
            nxt = c_new[c_new.t > t_sh]
            t_cf = nxt.t.min() if len(nxt) else g.t.max()
            fl = s_new[(s_new.t > t_last_ch) & (s_new.t <= t_cf)]
            if len(sh_rows) and not np.isnan(t_start_flight): fl = fl[fl.t >= t_start_flight]
            r["srv_flight_bytes"] = int(fl.len.sum())
            r["hs_ms"] = 1e3 * (t_cf - t_ch)
        if len(sh_rows):
            sh = sh_rows.iloc[-1]
            r["sh_group"] = first(sh["tls.handshake.extensions_key_share_group"])
            r["tls_version"] = first(sh["tls.handshake.extensions.supported_version"])
            rl = ints(sh["tls.record.length"]); r["srv_first_rec_len"] = rl[0] if rl else np.nan
        ct = ";".join(g["tls.record.content_type"])
        r["alert"] = int("21" in ct.split(";")); r["app_data_records"] = sum(1 for x in ct.split(";") if x == "23")
        gaps = np.diff(g.t.to_numpy()) * 1e3
        r.update(gap_mean_ms=gaps.mean() if len(gaps) else 0, gap_std_ms=gaps.std() if len(gaps) else 0,
                 gap_max_ms=gaps.max() if len(gaps) else 0)
        r["gap_cv"] = r["gap_std_ms"] / r["gap_mean_ms"] if r["gap_mean_ms"] else 0
        sizes = g.len[g.len > 0].to_numpy()
        if len(sizes):
            _, cnt = np.unique(sizes, return_counts=True); p = cnt / cnt.sum(); r["size_entropy"] = float(-(p * np.log2(p)).sum())
        rows.append(r)
    F = pd.DataFrame(rows)
    M = pd.read_json(f"{run}/sessions.jsonl", lines=True)
    # ports are reused: match each session to the stream with the same client port that starts inside its time window
    M = M.sort_values("t_start"); F = F.sort_values("t_first")
    D = pd.merge_asof(M, F, left_on="t_start", right_on="t_first", left_by="cli_sport", right_by="cport",
                      direction="forward", tolerance=5.0)
    ok = D.t_first.notna() & (D.t_first <= D.t_end + 0.5)
    D.loc[~ok, F.columns.drop("cport")] = np.nan
    assert not D[ok].duplicated(["cport", "t_first"]).any(), "a stream matched two sessions"
    D = D.sort_values("sid")
    D.to_csv(f"{run}/features.csv", index=False)
    print(f"{len(M)} sessions, {len(F)} streams, unmatched sessions: {D.cport.isna().sum()}")


if __name__ == "__main__":
    main(sys.argv[1])
