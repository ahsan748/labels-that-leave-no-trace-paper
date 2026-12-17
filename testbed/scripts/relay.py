"""TCP relay that sits in front of the TLS server (inside the server namespace).

Every testbed session goes through it, so the relay itself is not a distinguishing artefact.
The impairment for the NEXT accepted connection is read from a control file (one JSON object):
  {"mode": "none"}                                  no added delay
  {"mode": "latency", "base_ms": 150, "sd_ms": 5}    fixed one-way delay (+ small noise)
  {"mode": "jitter", "base_ms": 20, "sd_ms": 40}     per-chunk random delay, order preserved
Delays are applied to each forwarded chunk in both directions.
Usage: python3 relay.py LISTEN_PORT BACKEND_PORT CONTROL_FILE
"""
import asyncio, json, random, sys, time

LISTEN, BACKEND, CTRL = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]


def read_mode():
    try:
        with open(CTRL) as f:
            return json.load(f)
    except Exception:
        return {"mode": "none"}


async def pump(reader, writer, mode):
    q = asyncio.Queue()
    last_due = 0.0

    async def sender():
        while True:
            due, data = await q.get()
            if data is None:
                break
            dt = due - time.monotonic()
            if dt > 0:
                await asyncio.sleep(dt)
            writer.write(data)
            await writer.drain()
        try:
            writer.write_eof()
        except Exception:
            pass

    task = asyncio.create_task(sender())
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            m = mode.get("mode", "none")
            d = 0.0
            if m in ("latency", "jitter"):
                d = max(0.0, random.gauss(mode.get("base_ms", 0), mode.get("sd_ms", 0))) / 1000
            due = max(time.monotonic() + d, last_due)  # preserve order
            last_due = due
            await q.put((due, data))
    except Exception:
        pass
    await q.put((0, None))
    await task


async def handle(cr, cw):
    mode = read_mode()
    try:
        sr, sw = await asyncio.open_connection("127.0.0.1", int(mode.get("backend", BACKEND)))
    except Exception:
        cw.close(); return
    await asyncio.gather(pump(cr, sw, mode), pump(sr, cw, mode))
    for w in (cw, sw):
        try:
            w.close()
        except Exception:
            pass


async def main():
    srv = await asyncio.start_server(handle, "0.0.0.0", LISTEN)
    print("RELAY READY", flush=True)
    async with srv:
        await srv.serve_forever()

asyncio.run(main())
