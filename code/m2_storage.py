"""
m2_storage.py -- Mission 2 on the board: where to keep the recording.

    python m2_storage.py info   --port COM7 --kind usb      # memory, PSRAM, flash, file-system sizes
    python m2_storage.py sram   --port COM7 --kind usb      # longest recording that fits in internal SRAM
    python m2_storage.py record --port COM7 --kind usb      # all 144 clips -> PSRAM, check CRC, then SAVE to flash
         (options: --fs 16000 --fmt i16 --scale 1.0 --no-save; try --fmt f32 to see it NOT fit in 8 MB of PSRAM)
    ... now UNPLUG BOTH CABLES, wait, plug back in ...
    python m2_storage.py check  --port COM7 --kind usb      # is the flash copy intact? did the PSRAM copy survive?
         (add --full to download the whole file and compare every byte)

`record` writes results/m2_sent.json (what we sent and its CRC) so `check` can compare after the replug.
"""
import argparse
import time
import zlib

import numpy as np

import common as C

SENT = C.RESULTS / "m2_sent.json"


def info(a):
    b = C.connect(a.port, a.kind, a.baud)
    try:
        inf = b.info()
    finally:
        C.disconnect(b)
    for k, v in inf.items():
        print(f"  {k:14s} {v:>14,}" if isinstance(v, int) else f"  {k:14s} {v}")
    if inf.get("psram_size", 0) == 0:
        print("  -> no PSRAM: Tools > PSRAM must be 'OPI PSRAM' for the N16R8 (R8 = 8 MB octal PSRAM)")
    if inf.get("flash_chip", 0) < 16 * 1024 * 1024:
        print("  -> flash_chip under 16 MB: Tools > Flash Size is still the 4 MB default (N16 = 16 MB)")
    need = C.N_CLIPS * 16000 * 2
    if inf.get("fs_total", 0) < need:
        print(f"  -> fs_total {inf.get('fs_total', 0):,} < {need:,} bytes needed for 144 s of 16 kHz int16:"
              " pick a bigger Partition Scheme")
    C.save_json(C.RESULTS / f"m2_info_{time.strftime('%H%M%S')}.json", inf)
    return inf


def try_alloc(b, nbytes):
    """Ask the board to reserve nbytes of SRAM by starting a tiny stream with store=sram."""
    payload = np.zeros(160, "<i2").tobytes()            # 10 ms of silence: we only care about the allocation
    try:
        b.stream(payload, fs=16000, fmt="i16", feat=False, store="sram", max_bytes=nbytes, speed=0)
        return True
    except RuntimeError as e:
        if "ERR alloc" in str(e):
            return False
        raise


def sram(a):
    b = C.connect(a.port, a.kind, a.baud)
    try:
        inf = b.info()
        print(f"  INFO says heap_free={inf['heap_free']:,}  heap_largest={inf['heap_largest']:,} (biggest single block)")
        lo, hi = 1024, int(inf["heap_free"])                # binary search for the biggest block we can get
        while hi - lo > 512:
            mid = (lo + hi) // 2
            if try_alloc(b, mid):
                lo = mid
            else:
                hi = mid
        print(f"  largest store=sram the board accepted: {lo:,} bytes")
        rows = [dict(audio=f"{fs//1000}k {fmt}", bytes_per_s=fs * C.FMT_BYTES[fmt], seconds=round(lo / (fs * C.FMT_BYTES[fmt]), 2))
                for fs, fmt in ((16000, "f32"), (16000, "i16"), (16000, "i8"), (8000, "i16"), (8000, "i8"))]
        C.table(rows)
        # prove it with real audio: the longest whole number of 16 kHz i16 seconds, then one second more
        secs = int(lo // 32000)
        x = C.demo_audio(secs, 16000)
        payload = C.encode(x, "i16")
        r = b.stream(payload, fs=16000, fmt="i16", feat=False, store="sram", speed=0)
        crc = b.crc("sram")
        ok = crc.get("crc") == zlib.crc32(payload) and crc.get("n") == len(payload)
        print(f"  {secs} s of 16k i16 ({len(payload):,} B) into SRAM: board crc {crc.get('crc', 0):08x} vs ours "
              f"{zlib.crc32(payload):08x} -> {'MATCH' if ok else 'DIFFERENT'}; store_full={(r['board'] or {}).get('store_full')}")
        x2 = C.demo_audio(secs + 1, 16000)
        p2 = C.encode(x2, "i16")
        print(f"  {secs + 1} s ({len(p2):,} B): fits = {try_alloc(b, len(p2))}")
        b.free()
        C.save_json(C.RESULTS / "m2_sram.json", dict(info=inf, largest_sram_store=lo, seconds_16k_i16=secs))
    finally:
        C.disconnect(b)


def record(a):
    x = C.stream_audio(a.fs, antialias=not a.no_filter)
    payload = C.encode(x, a.fmt, a.scale)
    crc_sent = zlib.crc32(payload)
    print(f"  all 144 clips at {a.fs} Hz {a.fmt} S={a.scale}: {len(payload):,} bytes, crc {crc_sent:08x}")
    b = C.connect(a.port, a.kind, a.baud)
    try:
        t = time.perf_counter()
        r = b.stream(payload, fs=a.fs, fmt=a.fmt, scale=a.scale, feat=False, store="psram", speed=0)
        bd = r["board"] or {}
        print(f"  streamed in {time.perf_counter() - t:.1f} s; board: stored={bd.get('stored')} store_full={bd.get('store_full')} "
              f"seq_gaps={bd.get('seq_gaps')} bad_crc={bd.get('bad_crc')}")
        c = b.crc("psram")
        same = c.get("crc") == crc_sent and c.get("n") == len(payload)
        print(f"  PSRAM copy: n={c.get('n'):,} crc={c.get('crc', 0):08x} -> {'MATCHES what we sent' if same else 'DIFFERENT!'}")
        C.save_json(SENT, dict(fs=a.fs, fmt=a.fmt, scale=a.scale, n=len(payload), crc=crc_sent,
                               time=time.strftime("%Y-%m-%d %H:%M:%S"), psram_match=same))
        if a.no_save:
            return
        print("  SAVE to flash (can take a minute)...")
        t = time.perf_counter()
        s = b.save()
        wall = time.perf_counter() - t
        print(f"  board: OK SAVE n={s.get('n'):,} us={s.get('us'):,} crc={s.get('crc', 0):08x}  "
              f"-> {s['n'] / (s['us'] / 1e6) / 1024:.0f} KiB/s write speed ({wall:.1f} s on the laptop clock)")
        c = b.crc("flash")
        print(f"  flash copy now: n={c.get('n'):,} crc={c.get('crc', 0):08x} -> "
              f"{'MATCHES' if c.get('crc') == crc_sent else 'DIFFERENT!'}")
        print(f"  {b.info()}")
        print("\n  Now unplug BOTH cables, wait a few seconds, plug back in, and run:  python m2_storage.py check ...")
    except RuntimeError as e:
        print(f"  board said: {e}")
        if "alloc" in str(e):
            print("  -> the recording does not fit in PSRAM (8 MB). f32 for 144 s needs 9.2 MB.")
        if "no psram" in str(e):
            print("  -> set Tools > PSRAM = OPI PSRAM and upload again")
        if "flash full" in str(e) or "filesystem" in str(e):
            print("  -> set Tools > Flash Size = 16MB and a Partition Scheme with a big file system, upload again")
    finally:
        C.disconnect(b)


def check(a):
    if not SENT.exists():
        raise SystemExit("run `record` first")
    sent = C.load_json(SENT)
    b = C.connect(a.port, a.kind, a.baud)
    try:
        inf = b.info()
        print(f"  after the replug INFO: stored={inf.get('stored')} where={inf.get('where')} fs_used={inf.get('fs_used'):,}")
        cf = b.crc("flash")
        cp = b.crc("psram")
        print(f"  flash : n={cf.get('n'):,} crc={cf.get('crc', 0):08x}  sent n={sent['n']:,} crc={sent['crc']:08x} -> "
              f"{'SURVIVED, identical' if cf.get('crc') == sent['crc'] and cf.get('n') == sent['n'] else 'NOT the same'}")
        print(f"  psram : n={cp.get('n')} -> {'gone (PSRAM forgets everything without power)' if not cp.get('n') else 'still there?!'}")
        res = dict(flash=cf, psram=cp, sent=sent)
        if a.full:
            t = time.perf_counter()
            data = b.dump("flash")
            dt = time.perf_counter() - t
            ok = zlib.crc32(data) == sent["crc"] and len(data) == sent["n"]
            print(f"  full dump: {len(data):,} bytes in {dt:.1f} s ({len(data)/dt/1024:.0f} KiB/s), "
                  f"laptop crc {zlib.crc32(data):08x} -> {'identical' if ok else 'DIFFERENT'}")
            res["dump_ok"] = ok
        C.save_json(C.RESULTS / "m2_after_replug.json", res)
    finally:
        C.disconnect(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("info", "sram", "record", "check"):
        p = sub.add_parser(name)
        C.add_port_args(p)
        if name == "record":
            p.add_argument("--fs", type=int, default=16000)
            p.add_argument("--fmt", default="i16", choices=["f32", "i16", "i8"])
            p.add_argument("--scale", type=float, default=1.0)
            p.add_argument("--no-filter", action="store_true", help="sample without the anti-alias filter")
            p.add_argument("--no-save", action="store_true", help="only stream into PSRAM, do not SAVE")
        if name == "check":
            p.add_argument("--full", action="store_true", help="also download the whole file and compare")
    a = ap.parse_args()
    {"info": info, "sram": sram, "record": record, "check": check}[a.what](a)


if __name__ == "__main__":
    main()
