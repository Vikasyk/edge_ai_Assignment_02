"""
m1_pipe.py -- Mission 1: the pipe (data rate and data type).

    python m1_pipe.py predict
    python m1_pipe.py speed    --port COM5 --kind com                  # 115200, 921600, 2000000 baud
    python m1_pipe.py speed    --port COM7 --kind usb                  # same bauds: USB should not care
    python m1_pipe.py packets  --port COM5 --kind com --baud 2000000   # samples_per_packet 8, 64, 320, 1024
    python m1_pipe.py packets  --port COM7 --kind usb
    python m1_pipe.py realtime --port COM5 --kind com --baud 115200    # can it keep up at speed=1?
    python m1_pipe.py realtime --port COM5 --kind com --baud 921600
    python m1_pipe.py realtime --port COM7 --kind usb
    python m1_pipe.py plot                                             # graphs + tables from the CSV

Every run appends rows to results/m1_runs.csv, so you can run things again and nothing is lost.
How we measure speed: the board's own clock (summary "ms" = first byte in to last frame in), NOT the
laptop's send time. pyserial's write() returns when Windows has the bytes in its buffer, which can be
long before they reach the board, so the laptop's number is too optimistic. We log both to show this.
"""
import argparse
import csv
import time

import numpy as np

import common as C

CSV_PATH = C.RESULTS / "m1_runs.csv"
COLS = ["time", "test", "kind", "port", "baud", "fs", "fmt", "spp", "speed", "run", "warmup",
        "audio_s", "wire_bytes", "board_ms", "board_Bps", "laptop_Bps", "send_s",
        "packets", "frames_ok", "seq_gaps", "bad_crc", "uart_errors", "ok", "keeps_up"]
COMBOS = [(16000, "f32"), (16000, "i16"), (16000, "i8"), (8000, "i16"), (8000, "i8")]


def wire_rate(fs, fmt, spp=320):
    """Bytes per second on the wire for real-time audio: samples + 13 bytes per packet."""
    raw = fs * C.FMT_BYTES[fmt]
    return raw + (fs / spp) * C.OVERHEAD


def predict(_args):
    print("\nPREDICTION 1 -- bytes per second of the audio itself, and on the wire (320 samples per packet)")
    rows = []
    for fs, fmt in COMBOS:
        rows.append(dict(fs=fs, fmt=fmt, raw_Bps=fs * C.FMT_BYTES[fmt], packets_per_s=fs / 320,
                         wire_Bps=round(wire_rate(fs, fmt))))
    C.table(rows)
    print("\nPREDICTION 2 -- what a UART can carry: 10 bits per byte (start + 8 data + stop) -> baud / 10")
    C.table([dict(baud=b, max_Bps=b // 10,
                  fits=", ".join(f"{fs//1000}k {f}" for fs, f in COMBOS if wire_rate(fs, f) < b / 10) or "nothing")
             for b in (115200, 921600, 2000000)])
    print("\nPREDICTION 3 -- packet size: share of the wire that is audio = payload / (payload + 13)")
    C.table([dict(spp=s, payload_bytes_i16=2 * s, efficiency_pct=100 * 2 * s / (2 * s + C.OVERHEAD),
                  wire_Bps_i16_16k=round(wire_rate(16000, "i16", s))) for s in (8, 64, 320, 1024)])
    print("\nPREDICTION 4 -- features coming back (one 'F' frame per hop)")
    rows = []
    for name, fs, win_ms, hop_ms, mels, mfcc in [("30/20 ms, 40 log-mel", 16000, 30, 20, 40, 0),
                                                ("25/10 ms, 40 log-mel", 16000, 25, 10, 40, 0),
                                                ("30/20 ms, 13 MFCC", 16000, 30, 20, 40, 13)]:
        st = C.feat_settings(fs, win_ms, hop_ms, mels, mfcc)
        fps = fs / st["hop"]
        fb = C.frame_bytes_back(mfcc or mels)
        rows.append(dict(setting=name, frames_per_s=fps, bytes_per_frame=fb, back_Bps=round(fps * fb)))
    C.table(rows)
    print("  (bytes per frame = 13 overhead + 4 first_sample + 4 compute_us + 4 per feature value)\n")


def append_rows(rows):
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def one_run(b, test, kind, port, baud, fs, fmt, spp, speed, seconds, run):
    x = C.demo_audio(seconds, fs, antialias=True)
    payload = C.encode(x, fmt, 1.0)
    r = b.stream(payload, fs=fs, fmt=fmt, feat=False, store="none", speed=speed, samples_per_packet=spp)
    bd = r["board"] or {}
    wire = r["bytes_sent"] + C.OVERHEAD * (r["packets_sent"] + 1)       # + 1 for the END frame
    ms = bd.get("ms", 0) or 0
    ok = (bd.get("seq_gaps", -1) == 0 and bd.get("bad_crc", -1) == 0 and bd.get("uart_errors", 0) == 0
          and bd.get("frames_ok", -1) == r["packets_sent"] + 1)
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), test=test, kind=kind, port=port, baud=baud, fs=fs,
               fmt=fmt, spp=spp, speed=speed, run=run, warmup=int(run == 0), audio_s=round(r["audio_seconds"], 3),
               wire_bytes=wire, board_ms=ms, board_Bps=round(wire / (ms / 1000)) if ms else "",
               laptop_Bps=round(wire / r["send_seconds"]), send_s=round(r["send_seconds"], 3),
               packets=r["packets_sent"], frames_ok=bd.get("frames_ok", ""), seq_gaps=bd.get("seq_gaps", ""),
               bad_crc=bd.get("bad_crc", ""), uart_errors=bd.get("uart_errors", ""), ok=int(ok),
               keeps_up=int(ok and r["send_seconds"] <= 1.05 * r["audio_seconds"]) if speed else "")
    print(f"  {test:8s} {kind} baud={baud:>8} {fs//1000}k {fmt} spp={spp:>4} speed={speed} run {run}: "
          f"board {row['board_Bps']} B/s, laptop says {row['laptop_Bps']} B/s, ok={ok}"
          + (f", send {row['send_s']} s for {row['audio_s']} s of audio" if speed else ""))
    return row


def speed_test(args):
    bauds = args.bauds or [115200, 921600, 2000000]
    rows = []
    for baud in bauds:
        b = C.connect(args.port, args.kind, baud)
        try:
            secs = 1.0 if (args.kind == "com" and baud <= 230400) else args.seconds   # slow link: keep it short
            for run in range(args.runs):
                rows.append(one_run(b, "speed", args.kind, args.port, baud, 16000, "i16", 320, 0, secs, run))
        finally:
            C.disconnect(b)
    append_rows(rows)
    print(f"saved {len(rows)} rows to {CSV_PATH}")


def packets_test(args):
    baud = args.baud or (2000000 if args.kind == "com" else 921600)
    b = C.connect(args.port, args.kind, baud)
    rows = []
    try:
        for spp in args.spp:
            secs = min(args.seconds, 2.0) if spp <= 8 else args.seconds
            for run in range(args.runs):
                rows.append(one_run(b, "packets", args.kind, args.port, baud, 16000, "i16", spp, 0, secs, run))
    finally:
        C.disconnect(b)
    append_rows(rows)
    print(f"saved {len(rows)} rows to {CSV_PATH}")


def realtime_test(args):
    baud = args.baud or 921600
    b = C.connect(args.port, args.kind, baud)
    rows = []
    try:
        for fs, fmt in COMBOS:
            for run in range(2):                       # run 0 is a warm-up
                rows.append(one_run(b, "realtime", args.kind, args.port, baud, fs, fmt, 320, 1.0, args.seconds, run))
    finally:
        C.disconnect(b)
    append_rows(rows)
    print(f"saved {len(rows)} rows to {CSV_PATH}")


def _read():
    if not CSV_PATH.exists():
        raise SystemExit(f"no {CSV_PATH} yet -- run speed / packets / realtime first")
    with open(CSV_PATH) as f:
        return list(csv.DictReader(f))


def plot(_args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in _read() if r["warmup"] == "0" and r["board_Bps"]]

    # ---- speed vs baud
    fig, ax = plt.subplots(figsize=(7, 4.5))
    summary = []
    for kind, mark in (("com", "o-"), ("usb", "s-")):
        sel = [r for r in rows if r["test"] == "speed" and r["kind"] == kind]
        bauds = sorted({int(r["baud"]) for r in sel})
        med = [np.median([float(r["board_Bps"]) for r in sel if int(r["baud"]) == b]) for b in bauds]
        if bauds:
            ax.plot(bauds, med, mark, label=f"{kind.upper()} port (measured, median)")
        for b_, m in zip(bauds, med):
            lap = np.median([float(r["laptop_Bps"]) for r in sel if int(r["baud"]) == b_])
            summary.append(dict(port=kind, baud=b_, board_Bps=round(m), laptop_Bps=round(lap), baud_div_10=b_ // 10))
    xs = np.array([115200, 2000000])
    ax.plot(xs, xs / 10, "k--", lw=1, label="UART limit: baud / 10")
    for fs, fmt in COMBOS:
        ax.axhline(wire_rate(fs, fmt), color="grey", lw=0.6, ls=":")
        ax.text(2.05e6, wire_rate(fs, fmt), f"{fs//1000}k {fmt}", fontsize=7, va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("baud rate asked for"); ax.set_ylabel("bytes per second reaching the board")
    ax.set_title("Mission 1: speed against baud, both ports"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(C.RESULTS / "m1_speed_vs_baud.png", dpi=150)
    print("\nSPEED vs BAUD (median of the runs after the warm-up)"); C.table(summary)

    # ---- packet size
    sel = [r for r in rows if r["test"] == "packets"]
    if sel:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        out = []
        for kind, mark in (("com", "o-"), ("usb", "s-")):
            s2 = [r for r in sel if r["kind"] == kind]
            spps = sorted({int(r["spp"]) for r in s2})
            if not spps:
                continue
            wire = [np.median([float(r["board_Bps"]) for r in s2 if int(r["spp"]) == s]) for s in spps]
            audio = [w * 2 * s / (2 * s + C.OVERHEAD) for w, s in zip(wire, spps)]
            ax.plot(spps, audio, mark, label=f"{kind.upper()}: audio bytes/s")
            ax.plot(spps, wire, mark, alpha=0.35, label=f"{kind.upper()}: all bytes/s")
            out += [dict(port=kind, spp=s, wire_Bps=round(w), audio_Bps=round(a), efficiency_pct=100 * 2 * s / (2 * s + 13))
                    for s, w, a in zip(spps, wire, audio)]
        ax.axhline(32000, color="grey", ls=":", lw=1); ax.text(8, 33000, "16 kHz i16 real time", fontsize=7)
        ax.set_xscale("log"); ax.set_xlabel("samples per packet"); ax.set_ylabel("bytes per second")
        ax.set_title("Mission 1: effect of packet size (i16, speed=0)"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
        fig.tight_layout(); fig.savefig(C.RESULTS / "m1_packet_size.png", dpi=150)
        print("\nPACKET SIZE"); C.table(out)

    # ---- real-time table
    sel = [r for r in rows if r["test"] == "realtime"]
    if sel:
        out = []
        for r in sel:
            fs, fmt = int(r["fs"]), r["fmt"]
            out.append(dict(port=r["kind"], baud=r["baud"], audio=f"{fs//1000}k {fmt}", need_Bps=round(wire_rate(fs, fmt)),
                            send_s=r["send_s"], audio_s=r["audio_s"], seq_gaps=r["seq_gaps"], uart_errors=r["uart_errors"],
                            keeps_up="YES" if r["keeps_up"] == "1" else "no"))
        print("\nREAL-TIME TABLE (speed = 1)"); C.table(out)
    print(f"\nplots saved in {C.RESULTS}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("predict"); sub.add_parser("plot")
    for name in ("speed", "packets", "realtime"):
        p = sub.add_parser(name)
        C.add_port_args(p)
        p.add_argument("--seconds", type=float, default=4.0, help="audio per run")
        p.add_argument("--runs", type=int, default=4, help="runs per setting (the first is a warm-up)")
        if name == "speed":
            p.add_argument("--bauds", type=int, nargs="*")
        if name == "packets":
            p.add_argument("--spp", type=int, nargs="*", default=[8, 64, 320, 1024])
    a = ap.parse_args()
    {"predict": predict, "speed": speed_test, "packets": packets_test, "realtime": realtime_test, "plot": plot}[a.what](a)


if __name__ == "__main__":
    main()
