"""
m3_features.py -- Mission 3: features on the board.

    python m3_features.py plot                                    # NumPy log-mel of one clip per class (no board)
    python m3_features.py board --port COM7 --kind usb --tag starter_usb      # 10 s, speed=1, features on
    python m3_features.py board --port COM5 --kind com --tag starter_com
          ... upload our sketch with the fast features.h, then ...
    python m3_features.py board --port COM7 --kind usb --tag fft_usb
    python m3_features.py maxspeed --port COM7 --kind usb --feat 0     # fastest speed, features off (pipe limit)
    python m3_features.py maxspeed --port COM7 --kind usb --feat 1     # fastest speed, features on
    python m3_features.py variants --port COM7 --kind usb              # 30/20 vs 25/10 ms, 40 log-mel vs 13 MFCC

`board` compares every frame with NumPy run on the SAME quantised samples (what the board saw),
prints compute time against the budget, and plots the lag. Results: results/m3_<tag>.npz/.png
"""
import argparse
import csv

import numpy as np

import common as C


def plot(_a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X = C.all_clips(16000, True)
    st = C.feat_settings(16000)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True, constrained_layout=True)
    for ax, (ci, cl) in zip(axs.flat, enumerate(C.CLASSES)):
        cid = ci * C.CLIPS_PER_CLASS
        F = C.features(X[cid], 16000, **st)
        im = ax.imshow(F.T, origin="lower", aspect="auto", vmin=-110, vmax=-10, cmap="magma",
                       extent=[0, F.shape[0] * st["hop"] / 16000, 0, st["mels"]])
        ax.set_title(f"{cl}  (clip {cid})")
    for ax in axs[1]:
        ax.set_xlabel("time (s)")
    axs[0, 0].set_ylabel("mel band"); axs[1, 0].set_ylabel("mel band")
    fig.colorbar(im, ax=axs, label="dB", shrink=0.8)
    fig.suptitle(f"Team {C.TEAM}: log-mel features (NumPy), 16 kHz, win 30 ms, hop 20 ms, 40 bands.\n"
                 "Bright line at the top = regulator whine (~6.4 kHz); at the bottom = 100 Hz mains hum.", fontsize=9)
    fig.savefig(C.RESULTS / "m3_logmel_per_class.png", dpi=150)
    print(f"saved {C.RESULTS / 'm3_logmel_per_class.png'}  ({len(F)} frames per 1-s clip)")


def compare_with_numpy(r, payload, fs, fmt, scale, st):
    """Board features vs NumPy on the same quantised samples. Frames are matched by first_sample."""
    xb = C.board_view(payload, fmt, scale)
    ref = C.features(xb, fs, **st)
    first = r["first_sample"]
    if len(first) == 0:
        return None
    k = first // st["hop"]
    good = (first % st["hop"] == 0) & (k < len(ref))
    d = np.abs(r["features"][good] - ref[k[good]])
    return dict(max_db=float(d.max()), mean_db=float(d.mean()), per_band_max=d.max(axis=0),
                frames_compared=int(good.sum()), off_grid=int((~good).sum()))


def run_board(b, seconds, speed, fs, fmt, scale, st, spp=320):
    x = C.demo_audio(seconds, fs)
    payload = C.encode(x, fmt, scale)
    r = b.stream(payload, fs=fs, fmt=fmt, scale=scale, feat=True, store="none", speed=speed,
                 samples_per_packet=spp, **st)
    return r, payload


def board(a):
    st = C.feat_settings(a.fs, a.win_ms, a.hop_ms, a.mels, a.mfcc)
    b = C.connect(a.port, a.kind, a.baud)
    try:
        r, payload = run_board(b, a.seconds, a.speed, a.fs, a.fmt, a.scale, st)
    finally:
        C.disconnect(b)
    bd = r["board"] or {}
    budget_us = st["hop"] / a.fs * 1e6 / max(a.speed, 1e-9) if a.speed else float("nan")
    us = r["compute_us"]
    print(f"\n{a.tag}: {a.kind} port, {a.seconds} s at speed={a.speed}, {a.fs} Hz {a.fmt}, {st}")
    print(f"  frames: expected {r['expected_features']}, received {len(us)}, lost {r['lost_features']} "
          f"(on the way back: {r.get('lost_on_way_back', '?')}), bad_crc_back {r['bad_crc_back']}")
    print(f"  board: frames_ok={bd.get('frames_ok')} seq_gaps={bd.get('seq_gaps')} bad_crc={bd.get('bad_crc')} "
          f"uart_errors={bd.get('uart_errors')} why={bd.get('why')}")
    if len(us):
        print(f"  compute per frame: mean {us.mean():,.0f} us, max {us.max():,.0f} us; budget (one hop) {budget_us:,.0f} us "
              f"-> {'KEEPS UP' if us.mean() < budget_us else 'TOO SLOW'} ({us.mean()/budget_us*100:.0f}% of budget)")
    if len(r["lag_s"]):
        lag = r["lag_s"]
        print(f"  lag: first {lag[0]*1000:.0f} ms, last {lag[-1]*1000:.0f} ms, max {lag.max()*1000:.0f} ms "
              f"-> {'grows: the board is falling behind' if lag[-1] - lag[0] > 0.2 else 'steady'}")
    cmp = compare_with_numpy(r, payload, a.fs, a.fmt, a.scale, st)
    if cmp:
        print(f"  vs NumPy on the same quantised samples: max |diff| {cmp['max_db']:.4f} dB, mean {cmp['mean_db']:.5f} dB "
              f"over {cmp['frames_compared']} frames -> {'PASS' if cmp['max_db'] <= 0.05 else 'FAIL'} (limit 0.05 dB)")
    np.savez(C.RESULTS / f"m3_{a.tag}.npz", features=r["features"], first_sample=r["first_sample"],
             compute_us=r["compute_us"], lag_s=r["lag_s"], board=str(bd), settings=str(st),
             per_band_max=cmp["per_band_max"] if cmp else [])
    with open(C.RESULTS / "m3_runs.csv", "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["tag", "kind", "speed", "fs", "fmt", "win", "hop", "nfft", "out", "mean_us", "max_us",
                        "budget_us", "lag_first_ms", "lag_last_ms", "lost_features", "seq_gaps", "uart_errors", "max_diff_db"])
        w.writerow([a.tag, a.kind, a.speed, a.fs, a.fmt, st["win"], st["hop"], st["nfft"], a.mfcc or a.mels,
                    round(float(us.mean())) if len(us) else "", int(us.max()) if len(us) else "", round(budget_us),
                    round(r["lag_s"][0] * 1000) if len(r["lag_s"]) else "", round(r["lag_s"][-1] * 1000) if len(r["lag_s"]) else "",
                    r["lost_features"], bd.get("seq_gaps"), bd.get("uart_errors"), round(cmp["max_db"], 5) if cmp else ""])
    if len(r["lag_s"]):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        t = r["first_sample"] / a.fs
        ax[0].plot(t, r["lag_s"] * 1000, ".", ms=3); ax[0].set_xlabel("audio time of frame (s)"); ax[0].set_ylabel("lag (ms)")
        ax[0].set_title(f"{a.tag}: how late each frame arrived"); ax[0].grid(alpha=0.3)
        ax[1].plot(t, us / 1000, ".", ms=3); ax[1].axhline(budget_us / 1000, color="r", ls="--", label="budget = one hop")
        ax[1].set_xlabel("audio time of frame (s)"); ax[1].set_ylabel("compute per frame (ms)"); ax[1].legend(); ax[1].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(C.RESULTS / f"m3_{a.tag}.png", dpi=150)
        print(f"  saved results/m3_{a.tag}.npz and .png")


def maxspeed(a):
    st = C.feat_settings(a.fs)
    speeds = a.speeds or [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    b = C.connect(a.port, a.kind, a.baud)
    rows = []
    try:
        for sp in speeds:
            x = C.demo_audio(a.seconds, a.fs)
            payload = C.encode(x, "i16")
            r = b.stream(payload, fs=a.fs, fmt="i16", feat=bool(a.feat), store="none", speed=sp, **st)
            bd = r["board"] or {}
            lag = r["lag_s"]
            growing = bool(a.feat) and len(lag) > 5 and (lag[-1] - np.median(lag[:5])) > 0.2
            loss = (bd.get("seq_gaps", 1) or bd.get("bad_crc", 1) or bd.get("uart_errors", 0)
                    or (a.feat and (r["lost_features"] or r["bad_crc_back"])))
            pace = r["send_seconds"] <= 1.1 * r["audio_seconds"] / sp
            ok = (not loss) and (not growing) and pace
            rows.append(dict(speed=sp, feat=a.feat, send_s=round(r["send_seconds"], 2), target_s=round(r["audio_seconds"] / sp, 2),
                             seq_gaps=bd.get("seq_gaps"), uart_errors=bd.get("uart_errors"), lost_features=r["lost_features"],
                             lag_last_ms=round(lag[-1] * 1000) if len(lag) else "", ok="yes" if ok else "NO"))
            print(f"  speed {sp}: {'ok' if ok else 'FAILS'}  {rows[-1]}")
            if not ok:
                break
    finally:
        C.disconnect(b)
    C.table(rows)
    good = [r_["speed"] for r_ in rows if r_["ok"] == "yes"]
    print(f"\nfastest speed that keeps up with nothing lost: {max(good) if good else 'none'} x real time "
          f"({'features ON' if a.feat else 'features OFF'}, {a.kind} port)")
    with open(C.RESULTS / "m3_maxspeed.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind"] + list(rows[0].keys()))
        if f.tell() == 0:
            w.writeheader()
        for r_ in rows:
            w.writerow(dict(kind=a.kind, **r_))


def variants(a):
    configs = [("30/20 ms, 40 log-mel", 30, 20, 40, 0), ("25/10 ms, 40 log-mel", 25, 10, 40, 0),
               ("30/20 ms, 13 MFCC", 30, 20, 40, 13), ("25/10 ms, 13 MFCC", 25, 10, 40, 13)]
    b = C.connect(a.port, a.kind, a.baud)
    rows = []
    try:
        for name, w_ms, h_ms, mels, mfcc in configs:
            st = C.feat_settings(16000, w_ms, h_ms, mels, mfcc)
            r, payload = run_board(b, a.seconds, 1.0, 16000, "i16", 1.0, st)
            us = r["compute_us"]
            fps = 16000 / st["hop"]
            cmp = compare_with_numpy(r, payload, 16000, "i16", 1.0, st)
            rows.append(dict(setting=name, win=st["win"], hop=st["hop"], values=mfcc or mels, mean_us=round(float(us.mean())),
                             budget_us=round(st["hop"] / 16000 * 1e6), frames_per_s=fps,
                             back_Bps=round(fps * C.frame_bytes_back(mfcc or mels)), lost=r["lost_features"],
                             max_diff_db=round(cmp["max_db"], 4) if cmp else ""))
            print(f"  {rows[-1]}")
    finally:
        C.disconnect(b)
    C.table(rows)
    with open(C.RESULTS / "m3_variants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("plot")
    p = sub.add_parser("board"); C.add_port_args(p)
    p.add_argument("--tag", required=True, help="name for this run, e.g. starter_usb or fft_com")
    p.add_argument("--seconds", type=float, default=10); p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--fs", type=int, default=16000); p.add_argument("--fmt", default="i16"); p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--win-ms", type=float, default=30); p.add_argument("--hop-ms", type=float, default=20)
    p.add_argument("--mels", type=int, default=40); p.add_argument("--mfcc", type=int, default=0)
    p = sub.add_parser("maxspeed"); C.add_port_args(p)
    p.add_argument("--feat", type=int, default=1); p.add_argument("--seconds", type=float, default=6)
    p.add_argument("--fs", type=int, default=16000); p.add_argument("--speeds", type=float, nargs="*")
    p = sub.add_parser("variants"); C.add_port_args(p); p.add_argument("--seconds", type=float, default=6)
    a = ap.parse_args()
    {"plot": plot, "board": board, "maxspeed": maxspeed, "variants": variants}[a.what](a)


if __name__ == "__main__":
    main()
