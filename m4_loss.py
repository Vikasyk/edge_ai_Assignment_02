"""
m4_loss.py -- Mission 4: nothing lost (loss accounting, labelled dataset, data card).

    python m4_loss.py predict                                                  # counts for all 144 clips
    python m4_loss.py run  --port COM7 --kind usb --tag full_usb               # all 144 clips at speed=1
    python m4_loss.py run  --port COM7 --kind usb --tag skip_starter --skip 10 11 200 --seconds 10   (STARTER sketch;
                                                    it is slow, so only 10 clips)
    python m4_loss.py run  --port COM7 --kind usb --tag skip_fixed   --skip 10 11 200   (with OUR sketch)
    python m4_loss.py sweep --port COM5 --kind com --baud 2000000              # raise speed until data goes missing
    python m4_loss.py sweep --port COM7 --kind usb
    python m4_loss.py dataset --tag full_usb                                   # labelled dataset + data card numbers

Options for run: --speed 1 --fs 16000 --fmt i16 --scale 1.0 --spp 320 --store psram|none --no-filter
`run` saves results/m4_<tag>.npz (everything the board sent back) and m4_<tag>.json (every count).
"""
import argparse
import csv
import time

import numpy as np

import common as C


def predict(a):
    st = C.feat_settings(a.fs)
    n = C.N_CLIPS * a.fs
    packets = int(np.ceil(n / a.spp))
    frames = C.n_frames(n, st["win"], st["hop"])
    per_clip = C.n_frames(a.fs, st["win"], st["hop"])
    straddle = frames - C.N_CLIPS * per_clip
    print(f"all {C.N_CLIPS} clips at {a.fs} Hz, {a.spp} samples per packet, win {st['win']} hop {st['hop']}:")
    C.table([
        dict(what="samples", count=n, how=f"{C.N_CLIPS} x {a.fs}"),
        dict(what="data packets", count=packets, how=f"{n} / {a.spp}"),
        dict(what="frames_ok on board", count=packets + 1, how="data packets + the END frame"),
        dict(what="bytes of audio (i16)", count=2 * n, how="2 per sample"),
        dict(what="bytes on the wire (i16)", count=2 * n + C.OVERHEAD * (packets + 1), how="+13 per packet"),
        dict(what="feature frames", count=frames, how=f"1 + ({n} - {st['win']}) // {st['hop']}"),
        dict(what="frames inside one clip", count=per_clip, how=f"1 + ({a.fs} - {st['win']}) // {st['hop']}"),
        dict(what="frames straddling 2 clips", count=straddle, how="one per boundary"),
        dict(what="clean labelled frames", count=C.N_CLIPS * per_clip, how=f"{per_clip} per clip"),
        dict(what="clean frames per class", count=C.CLIPS_PER_CLASS * per_clip, how=f"24 clips x {per_clip}"),
    ], ["what", "count", "how"])
    if a.skip:
        lost = set()
        for s in a.skip:
            lo, hi = s * a.spp, (s + 1) * a.spp
            for k in range(frames):
                if k * st["hop"] < hi and k * st["hop"] + st["win"] > lo:
                    lost.add(k)
        print(f"\nskipping packets {a.skip}: {len(a.skip) * a.spp} samples never arrive; frames touching them: "
              f"{sorted(lost)} -> with our fix exactly {len(lost)} frames are missing")


def account(r, payload_len, fs, fmt, st, skip, spp):
    """Every count in one place. Returns (rows for printing, dict for saving)."""
    bd = r["board"] or {}
    bps = C.FMT_BYTES[fmt]
    n = payload_len // bps
    packets_total = int(np.ceil(n / spp))
    first = r["first_sample"]
    expected = C.n_frames(n, st["win"], st["hop"])
    grid = first // st["hop"]
    on_grid = bool(np.all(first % st["hop"] == 0)) if len(first) else True
    missing = sorted(set(range(expected)) - set(grid.tolist()))
    fseq = r["frame_numbers"]
    back_gaps = int(fseq.max() + 1 - len(fseq)) if len(fseq) else 0
    rows = [
        dict(check="data packets sent (laptop)", value=r["packets_sent"], expect=packets_total - len(skip)),
        dict(check="frames_ok (board, incl. END)", value=bd.get("frames_ok"), expect=packets_total - len(skip) + 1),
        dict(check="seq_gaps (board)", value=bd.get("seq_gaps"), expect=len(skip)),
        dict(check="bad_crc (board)", value=bd.get("bad_crc"), expect=0),
        dict(check="dup (board)", value=bd.get("dup"), expect=0),
        dict(check="uart_errors (board)", value=bd.get("uart_errors"), expect=0),
        dict(check="samples received (board)", value=bd.get("samples"), expect=n - sum(min(spp, n - s * spp) for s in skip)),
        dict(check="lost_samples (board, our sketch)", value=bd.get("lost_samples", "n/a (starter)"), expect=sum(min(spp, n - s * spp) for s in skip)),
        dict(check="feature frames expected", value=expected, expect=""),
        dict(check="feature frames received", value=len(first), expect=""),
        dict(check="features the board says it sent", value=bd.get("features"), expect=len(first)),
        dict(check="frames lost on the way back (F seq gaps)", value=back_gaps, expect=0),
        dict(check="bad_crc on the way back (laptop)", value=r["bad_crc_back"], expect=0),
        dict(check="every first_sample on the hop grid", value=on_grid, expect=True),
        dict(check="missing frames (grid index)", value=str(missing[:15]) + (" ..." if len(missing) > 15 else ""), expect=""),
    ]
    return rows, dict(board=bd, expected_features=expected, received=len(first), missing_frames=missing,
                      back_gaps=back_gaps, on_grid=on_grid, n_samples=n, packets_total=packets_total, skip=list(skip))


def alignment_check(r, payload, fmt, scale, fs, st):
    """Is every frame's first_sample TRUE? Recompute NumPy features at the claimed position and compare.
       If a lost packet shifted the count, frames after it will not match (tens of dB off)."""
    xb = C.board_view(payload, fmt, scale)
    first = r["first_sample"]
    if not len(first):
        return 0, 0.0
    idx = first[:, None] + np.arange(st["win"])[None, :]
    ok = idx[:, -1] < len(xb)
    ref = np.full_like(r["features"], np.nan)
    if ok.any():
        fr = xb[idx[ok]].astype(np.float64) * np.hanning(st["win"])
        P = np.abs(np.fft.rfft(fr, st["nfft"], axis=1)) ** 2 / st["nfft"]
        M = 10 * np.log10(np.maximum(P @ C.mel_filterbank(fs, st["nfft"], st["mels"]).T, 1e-10))
        if st["mfcc"]:
            M = M @ C.dct_matrix(st["mfcc"], st["mels"]).T
        ref[ok] = M
    d = np.nanmax(np.abs(r["features"] - ref), axis=1)
    d[np.isnan(d)] = np.inf
    bad = int(np.sum(d > 0.05))
    return bad, float(np.nanmax(d[np.isfinite(d)])) if np.isfinite(d).any() else float("inf")


def run(a):
    st = C.feat_settings(a.fs)
    x = C.stream_audio(a.fs, antialias=not a.no_filter)
    if a.seconds:                                   # only the first N clips (the slow starter sketch needs this)
        x = x[: int(a.seconds) * a.fs]
    payload = C.encode(x, a.fmt, a.scale)
    print(f"streaming {'all ' + str(C.N_CLIPS) if not a.seconds else 'the first ' + str(int(a.seconds))} clips ({len(x)/a.fs:.0f} s of audio) at speed={a.speed} on the {a.kind} port"
          f"{' skipping packets ' + str(a.skip) if a.skip else ''} ...")
    b = C.connect(a.port, a.kind, a.baud)
    try:
        t = time.perf_counter()
        r = b.stream(payload, fs=a.fs, fmt=a.fmt, scale=a.scale, feat=True, store=a.store, speed=a.speed,
                     samples_per_packet=a.spp, skip=tuple(a.skip), **st)
        wall = time.perf_counter() - t
        if a.save:                                  # live run: keep the recording through a power cut
            if a.store == "none":
                print("  --save needs --store psram (or sram)")
            else:
                import zlib
                print("  SAVE to flash (can take a minute)...")
                s = b.save()
                crc_sent = zlib.crc32(payload)
                print(f"  OK SAVE n={s.get('n'):,} in {s.get('us', 0)/1e6:.1f} s, board crc {s.get('crc', 0):08x}, "
                      f"ours {crc_sent:08x} -> {'MATCH' if s.get('crc') == crc_sent else 'DIFFERENT (packets were lost?)'}")
                C.save_json(C.RESULTS / "m2_sent.json", dict(fs=a.fs, fmt=a.fmt, scale=a.scale, n=len(payload), crc=crc_sent,
                                                             time=time.strftime("%Y-%m-%d %H:%M:%S"), from_run=a.tag))
                print("  now unplug, replug and run:  python m2_storage.py check --port ... --kind ... --full")
    finally:
        C.disconnect(b)
    rows, acc = account(r, len(payload), a.fs, a.fmt, st, a.skip, a.spp)
    bad, worst = alignment_check(r, payload, a.fmt, a.scale, a.fs, st)
    rows.append(dict(check="frames whose features do NOT match their first_sample", value=bad, expect=0))
    print(f"\nACCOUNTING for {a.tag}  ({wall:.1f} s)")
    C.table(rows, ["check", "value", "expect"])
    if bad:
        print(f"  -> {bad} frames carry a wrong first_sample (worst {worst:.1f} dB off): a lost packet shifted the count."
              " Their labels would be WRONG.")
    lab = C.label_frames(r["first_sample"], a.fs, st["win"])
    np.savez(C.RESULTS / f"m4_{a.tag}.npz", features=r["features"], first_sample=r["first_sample"],
             frame_numbers=r["frame_numbers"], compute_us=r["compute_us"], lag_s=r["lag_s"],
             clip_id=lab["clip_id"], straddle=lab["straddle"], label=lab["label"])
    C.save_json(C.RESULTS / f"m4_{a.tag}.json", dict(
        tag=a.tag, kind=a.kind, port=a.port, baud=a.baud, speed=a.speed, fs=a.fs, fmt=a.fmt, scale=a.scale, spp=a.spp,
        antialias=not a.no_filter, store=a.store, features=st, wall_s=wall, misaligned_frames=bad,
        send_seconds=r["send_seconds"], audio_seconds=r["audio_seconds"], lost_features=r["lost_features"],
        mean_compute_us=float(r["compute_us"].mean()) if len(r["compute_us"]) else None, **acc))
    print(f"saved results/m4_{a.tag}.npz and .json")


def sweep(a):
    st = C.feat_settings(16000)
    speeds = a.speeds or [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    rows = []
    b = C.connect(a.port, a.kind, a.baud)
    try:
        for sp in speeds:
            x = C.demo_audio(a.seconds, 16000)
            payload = C.encode(x, "i16")
            r = b.stream(payload, fs=16000, fmt="i16", feat=True, store="none", speed=sp, **st)
            bd = r["board"] or {}
            lost = dict(seq_gaps=bd.get("seq_gaps", "?"), bad_crc=bd.get("bad_crc", "?"), uart_errors=bd.get("uart_errors", "?"),
                        lost_features=r["lost_features"], bad_crc_back=r["bad_crc_back"])
            zero = all(v == 0 for v in lost.values())
            rows.append(dict(speed=sp, **lost, send_s=round(r["send_seconds"], 2), zero_loss="yes" if zero else "NO"))
            print(f"  {rows[-1]}")
            if not zero:
                break
    finally:
        C.disconnect(b)
    C.table(rows)
    ok = [r_["speed"] for r_ in rows if r_["zero_loss"] == "yes"]
    print(f"\nfastest zero-loss speed on the {a.kind} port{' at ' + str(a.baud) + ' baud' if a.baud else ''}: "
          f"{max(ok) if ok else 'none'} x real time")
    with open(C.RESULTS / "m4_sweep.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "baud"] + list(rows[0].keys()))
        if f.tell() == 0:
            w.writeheader()
        for r_ in rows:
            w.writerow(dict(kind=a.kind, baud=a.baud, **r_))


def dataset(a):
    src = C.RESULTS / f"m4_{a.tag}.npz"
    meta = C.load_json(C.RESULTS / f"m4_{a.tag}.json")
    d = np.load(src, allow_pickle=False)
    st = meta["features"]
    first = d["first_sample"]
    lab = C.label_frames(first, meta["fs"], st["win"])
    keep = ~lab["straddle"] & (lab["clip_id"] >= 0) & (lab["clip_end"] < C.N_CLIPS)
    out = C.RESULTS / f"dataset_team{C.TEAM}_{a.tag}.npz"
    np.savez(out, features=d["features"][keep].astype(np.float32), label=lab["label"][keep],
             label_id=np.array([C.CLASSES.index(s) for s in lab["label"][keep]]), clip_id=lab["clip_id"][keep],
             first_sample=first[keep], classes=np.array(C.CLASSES),
             settings=np.array(str(dict(team=C.TEAM, fs=meta["fs"], fmt=meta["fmt"], scale=meta["scale"],
                                        antialias=meta["antialias"], **st))))
    per_class = {cl: int(np.sum(lab["label"][keep] == cl)) for cl in C.CLASSES}
    per_clip = C.n_frames(meta["fs"], st["win"], st["hop"])
    print(f"dataset saved: {out}")
    print(f"  frames kept {int(keep.sum())}, dropped {int((~keep).sum())} straddling two clips")
    C.table([dict(cls=k, frames=v, expected=C.CLIPS_PER_CLASS * per_clip) for k, v in per_class.items()])
    incomplete = [int(c) for c in range(C.N_CLIPS) if np.sum(lab["clip_id"][keep] == c) < per_clip]
    print(f"  clips with fewer than {per_clip} frames (lost data): {incomplete or 'none'}")
    nums = dict(tag=a.tag, kept=int(keep.sum()), dropped_straddle=int((~keep).sum()), per_class=per_class,
                incomplete_clips=incomplete, **{k: meta[k] for k in ("kind", "speed", "fs", "fmt", "scale", "spp", "antialias")},
                features=st, board=meta["board"], missing_frames=meta["missing_frames"], back_gaps=meta["back_gaps"])
    C.save_json(C.RESULTS / f"data_card_numbers_{a.tag}.json", nums)
    write_card(nums)


def write_card(n):
    st = n["features"]
    bd = n["board"]
    card = f"""# Data card: Team {C.TEAM} (Parallax) doorbell keyword features

## Source
- 144 one-second clips from `team_audio.py`, team {C.TEAM}: 24 each of on, off, stop, go, _unknown, _silence.
- Words are synthetic speech (a speech synthesiser in many voices and accents), placed at a random time in each clip.
- Every clip has our doorbell's simulated room: room noise, 100 Hz mains hum and a regulator whine near 6.4 kHz.

## How it was recorded
- Laptop -> ESP32-S3-DevKitC-1 N16R8 over the {n['kind'].upper()} port, speed = {n['speed']} x real time, {n['spp']} samples per packet.
- Sampling {n['fs']} Hz, anti-alias filter {'on' if n['antialias'] else 'OFF'}, format {n['fmt']}, scale S = {n['scale']}.
- Features computed ON THE BOARD as the audio arrived: Hann window {st['win']} samples, hop {st['hop']}, nfft {st['nfft']},
  {st['mels']} HTK mel bands 20 Hz to fs/2, 10*log10(max(band, 1e-10)){', ' + str(st['mfcc']) + ' MFCC' if st['mfcc'] else ''}.

## What is in the file
- `features` ({n['kept']} frames x {st['mfcc'] or st['mels']} values, dB), `label`, `label_id`, `clip_id`, `first_sample`.
- Frames per class: {', '.join(f'{k} {v}' for k, v in n['per_class'].items())}.
- {n['dropped_straddle']} frames that straddle two clips were dropped (their window holds the end of one clip and the start of the next).

## What was lost and how we know
- Board counted: frames_ok {bd.get('frames_ok')}, seq_gaps {bd.get('seq_gaps')}, bad_crc {bd.get('bad_crc')}, dup {bd.get('dup')},
  uart_errors {bd.get('uart_errors')}, lost_samples {bd.get('lost_samples', 'n/a')}.
- Feature frames missing (grid index): {n['missing_frames'][:20] or 'none'}; lost on the way back: {n['back_gaps']}.
- Clips with fewer frames than normal: {n['incomplete_clips'] or 'none'}.
- Sequence numbers find missing packets; CRCs find damaged ones; first_sample is the true stream position even after a gap
  (our sketch jumps over missing packets), and we checked every frame against NumPy at its first_sample.

## Known problems
- TODO (team): robotic synthetic voices; some clips hard to hear; the whine sits in the top mel bands of every frame;
  only 24 clips per class; one simulated room.

## Do not use it for
- TODO (team): real human speech or real rooms without re-recording; speaker identification; judging accuracy on
  another doorbell (different room, different whine frequency).
"""
    path = C.TEAM_DIR / "data_card.md"
    path.write_text(card)
    print(f"  data card draft written: {path}  (fill in the TODO lines in your own words)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("predict"); p.add_argument("--fs", type=int, default=16000); p.add_argument("--spp", type=int, default=320)
    p.add_argument("--skip", type=int, nargs="*", default=[])
    p = sub.add_parser("run"); C.add_port_args(p)
    p.add_argument("--tag", required=True); p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--fs", type=int, default=16000); p.add_argument("--fmt", default="i16"); p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--spp", type=int, default=320); p.add_argument("--skip", type=int, nargs="*", default=[])
    p.add_argument("--store", default="psram", choices=["none", "sram", "psram"]); p.add_argument("--no-filter", action="store_true")
    p.add_argument("--seconds", type=int, default=0, help="only stream the first N clips (0 = all 144)")
    p.add_argument("--save", action="store_true", help="after streaming, SAVE the stored recording to flash")
    p = sub.add_parser("sweep"); C.add_port_args(p); p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--speeds", type=float, nargs="*")
    p = sub.add_parser("dataset"); p.add_argument("--tag", required=True)
    a = ap.parse_args()
    {"predict": predict, "run": run, "sweep": sweep, "dataset": dataset}[a.what](a)


if __name__ == "__main__":
    main()
