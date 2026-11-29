"""
m5_compare.py -- Mission 5: laptop vs board (domain shift).

    python m5_compare.py list                                            # the settings we compare
    python m5_compare.py stream --port COM7 --kind usb --setting i16_s1  # all 144 clips through the board, save features
    python m5_compare.py stream --port COM7 --kind usb --setting i8_s1
    python m5_compare.py stream --port COM7 --kind usb --setting i8_small   (--scale 0.25 by default, change with --scale)
    python m5_compare.py stream --port COM7 --kind usb --setting 8k_nofilter
    python m5_compare.py analyse                                         # differences, heat maps, classifier, summary

How the comparison works
  laptop   = NumPy features of the ORIGINAL float32 clips, one clip at a time, filter ON
             (for the 8 kHz setting: 8 kHz WITH the filter, as the README asks)
  board    = what the board sent back, matched to (clip, frame) by first_sample
  numpy_q  = NumPy on the SAME quantised samples the board received (separates the causes:
             board vs numpy_q = the board's maths;  numpy_q vs laptop = our choice of rate/format/scale)
  classifier: nearest centroid on per-clip mean + std of every band; trained on LAPTOP features
             (16 train / 8 test clips per class, fixed seed), then tested on laptop and on board features.
"""
import argparse
import csv

import numpy as np

import common as C

SETTINGS = {
    "i16_s1":      dict(fs=16000, fmt="i16", scale=1.0, antialias=True,  ref_fs=16000),
    "i8_s1":       dict(fs=16000, fmt="i8",  scale=1.0, antialias=True,  ref_fs=16000),
    "i8_small":    dict(fs=16000, fmt="i8",  scale=0.25, antialias=True, ref_fs=16000),
    "8k_nofilter": dict(fs=8000,  fmt="i16", scale=1.0, antialias=False, ref_fs=8000),
    "8k_filter":   dict(fs=8000,  fmt="i16", scale=1.0, antialias=True,  ref_fs=8000),
    "f32":         dict(fs=16000, fmt="f32", scale=1.0, antialias=True,  ref_fs=16000),
}
SEED = 12


def list_settings(_a):
    for k, v in SETTINGS.items():
        print(f"  {k:12s} {v}")


def stream(a):
    s = dict(SETTINGS[a.setting])
    if a.scale is not None:
        s["scale"] = a.scale
    st = C.feat_settings(s["fs"])
    x = C.stream_audio(s["fs"], s["antialias"])
    payload = C.encode(x, s["fmt"], s["scale"])
    print(f"{a.setting}: {s}  {st}  -> {len(payload):,} bytes, speed {a.speed}")
    b = C.connect(a.port, a.kind, a.baud)
    try:
        r = b.stream(payload, fs=s["fs"], fmt=s["fmt"], scale=s["scale"], feat=True, store="none",
                     speed=a.speed, **st)
    finally:
        C.disconnect(b)
    bd = r["board"] or {}
    print(f"  received {len(r['first_sample'])} of {r['expected_features']} frames; seq_gaps {bd.get('seq_gaps')}, "
          f"bad_crc {bd.get('bad_crc')}, uart_errors {bd.get('uart_errors')}, mean compute {bd.get('avg_us')} us")
    np.savez(C.RESULTS / f"m5_board_{a.setting}.npz", features=r["features"], first_sample=r["first_sample"],
             fs=s["fs"], fmt=s["fmt"], scale=s["scale"], antialias=s["antialias"], ref_fs=s["ref_fs"])
    print(f"  saved results/m5_board_{a.setting}.npz")


# --------------------------------------------------------------------------- analysis helpers
def laptop_features(fs):
    """Per-clip NumPy features of the original float32 clips (filter on): array (144, frames, bands)."""
    path = C.CACHE / f"laptop_feats_fs{fs}.npy"
    if path.exists():
        return np.load(path)
    st = C.feat_settings(fs)
    X = C.all_clips(fs, True)
    F = np.stack([C.features(x, fs, **st) for x in X])
    np.save(path, F)
    return F


def to_grid(features, first_sample, fs, st, n_per_clip):
    """Put stream frames into a (144, n_per_clip, bands) array by first_sample. NaN where a frame is missing.
       Frames that straddle two clips have no place in the grid and are left out."""
    G = np.full((C.N_CLIPS, n_per_clip, features.shape[1]), np.nan)
    c = first_sample // fs
    j = (first_sample - c * fs) // st["hop"]
    ok = (first_sample % st["hop"] == 0) & (c < C.N_CLIPS) & (j < n_per_clip)
    G[c[ok], j[ok]] = features[ok]
    return G


def clip_vectors(G):
    """Per-clip mean and standard deviation of every band (NaN frames ignored)."""
    return np.concatenate([np.nanmean(G, axis=1), np.nanstd(G, axis=1)], axis=1)


def split():
    rng = np.random.default_rng(SEED)
    train, test = [], []
    for c in range(len(C.CLASSES)):
        ids = rng.permutation(np.arange(c * C.CLIPS_PER_CLASS, (c + 1) * C.CLIPS_PER_CLASS))
        train += ids[:16].tolist(); test += ids[16:].tolist()
    return np.array(sorted(train)), np.array(sorted(test))


def nearest_centroid(Vtrain, ytrain, Vtest):
    mu, sd = Vtrain.mean(axis=0), Vtrain.std(axis=0) + 1e-9      # standardise with the TRAINING set only
    Zt, Zs = (Vtrain - mu) / sd, (Vtest - mu) / sd
    cents = np.stack([Zt[ytrain == k].mean(axis=0) for k in range(len(C.CLASSES))])
    d = ((Zs[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def confusion(y, p):
    M = np.zeros((len(C.CLASSES), len(C.CLASSES)), int)
    for t, q in zip(y, p):
        M[t, q] += 1
    return M


def analyse(a):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)      # nanmean of a clip with lost frames is fine
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = np.array([C.CLASSES.index(s) for s in C.clip_labels()])
    tr, te = split()
    found = [k for k in SETTINGS if (C.RESULTS / f"m5_board_{k}.npz").exists()]
    if not found:
        raise SystemExit("no results/m5_board_*.npz yet -- run `stream` first")
    summary, maps = [], []
    for name in found:
        d = np.load(C.RESULTS / f"m5_board_{name}.npz")
        fs, ref_fs = int(d["fs"]), int(d["ref_fs"])
        fmt, scale, aa = str(d["fmt"]), float(d["scale"]), bool(d["antialias"])
        st = C.feat_settings(fs)
        npc = C.n_frames(fs, st["win"], st["hop"])
        L = laptop_features(ref_fs)                                     # (144, npc, bands)
        B = to_grid(d["features"], d["first_sample"], fs, st, npc)
        # numpy on the same quantised samples
        x = C.stream_audio(fs, aa)
        xq = C.board_view(C.encode(x, fmt, scale), fmt, scale)
        Q = C.features(xq, fs, **st)
        idx = np.arange(Q.shape[0]) * st["hop"]
        Qg = to_grid(Q, idx, fs, st, npc)

        D = B - L                                                       # board - laptop, dB
        A = np.abs(D)
        per_band = np.nanmean(A, axis=(0, 1))
        per_class = {cl: float(np.nanmean(A[y == k])) for k, cl in enumerate(C.CLASSES)}
        heat = np.stack([np.nanmean(A[y == k], axis=(0, 1)) for k in range(len(C.CLASSES))])   # class x band
        signed = np.stack([np.nanmean(D[y == k], axis=(0, 1)) for k in range(len(C.CLASSES))])
        board_vs_q = float(np.nanmax(np.abs(B - Qg)))
        q_vs_laptop = float(np.nanmean(np.abs(Qg - L)))
        missing = int(np.isnan(B[..., 0]).sum())

        VL, VB = clip_vectors(L), clip_vectors(B)
        acc_l = float(np.mean(nearest_centroid(VL[tr], y[tr], VL[te]) == y[te]))
        pb = nearest_centroid(VL[tr], y[tr], VB[te])
        acc_b = float(np.mean(pb == y[te]))
        summary.append(dict(setting=name, fs=fs, fmt=fmt, S=scale, filter=aa, mean_abs_db=round(float(np.nanmean(A)), 3),
                            worst_db=round(float(np.nanmax(A)), 2), board_vs_numpy_q_max=round(board_vs_q, 4),
                            numpy_q_vs_laptop_mean=round(q_vs_laptop, 3), missing_frames=missing,
                            acc_laptop=round(acc_l, 3), acc_board=round(acc_b, 3), drop=round(acc_l - acc_b, 3)))
        maps.append((name, heat, signed))
        print(f"\n=== {name}: {fs} Hz {fmt} S={scale} filter={'on' if aa else 'OFF'}  (laptop reference: {ref_fs} Hz, filter on)")
        print(f"  board - laptop: mean |diff| {np.nanmean(A):.3f} dB, worst {np.nanmax(A):.2f} dB, mean signed {np.nanmean(D):+.3f} dB")
        print(f"  causes: board vs NumPy-on-same-quantised max {board_vs_q:.4f} dB  |  quantised vs original mean {q_vs_laptop:.3f} dB")
        print("  per class mean |diff| (dB): " + ", ".join(f"{k} {v:.2f}" for k, v in per_class.items()))
        worst_bands = np.argsort(per_band)[::-1][:5]
        print("  worst bands: " + ", ".join(f"band {b} {per_band[b]:.2f} dB" for b in worst_bands))
        print(f"  nearest centroid (trained on laptop): laptop test {acc_l*100:.1f}%, board test {acc_b*100:.1f}%")
        M = confusion(y[te], pb)
        print("  confusion on board features (rows = true, cols = predicted): " + " ".join(c[:4] for c in C.CLASSES))
        for k, cl in enumerate(C.CLASSES):
            print(f"    {cl:9s} {M[k]}")
        np.savetxt(C.RESULTS / f"m5_per_band_{name}.csv", per_band, delimiter=",", fmt="%.4f")

    C.table(summary)
    with open(C.RESULTS / "m5_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)

    fig, axs = plt.subplots(len(maps), 1, figsize=(11, 2.3 * len(maps) + 0.6), squeeze=False)
    for ax, (name, heat, _) in zip(axs[:, 0], maps):
        # each setting gets its own colour scale (read the colour bar): one shared scale would let the
        # 8 kHz alias (tens of dB) hide the int8 differences (around 1 dB)
        im = ax.imshow(heat, aspect="auto", cmap="viridis", vmin=0, vmax=max(float(np.nanmax(heat)), 0.01))
        ax.set_yticks(range(len(C.CLASSES))); ax.set_yticklabels(C.CLASSES, fontsize=8)
        ax.set_title(f"{name}: mean |board - laptop| per class and mel band (dB)", fontsize=9)
        fig.colorbar(im, ax=ax, pad=0.01)
    axs[-1, 0].set_xlabel("mel band (0 = lowest frequency)")
    fig.tight_layout(); fig.savefig(C.RESULTS / "m5_heatmaps.png", dpi=150)
    print(f"\nsaved results/m5_summary.csv, m5_per_band_*.csv and m5_heatmaps.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("list"); sub.add_parser("analyse")
    p = sub.add_parser("stream"); C.add_port_args(p)
    p.add_argument("--setting", required=True, choices=list(SETTINGS))
    p.add_argument("--scale", type=float, default=None, help="override S (e.g. for i8_small)")
    p.add_argument("--speed", type=float, default=0, help="0 = as fast as the link allows (fine on USB)")
    a = ap.parse_args()
    {"list": list_settings, "stream": stream, "analyse": analyse}[a.what](a)


if __name__ == "__main__":
    main()
