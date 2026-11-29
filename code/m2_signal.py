"""
m2_signal.py -- Mission 2, the parts that need NO board: quantise/pack test, aliasing, SQNR, choosing S.

    python m2_signal.py selftest     # quantise -> pack -> unpack -> dequantise round trip
    python m2_signal.py spectra      # silence clip at 48 kHz, 8 kHz without filter, 8 kHz with filter, 16 kHz
    python m2_signal.py sqnr         # SQNR for int16 / int8 and several scales S, on a word and on silence
    python m2_signal.py levels       # how loud our clips get (to choose S)
"""
import argparse
import csv

import numpy as np

import common as C

SILENCE_ID = 120          # clips 120..143 are _silence
WORD_ID = 0               # clip 0 is "on"


def selftest(_a):
    rng = np.random.default_rng(1)
    x = np.clip(rng.normal(0, 0.3, 10000), -1, 1)
    for fmt, S in (("i16", 1.0), ("i8", 1.0), ("i8", 0.25)):
        bits = C.FMT_BITS[fmt]
        q = C.quantise(x, bits, S)
        raw = C.pack(q, fmt)
        q2 = C.unpack(raw, fmt)
        assert np.array_equal(q, q2), "pack/unpack changed the numbers"
        xhat = C.dequantise(q2, bits, S)
        inside = np.abs(x) < S                       # samples that did not clip
        step = S / (2 ** (bits - 1) - 1)
        worst = np.max(np.abs(x[inside] - xhat[inside]))
        print(f"  {fmt} S={S}: {len(raw)} bytes for {len(x)} samples ({len(raw)/len(x):.0f} per sample), "
              f"worst error {worst:.2e} <= half a step {step/2:.2e}: {worst <= step/2 + 1e-12}, "
              f"clipped {np.mean(~inside)*100:.2f}%")
    f = C.pack(x, "f32")
    assert np.allclose(C.unpack(f, "f32"), x, atol=1e-7)
    print("  f32: 4 bytes per sample, round trip exact to float32 precision")
    print("selftest OK")


def spectrum_db(x, fs):
    """Magnitude spectrum in dB (Hann window, normalised so a full-scale sine is about 0 dB)."""
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return f, 20 * np.log10(np.abs(X) / (np.sum(w) / 2) + 1e-12)


def peak(f, db, lo, hi):
    sel = (f >= lo) & (f <= hi)
    i = np.argmax(np.where(sel, db, -np.inf))
    return f[i], db[i]


def alias_of(f, fs):
    """A tone at f sampled at fs shows up at its distance from the nearest whole multiple of fs."""
    return abs(f - round(f / fs) * fs)


def spectra(_a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x48 = C.get_clip(C.TEAM, SILENCE_ID, fs=48000)
    x8 = C.get_clip(C.TEAM, SILENCE_ID, fs=8000, antialias=False)
    x8f = C.get_clip(C.TEAM, SILENCE_ID, fs=8000, antialias=True)
    x16 = C.get_clip(C.TEAM, SILENCE_ID, fs=16000, antialias=True)

    f48, d48 = spectrum_db(x48, 48000)
    whine, whine_db = peak(f48, d48, 3000, 24000)
    hum, hum_db = peak(f48, d48, 30, 300)
    pred8 = alias_of(whine, 8000)
    f8, d8 = spectrum_db(x8, 8000)
    al, al_db = peak(f8, d8, 300, 4000)
    f8f, d8f = spectrum_db(x8f, 8000)
    _, al_f_db = peak(f8f, d8f, al - 20, al + 20)
    f16, d16 = spectrum_db(x16, 16000)

    print(f"silence clip {SILENCE_ID}, team {C.TEAM}")
    print(f"  48 kHz: mains hum at {hum:.0f} Hz ({hum_db:.1f} dB), regulator whine at {whine:.0f} Hz ({whine_db:.1f} dB)")
    print(f"  8 kHz, NO filter: extra peak at {al:.0f} Hz ({al_db:.1f} dB)")
    print(f"     predicted: |{whine:.0f} - round({whine:.0f}/8000)*8000| = {pred8:.0f} Hz  -> the extra peak IS the whine, folded")
    print(f"  8 kHz, WITH filter: at {al:.0f} Hz only {al_f_db:.1f} dB (filter removed it before sampling)")
    for fs in (24000, 16000, 12000, 8000, 6000, 4000):
        a = alias_of(whine, fs)
        print(f"  at fs={fs:>5}: Nyquist {fs/2:>6.0f} Hz -> whine {'is kept as itself' if whine < fs/2 else f'folds to {a:.0f} Hz'}")

    fig, axs = plt.subplots(4, 1, figsize=(8, 10))
    for ax, (f, d, title) in zip(axs, [(f48, d48, "48 kHz (the microphone)"),
                                      (f16, d16, "16 kHz with anti-alias filter"),
                                      (f8, d8, "8 kHz WITHOUT filter"),
                                      (f8f, d8f, "8 kHz WITH filter")]):
        ax.plot(f, d, lw=0.6)
        ax.set_title(f"Silence clip {SILENCE_ID}: {title}", fontsize=10)
        ax.set_ylim(-140, 0); ax.set_xlim(0, f[-1]); ax.set_ylabel("dB"); ax.grid(alpha=0.3)
    axs[0].annotate(f"whine {whine:.0f} Hz", (whine, whine_db), (whine + 2000, whine_db + 8), arrowprops=dict(arrowstyle="->"))
    axs[0].annotate(f"hum {hum:.0f} Hz", (hum, hum_db), (hum + 2000, hum_db + 10), arrowprops=dict(arrowstyle="->"))
    axs[2].annotate(f"alias {al:.0f} Hz\n(= 8000 - {whine:.0f})", (al, al_db), (al + 600, al_db + 5), arrowprops=dict(arrowstyle="->"))
    axs[3].set_xlabel("frequency (Hz)")
    fig.tight_layout(); fig.savefig(C.RESULTS / "m2_spectra_silence.png", dpi=150)
    print(f"plot saved: {C.RESULTS / 'm2_spectra_silence.png'}")


def sqnr(_a):
    rows = []
    X = C.all_clips(16000, True)
    labels = C.clip_labels()
    cases = [("i16", 1.0), ("i8", 1.0), ("i8", 0.75), ("i8", 0.5), ("i8", 0.25), ("i8", 0.125)]
    for name, cid in (("word 'on' (clip 0)", WORD_ID), ("silence (clip 120)", SILENCE_ID)):
        x = X[cid]
        for fmt, S in cases:
            bits = C.FMT_BITS[fmt]
            xhat = C.dequantise(C.quantise(x, bits, S), bits, S)
            rows.append(dict(clip=name, fmt=fmt, S=S, sqnr_db=round(C.sqnr_db(x, xhat), 2),
                             clipped_pct=round(100 * np.mean(np.abs(x) >= S), 3), peak=round(float(np.abs(x).max()), 3)))
    print("SQNR on one word clip and one silence clip (16 kHz, filtered)")
    C.table(rows)
    # over all clips, per class
    rows2 = []
    for fmt, S in cases:
        bits = C.FMT_BITS[fmt]
        Xh = C.dequantise(C.quantise(X, bits, S), bits, S)
        per = np.array([C.sqnr_db(X[i], Xh[i]) for i in range(len(X))])
        row = dict(fmt=fmt, S=S)
        for cl in C.CLASSES:
            row[cl] = round(float(np.mean(per[labels == cl])), 1)
        row["clipped_samples_pct"] = round(100 * float(np.mean(np.abs(X) >= S)), 4)
        rows2.append(row)
    print("\nMean SQNR (dB) per class over all 144 clips")
    C.table(rows2)
    print("\nTheory for a full-scale sine: 6.02*b + 1.76 dB -> int16 98.1 dB, int8 49.9 dB.")
    print("Our clips are far below full scale, so we get less. Halving S adds about 6 dB until loud words clip.")
    with open(C.RESULTS / "m2_sqnr.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(C.RESULTS / "m2_sqnr_per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0].keys())); w.writeheader(); w.writerows(rows2)
    print(f"saved {C.RESULTS / 'm2_sqnr.csv'} and m2_sqnr_per_class.csv")


def levels(_a):
    X = C.all_clips(16000, True)
    labels = C.clip_labels()
    pk = np.abs(X).max(axis=1)
    rms = np.sqrt(np.mean(X ** 2, axis=1))
    rows = [dict(cls=cl, peak_max=round(float(pk[labels == cl].max()), 3), peak_mean=round(float(pk[labels == cl].mean()), 3),
                 rms_mean=round(float(rms[labels == cl].mean()), 4)) for cl in C.CLASSES]
    C.table(rows)
    print(f"\nloudest sample in all 144 clips: {pk.max():.3f}   quietest clip peak: {pk.min():.3f}")
    print("A scale S below the loudest peak clips the loud words. S must be chosen BEFORE hearing anything,")
    print("so base it on the loudest the microphone can produce (its full scale) plus headroom, not on these clips.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["selftest", "spectra", "sqnr", "levels"])
    a = ap.parse_args()
    {"selftest": selftest, "spectra": spectra, "sqnr": sqnr, "levels": levels}[a.what](a)


if __name__ == "__main__":
    main()
