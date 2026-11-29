"""
common.py -- shared helpers for Team 12 (Parallax), Module 2 "The Doorbell's Ears".

Every mission script imports this file. It holds:
  * where the template files are, and our team number
  * quantise / dequantise / pack / unpack           (Mission 2)
  * features(): the NumPy log-mel / MFCC pipeline   (Mission 3) -- must match features.h
  * loading our 144 clips and joining them into one long stream
  * labelling feature frames from first_sample      (Mission 4)
  * opening the board on the USB or COM port

Folder layout this expects:
    edge_ai_assignment2/              <- the template (team_audio.py, speech_pool.npz)
        team_12_module2/
            code/   <- this file and the mission scripts
            results/<- every script writes its CSVs, plots and .npz files here
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # team_12_module2/code
TEAM_DIR = HERE.parent                          # team_12_module2
ROOT = TEAM_DIR.parent                          # edge_ai_assignment2 (team_audio.py lives here)
RESULTS = TEAM_DIR / "results"
CACHE = RESULTS / "cache"
RESULTS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

# team_audio.py must stay next to speech_pool.npz, so import it from the template folder.
# We APPEND the template folder (not insert) so that our own board_link.py in code/ is found
# first: Python searches the script's own folder before anything appended here.
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from team_audio import CLASSES, clip_list, get_clip   # noqa: E402

TEAM = 12
N_CLIPS = 144
CLIPS_PER_CLASS = 24
OVERHEAD = 13                 # bytes added to every frame: A5 5A (2) + type (1) + seq (4) + len (2) + crc32 (4)
FMT_BYTES = {"f32": 4, "i16": 2, "i8": 1}
FMT_BITS = {"i16": 16, "i8": 8}
UART_DEFAULT_BAUD = 921600    # the sketch starts its COM port at this speed after every reset


# --------------------------------------------------------------------------- quantisation (Mission 2)
def quantise(x, bits, S=1.0):
    """Float samples -> integers, exactly the README formula:
       q = clip(round(x / S * (2**(b-1) - 1)), -2**(b-1), 2**(b-1) - 1)"""
    qmax = 2 ** (bits - 1) - 1
    q = np.clip(np.round(np.asarray(x, np.float64) / S * qmax), -qmax - 1, qmax)
    return q.astype(np.int16 if bits == 16 else np.int8)


def dequantise(q, bits, S=1.0):
    """Integers -> float samples:  xhat = q * S / (2**(b-1) - 1)"""
    qmax = 2 ** (bits - 1) - 1
    return np.asarray(q, np.float64) * S / qmax


def pack(values, fmt):
    """Numbers -> little-endian bytes, ready to send. f32 takes floats; i16/i8 take quantised integers."""
    if fmt == "f32":
        return np.asarray(values).astype("<f4").tobytes()
    if fmt == "i16":
        return np.asarray(values).astype("<i2").tobytes()
    if fmt == "i8":
        return np.asarray(values).astype(np.int8).tobytes()
    raise ValueError("fmt must be f32, i16 or i8")


def unpack(raw, fmt):
    """Bytes -> numbers (the inverse of pack)."""
    dtype = {"f32": "<f4", "i16": "<i2", "i8": np.int8}[fmt]
    return np.frombuffer(raw, dtype=dtype)


def encode(x, fmt, S=1.0):
    """Float audio -> payload bytes in the chosen format (f32 ignores S)."""
    if fmt == "f32":
        return pack(x, "f32")
    return pack(quantise(x, FMT_BITS[fmt], S), fmt)


def board_view(payload, fmt, S=1.0):
    """The float32 samples exactly as the BOARD rebuilds them (pushSamples in the sketch:
       x = q * (1.0f / qmax) * scale, all in float32). Use this when you want NumPy to see
       the same quantised numbers the board saw."""
    v = unpack(payload, fmt)
    if fmt == "f32":
        return v.astype(np.float32)
    inv = np.float32(1.0 / (2 ** (FMT_BITS[fmt] - 1) - 1))
    return (v.astype(np.float32) * inv) * np.float32(S)


def sqnr_db(x, xhat):
    """Signal-to-quantisation-noise ratio = 10 log10(signal power / error power)."""
    x = np.asarray(x, np.float64)
    err = x - np.asarray(xhat, np.float64)
    return 10 * np.log10(np.sum(x ** 2) / max(np.sum(err ** 2), 1e-30))


# --------------------------------------------------------------------------- features (Mission 3)
def feat_settings(fs, win_ms=30, hop_ms=20, mels=40, mfcc=0):
    """Window and hop in samples, and the smallest power-of-two nfft that holds the window.
       16 kHz, 30/20 ms -> win 480, hop 320, nfft 512.   8 kHz -> 240, 160, 256."""
    win = int(round(fs * win_ms / 1000))
    hop = int(round(fs * hop_ms / 1000))
    nfft = 1 << (win - 1).bit_length()
    return dict(win=win, hop=hop, nfft=nfft, mels=mels, mfcc=mfcc)


def n_frames(n_samples, win, hop):
    """Whole frames only: frame k uses samples k*hop .. k*hop + win - 1."""
    return 0 if n_samples < win else 1 + (n_samples - win) // hop


def mel_filterbank(fs, nfft, mels):
    """HTK mel triangles from 20 Hz to fs/2, built with the SAME edge rules as features.h:
       rising side  lo < f <= centre,   falling side  centre < f < hi."""
    nb = nfft // 2 + 1
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)          # noqa: E731
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)        # noqa: E731
    m0, m1 = hz2mel(20.0), hz2mel(fs / 2.0)
    edges = mel2hz(m0 + (m1 - m0) * np.arange(mels + 2) / (mels + 1))
    f = np.arange(nb) * fs / nfft
    W = np.zeros((mels, nb))
    for m in range(mels):
        lo, ce, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (f > lo) & (f <= ce)
        dn = (f > ce) & (f < hi)
        W[m, up] = (f[up] - lo) / (ce - lo)
        W[m, dn] = (hi - f[dn]) / (hi - ce)
    return W


def dct_matrix(mfcc, mels):
    """Orthonormal DCT-II (same as scipy.fft.dct(norm='ortho')), first `mfcc` rows."""
    q = np.arange(mfcc)[:, None]
    m = np.arange(mels)[None, :]
    D = np.sqrt(2.0 / mels) * np.cos(np.pi * q * (2 * m + 1) / (2.0 * mels))
    D[0] *= np.sqrt(0.5)                     # row 0 uses sqrt(1/mels)
    return D


def features(x, fs, win, hop, nfft, mels, mfcc=0):
    """The feature recipe from README section 5, in NumPy (float64).
       Returns an array (frames, mels) or (frames, mfcc)."""
    x = np.asarray(x, np.float64)
    nf = n_frames(len(x), win, hop)
    if nf == 0:
        return np.zeros((0, mfcc or mels))
    idx = np.arange(win)[None, :] + hop * np.arange(nf)[:, None]     # 1. frame
    frames = x[idx] * np.hanning(win)                                 # 2. Hann window (symmetric)
    P = np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2 / nfft         # 3. zero-pad, FFT, |X|^2 / nfft
    M = P @ mel_filterbank(fs, nfft, mels).T                          # 4. mel bands
    L = 10.0 * np.log10(np.maximum(M, 1e-10))                         # 5. log
    if mfcc:
        L = L @ dct_matrix(mfcc, mels).T                              # 6. optional MFCC
    return L


def frame_bytes_back(out_size):
    """Bytes the board sends per feature frame: 13 overhead + first_sample (4) + compute_us (4) + 4 per value."""
    return OVERHEAD + 8 + 4 * out_size


# --------------------------------------------------------------------------- our audio
def all_clips(fs=16000, antialias=True):
    """All 144 clips as an array (144, fs). Cached in results/cache so it is only made once."""
    path = CACHE / f"clips_fs{fs}_{'aa' if antialias else 'noaa'}.npy"
    if path.exists():
        return np.load(path)
    X = np.stack([get_clip(TEAM, cid, fs=fs, antialias=antialias) for cid, _ in clip_list(TEAM)])
    np.save(path, X)
    return X


def clip_labels():
    """Label of every clip, in clip_id order."""
    return np.array([lab for _, lab in clip_list(TEAM)])


def stream_audio(fs=16000, antialias=True):
    """All 144 clips joined end to end: clip c occupies samples c*fs .. c*fs + fs - 1."""
    return all_clips(fs, antialias).reshape(-1)


def demo_audio(seconds, fs=16000, antialias=True):
    """A few seconds of mixed audio for quick tests: one clip of each class in turn
       (on, off, stop, go, unknown, silence, on, off, ...)."""
    X = all_clips(fs, antialias)
    order = [c * CLIPS_PER_CLASS + k for k in range(CLIPS_PER_CLASS) for c in range(len(CLASSES))]
    whole = int(np.ceil(seconds))
    x = X[order[:whole]].reshape(-1)
    return x[: int(round(seconds * fs))]


# --------------------------------------------------------------------------- labelling (Mission 4)
def label_frames(first_sample, fs, win):
    """For each feature frame: which clip it starts in, which clip it ends in, its label,
       and whether it straddles two clips."""
    first = np.asarray(first_sample, np.int64)
    n_clip = fs                                   # one-second clips
    c_start = first // n_clip
    c_end = (first + win - 1) // n_clip
    straddle = c_start != c_end
    labels = clip_labels()
    c_safe = np.clip(c_start, 0, N_CLIPS - 1)
    return dict(clip_id=c_start, clip_end=c_end, straddle=straddle, label=labels[c_safe])


# --------------------------------------------------------------------------- board helpers
def connect(port, kind, baud=None):
    """Open the board and make sure it answers.
       kind='com': the UART port. It always restarts at 921600 baud, so we open at 921600
                   and then ask the board to change speed with BAUD.
       kind='usb': the native USB port. Baud means nothing to it; we open at whatever is asked."""
    from board_link import Board                       # imported here so offline scripts don't need pyserial
    open_baud = UART_DEFAULT_BAUD if kind == "com" else (baud or UART_DEFAULT_BAUD)
    b = Board(port, open_baud)
    old = b.ser.timeout
    b.ser.timeout = 1.0
    try:
        for _ in range(6):                             # opening a port can reset the board; give it time to boot
            try:
                if b.ping():
                    break
            except TimeoutError:
                pass
            time.sleep(0.5)
            b.ser.reset_input_buffer()
        else:
            b.close()
            raise RuntimeError(f"no PONG from {port}. Right port? Sketch uploaded? Serial Monitor closed? Press RST.")
    finally:
        b.ser.timeout = old
    if kind == "com" and baud and baud != UART_DEFAULT_BAUD:
        b.set_baud(baud)
        if not b.ping():
            raise RuntimeError(f"board stopped answering after BAUD {baud}")
    b.kind = kind
    b.current_baud = baud or open_baud
    return b


def disconnect(b):
    """Put the COM port back to its default speed (so the next script can open it), then close."""
    try:
        if getattr(b, "kind", "") == "com" and getattr(b, "current_baud", UART_DEFAULT_BAUD) != UART_DEFAULT_BAUD:
            b.set_baud(UART_DEFAULT_BAUD)
    except Exception as e:                              # noqa: BLE001
        print(f"  (could not reset baud: {e}; press RST on the board)")
    b.close()


def add_port_args(ap, need_port=True):
    ap.add_argument("--port", required=need_port, help="e.g. COM5 (Windows), /dev/ttyACM0 (Linux)")
    ap.add_argument("--kind", choices=["usb", "com"], required=need_port,
                    help="usb = native USB port, com = UART port through the bridge chip")
    ap.add_argument("--baud", type=int, default=None, help="COM port speed (ignored by the USB port)")


def save_json(path, obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=2, default=conv))


def load_json(path):
    return json.loads(Path(path).read_text())


def table(rows, cols=None):
    """Print a list of dicts as a plain text table (ASCII only, so the Windows console is happy)."""
    if not rows:
        print("  (no rows)")
        return
    cols = cols or list(rows[0].keys())
    def fmt(v):
        if isinstance(v, float):
            return f"{v:,.3f}" if abs(v) < 100 else f"{v:,.0f}"
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            return f"{v:,}"
        return str(v)
    cells = [[fmt(r.get(c, "")) for c in cols] for r in rows]
    w = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    print("  " + "  ".join(c.rjust(w[i]) for i, c in enumerate(cols)))
    print("  " + "  ".join("-" * w[i] for i in range(len(cols))))
    for row in cells:
        print("  " + "  ".join(v.rjust(w[i]) for i, v in enumerate(row)))
