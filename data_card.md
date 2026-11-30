# Data card: Team 12 (Parallax) doorbell keyword features

## Source
- 144 one-second clips from `team_audio.py`, team 12: 24 each of on, off, stop, go, _unknown, _silence.
- Words are synthetic speech (a speech synthesiser in many voices and accents), placed at a random time in each clip.
- Every clip has our doorbell's simulated room: room noise, 100 Hz mains hum and a regulator whine near 6.4 kHz.

## How it was recorded
- Laptop -> ESP32-S3-DevKitC-1 N16R8 over the COM port, speed = 1.0 x real time, 320 samples per packet.
- Sampling 16000 Hz, anti-alias filter on, format i16, scale S = 1.0.
- Features computed ON THE BOARD as the audio arrived: Hann window 480 samples, hop 320, nfft 512,
  40 HTK mel bands 20 Hz to fs/2, 10*log10(max(band, 1e-10)).

## What is in the file
- `features` (7056 frames x 40 values, dB), `label`, `label_id`, `clip_id`, `first_sample`.
- Frames per class: on 1176, off 1176, stop 1176, go 1176, _unknown 1176, _silence 1176.
- 143 frames that straddle two clips were dropped (their window holds the end of one clip and the start of the next).

## What was lost and how we know
- Board counted: frames_ok 7201, seq_gaps 0, bad_crc 0, dup 0,
  uart_errors 0, lost_samples 0.
- Feature frames missing (grid index): none; lost on the way back: 0.
- Clips with fewer frames than normal: none.
- Sequence numbers find missing packets; CRCs find damaged ones; first_sample is the true stream position even after a gap
  (our sketch jumps over missing packets), and we checked every frame against NumPy at its first_sample.

## Known problems
- TODO (team): robotic synthetic voices; some clips hard to hear; the whine sits in the top mel bands of every frame;
  only 24 clips per class; one simulated room.

## Do not use it for
- TODO (team): real human speech or real rooms without re-recording; speaker identification; judging accuracy on
  another doorbell (different room, different whine frequency).
