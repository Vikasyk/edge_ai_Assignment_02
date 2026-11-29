# Team 12 (Parallax) — Module 2 "The Doorbell's Ears": how to run everything

Team: Vikas Y K, Gunasagar D, Nithesh B S, Naga Venkata Akhilesh Chandaluri.
The mission records, commitment memo, LLM log and team reflection are in our PDF (submitted through the form).

### What is in this repository

| Path | What it is |
|---|---|
| `code/` | All our Python (run every command from this folder) |
| `code/common.py` | quantise/pack/unpack, NumPy features, labelling, board helpers |
| `code/board_link.py` | template copy + spp, longer SAVE wait, smarter end-of-stream wait |
| `code/m1_pipe.py` … `code/m5_compare.py` | one script per mission |
| `doorbell_board/` | OUR finished sketch: `doorbell_board.ino`, `features.h` (SAVE, lost-packet fix, radix-2 FFT) and `partitions.csv` |
| `results/dataset_team12_full_com.npz` | the labelled dataset: 7,056 board-computed log-mel frames, 1,176 per class |
| `data_card.md` | the data card for that dataset |

The scripts expect this repository to sit inside the course template folder, next to the template's
`team_audio.py` and `speech_pool.npz` (they are the instructor's files, so they are not in this repo):

```
edge_ai_assignment2/                 <- the template (team_audio.py + speech_pool.npz here)
  doorbell_board_starter/            <- the STARTER sketch = our "before"
  team_12_module2/                   <- this repository
```

Every script writes its CSV / PNG / NPZ output into `results/` (created automatically).

## 0. Setup (once)

```
pip install numpy pyserial matplotlib
cd edge_ai_assignment2\team_12_module2\code
python m2_signal.py selftest          # checks quantise/pack/unpack, no board needed
```

Arduino IDE: Boards Manager, **esp32 by Espressif Systems 3.x**. Close the Serial Monitor before running
any Python (only one program can hold a port: "Access is denied" / PermissionError means it is still open).

Find your two ports: `python board_link.py ports` (CP210x / CH343 = **COM** port, USB Serial / JTAG = **USB** port).
Below, `COM5` = COM port and `COM7` = USB port: **replace them with your numbers.**

Every board command takes `--port COMx --kind com|usb` and, for the COM port, `--baud`.

## 1. "Before" evidence with the STARTER sketch

Upload `doorbell_board_starter.ino` with only: Board = ESP32S3 Dev Module, USB CDC On Boot = Enabled.

```
python m2_storage.py info --port COM7 --kind usb          # psram_size 0, flash_chip 4 MB, fs_total ~1.4 MB: screenshot it
python m2_storage.py record --port COM7 --kind usb --no-save   # -> ERR no psram  (why? N16R8 = 16 MB flash, 8 MB OCTAL PSRAM)
```

## 2. Mission 1 — the pipe (any sketch; features are off)

```
python m1_pipe.py predict                                  # your predictions table: put it in the report FIRST
python m1_pipe.py speed    --port COM5 --kind com          # 115200 / 921600 / 2000000 baud
python m1_pipe.py speed    --port COM7 --kind usb          # same bauds on USB: should be flat
python m1_pipe.py packets  --port COM5 --kind com --baud 2000000
python m1_pipe.py packets  --port COM7 --kind usb
python m1_pipe.py realtime --port COM5 --kind com --baud 115200
python m1_pipe.py realtime --port COM5 --kind com --baud 921600
python m1_pipe.py realtime --port COM7 --kind usb
python m1_pipe.py plot                                     # -> results/m1_speed_vs_baud.png, m1_packet_size.png + tables
```
Speed is measured with the board's own clock (`ms` in its summary), not the laptop's send time: pyserial's
`write()` returns as soon as Windows has buffered the bytes. Both are logged so you can show the difference.

## 3. Mission 3 "before" — the starter's slow features (still the STARTER sketch)

```
python m3_features.py plot                                             # no board: log-mel of one clip per class
python m3_features.py board --port COM7 --kind usb --tag starter_usb   # 10 s at speed 1: compute_us vs 20 ms budget, lag
python m3_features.py board --port COM5 --kind com --tag starter_com   # same on COM: watch for lost data
```

## 4. Mission 4 "before" — the label bug (still the STARTER sketch)

```
python m4_loss.py predict --skip 10 11 200
python m4_loss.py run --port COM7 --kind usb --tag skip_starter --skip 10 11 200 --seconds 10
```
Expect: it says only 3 frames are "missing" (at the END), but hundreds of frames "do NOT match their
first_sample": every frame after the gap carries a wrong position, so its label would be wrong.

## 5. Switch to OUR sketch and the right Tools settings

Open `team_12_module2/doorbell_board/doorbell_board.ino`. Tools:

| Setting | Value | Why |
|---|---|---|
| Board | ESP32S3 Dev Module | |
| USB CDC On Boot | Enabled | `Serial` = native USB, `Serial0` = COM port, both listen |
| CPU Frequency | 240 MHz | compute budget |
| **PSRAM** | **OPI PSRAM** | N16R8: R8 = 8 MB *octal* PSRAM. Disabled -> `ERR no psram` |
| **Flash Size** | **16MB (128Mb)** | N16 = 16 MB flash; the default assumes 4 MB |
| **Partition Scheme** | a 16 MB scheme with a large file system | LittleFS needs > 4.6 MB for 144 s of i16 |

After uploading run `python m2_storage.py info --port COM7 --kind usb`. You need `psram_size` about 8 MB and
`fs_total` above 4,608,000. **If `fs_total` is 0**, the scheme's data partition is a FAT one (LittleFS looks for
the partition labelled `spiffs`): choose another scheme, or use our `partitions.csv`, which already sits in the
`doorbell_board/` folder (choose Partition Scheme = Custom), then upload again (it gives LittleFS about 13 MB). The first boot after a partition
change formats the file system, which takes a few seconds.

## 6. Mission 2 — sampling, quantisation, storage

```
python m2_signal.py spectra       # silence clip: whine 6384 Hz at 48 kHz -> alias 1616 Hz at 8 kHz without filter
python m2_signal.py sqnr          # int16 vs int8 and several S, word vs silence, per class
python m2_signal.py levels        # loudest sample = 0.718: what S would clip
python m2_storage.py sram   --port COM7 --kind usb     # largest SRAM recording (expect a few seconds)
python m2_storage.py record --port COM7 --kind usb --fmt f32 --no-save   # 9.2 MB does NOT fit in 8 MB PSRAM
python m2_storage.py record --port COM7 --kind usb     # 144 clips i16 -> PSRAM, CRC check, SAVE to flash
#   UNPLUG BOTH CABLES, wait, plug back in
python m2_storage.py check  --port COM7 --kind usb --full   # flash identical? PSRAM gone?
```

## 7. Mission 3 "after" — fast features

Time all three Fourier versions: in `doorbell_board.ino` uncomment `#define FEAT_MODE 0` (starter DFT), upload,
run; then `FEAT_MODE 1` (twiddle table); then comment both out again (= 2, radix-2 FFT, the one we ship).

```
python m3_features.py board --port COM7 --kind usb --tag mode0_usb    # with FEAT_MODE 0
python m3_features.py board --port COM7 --kind usb --tag mode1_usb    # with FEAT_MODE 1
python m3_features.py board --port COM7 --kind usb --tag fft_usb      # with the default (FFT)
python m3_features.py board --port COM5 --kind com --baud 921600 --tag fft_com
python m3_features.py maxspeed --port COM7 --kind usb --feat 0        # fastest speed, features off (pipe limit)
python m3_features.py maxspeed --port COM7 --kind usb --feat 1        # features on
python m3_features.py maxspeed --port COM5 --kind com --baud 2000000 --feat 1
python m3_features.py variants --port COM7 --kind usb                 # 25/10 ms and 13 MFCC: compute + bytes back
```
Each `board` run prints `vs NumPy on the same quantised samples: max |diff| ... PASS/FAIL (limit 0.05 dB)`.
`results/m3_runs.csv` collects mean/max compute time per frame for your before/after table.

## 8. Mission 4 "after" — nothing lost, the dataset

```
python m4_loss.py predict
python m4_loss.py run --port COM7 --kind usb --tag full_usb                          # 144 clips, speed 1 (~2.5 min)
python m4_loss.py run --port COM7 --kind usb --tag skip_fixed --skip 10 11 200       # exactly frames 9,10,11,199,200 missing
python m4_loss.py sweep --port COM5 --kind com --baud 921600
python m4_loss.py sweep --port COM5 --kind com --baud 2000000
python m4_loss.py sweep --port COM7 --kind usb
python m4_loss.py dataset --tag full_usb      # -> results/dataset_team12_full_usb.npz + data_card.md
```
Straddling frames (one per clip boundary, 143 in total) are dropped: 49 clean frames per clip, 1,176 per class.

## 9. Mission 5 — laptop vs board

```
python m5_compare.py stream --port COM7 --kind usb --setting i16_s1
python m5_compare.py stream --port COM7 --kind usb --setting i8_s1
python m5_compare.py stream --port COM7 --kind usb --setting i8_small        # S = 0.25 (try --scale 0.5 too)
python m5_compare.py stream --port COM7 --kind usb --setting 8k_nofilter
python m5_compare.py analyse          # -> results/m5_summary.csv, m5_heatmaps.png, per-band CSVs, confusion matrices
```

## 10. Live run on the day (with the settings in your memo)

```
python m4_loss.py run --port COM7 --kind usb --tag live --save   # stream 144 clips, show every count, SAVE to flash
#   unplug both cables, replug
python m2_storage.py check --port COM7 --kind usb --full         # CRC of the flash copy vs what we sent
python m4_loss.py dataset --tag live                             # labelled dataset + data card numbers
```

## If something breaks

| Symptom | Look at |
|---|---|
| `no PONG from COMx` | wrong port; Serial Monitor still open; press RST; COM port is always 921600 after reset |
| `ERR no psram` | Tools > PSRAM = OPI PSRAM |
| `ERR flash full` / `ERR no filesystem` | Flash Size 16MB + Partition Scheme; `info` -> fs_total |
| board restarts in a loop after changing PSRAM | you picked QSPI PSRAM; the N16R8 needs OPI |
| build error "partition table ... does not fit" | Flash Size is still 4MB while using the custom partitions.csv |
| COM port loses data at speed 1 | baud too low for the format (see the realtime table), or features too slow (starter) |
