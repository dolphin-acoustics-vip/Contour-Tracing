"""Make 3s (or longer) versions of the test whistle samples, cut from the full recording T08_1.WAV.

The original sample clips (0.4-1.9 s) provided by biologists were too short for SAM-Whistle, which only works on 3s blocks.
Therefore, this script extends each one to at least 3s. Instead of manually finding the clips - this script automates the process.
Each clip is an exact copy of part of T08_1.WAV so its position is found by cross-correlation,
searching around its Raven selection (selection number = `sel_NN` in the file name). 
A window of max(3 s, clip + 1 s) centred on the clip is then cut from T08_1.WAV.

Output: SAM-CREPE/experiments/data/derived/sars/windows_3s/<category>/
    <name>_3s.wav      window from T08_1.WAV: 96 kHz, mono, 32-bit PCM (full 24-bit precision kept)
    <name>_3s_f0.csv   the original CREPE output with `time` shifted into window time
    <name>_3s.png      spectrogram of the window with the CREPE points (confidence > 0.1)
and index.csv listing where every clip and window sits in T08_1.WAV.

Requires: numpy, scipy, matplotlib.
Run:  SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/data_prep/make_3s_samples.py
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
from common.plot_detections import plot_recording  # noqa: E402
from common.paths import RAW as DATA, TEST_SAMPLES as SRC, WINDOWS_3S as OUT  # noqa: E402
MIN_WINDOW_S = 3.0
MARGIN_S = 0.5          # context either side of the clip when it is longer than 2 s
SEARCH_S = (10, 60)     # search +-10 s around the Raven selection, then +-60 s if not found

def read_selections():
    sel = {}
    with open(DATA / "MasterT08_1.selections.txt", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sel[int(row["Selection"])] = (float(row["Begin Time (s)"]), float(row["End Time (s)"]))
    return sel

def locate(rec, sr, clip, around, search_s):
    """Sample index where `clip` occurs in `rec`, searching +-search_s around (begin, end) seconds.

    Returns (index, correlation coefficient)."""
    lo = max(0, int((around[0] - search_s) * sr))
    hi = min(len(rec), int((around[1] + search_s) * sr) + len(clip))
    seg = rec[lo:hi].astype(np.float64)
    c = clip.astype(np.float64)
    xc = correlate(seg, c, mode="valid", method="fft")
    csum = np.concatenate(([0.0], np.cumsum(seg ** 2))) # running sum: energy of every window
    energy = np.sqrt((csum[len(c):] - csum[:-len(c)]).clip(0) * (c ** 2).sum())
    r = xc / np.maximum(energy, 1e-12)
    k = int(np.argmax(r))
    return lo + k, float(r[k])

def main():
    sr, rec = wavfile.read(DATA / "T08_1.WAV")  # 24-bit file -> int32 (value << 8)
    if rec.ndim > 1:
        rec = rec[:, 0]
    sel = read_selections()
    rows = []
    for clip_path in sorted(SRC.rglob("*.wav")):
        category = clip_path.parent.name
        name = clip_path.stem.replace(" copy", "")
        number = int(re.search(r"sel_(\d+)", name, re.I).group(1))
        csr, clip = wavfile.read(clip_path)
        assert csr == sr, f"{clip_path.name}: {csr} Hz, recording is {sr} Hz"
        clip_scaled = clip.astype(np.int64) << 16 if clip.dtype == np.int16 else clip.astype(np.int64)

        for search_s in SEARCH_S:
            start, r = locate(rec, sr, clip, sel[number], search_s)
            exact = np.abs(rec[start:start + len(clip)].astype(np.int64) - clip_scaled).max() < (1 << 16)
            if r > 0.999 and exact:
                break
        else:
            print(f"NOT FOUND: {category}/{clip_path.name} (best r={r:.4f})")
            continue

        clip_dur = len(clip) / sr
        win_len = max(MIN_WINDOW_S, clip_dur + 2 * MARGIN_S)
        centre = start / sr + clip_dur / 2
        w0 = int(round(min(max(0.0, centre - win_len / 2), len(rec) / sr - win_len) * sr))
        w1 = w0 + int(round(win_len * sr))
        offset = (start - w0) / sr

        out_dir = OUT / category
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_out = out_dir / f"{name}_3s.wav"
        wavfile.write(wav_out, sr, rec[w0:w1])

        crepe_in = next(clip_path.parent.glob(f"{clip_path.stem.replace(' copy', '')}_f0*.csv"), None)
        crepe_out = None
        if crepe_in:
            crepe_out = out_dir / f"{name}_3s_f0.csv"
            with open(crepe_in, newline="") as fi, open(crepe_out, "w", newline="") as fo:
                reader, writer = csv.DictReader(fi), None
                for row in reader:
                    row["time"] = f"{float(row['time']) + offset:.4f}"
                    if writer is None:
                        writer = csv.DictWriter(fo, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerow(row)

        plot_recording(wav_out, None, out_dir, crepe=crepe_out, window=(w1 - w0) / sr + 0.01,
                       fmin=2000, fmax=30000)
        png = next(out_dir.glob(f"{name}_3s_*.png"))
        png.replace(out_dir / f"{name}_3s.png")

        rows.append(dict(category=category, file=wav_out.name, selection=number,
                         raven_begin_s=f"{sel[number][0]:.4f}", raven_end_s=f"{sel[number][1]:.4f}",
                         clip_start_s=f"{start / sr:.4f}", clip_duration_s=f"{clip_dur:.4f}",
                         window_start_s=f"{w0 / sr:.4f}", window_end_s=f"{w1 / sr:.4f}",
                         clip_offset_in_window_s=f"{offset:.4f}", match_r=f"{r:.6f}",
                         crepe=crepe_out.name if crepe_out else ""))
        print(f"{category:26s} sel {number:3d}: clip at {start / sr:8.3f} s ({clip_dur:.2f} s), "
              f"window {w0 / sr:8.3f}-{w1 / sr:8.3f} s, r={r:.6f}")

    with open(OUT / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} windows written to {OUT}")

if __name__ == "__main__":
    main()
