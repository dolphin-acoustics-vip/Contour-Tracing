"""Package the test whistle samples as SAM-Whistle input (192 kHz, exactly one 3 s block each).

Uses the positions in SAM-CREPE/experiments/data/derived/sars/windows_3s/index.csv (from make_3s_samples.py)
and cuts each window again from T08_1.WAV, resampled 96 -> 192 kHz.

Window length is 577,152 samples at 192 kHz (3.006 s): SAM-Whistle computes its spectrogram with
--spect_cfg.no_center (8 ms frames, 2 ms hop), so this gives exactly 1500 frames = one block.
A 3.000 s file gives only 1497 frames, and SAM-Whistle fails on files shorter than one block.

Output (drag the zip into Colab's Files panel; notebook section 3, use case C):
    SAM-CREPE/experiments/data/derived/sars/sam_input_sars/sars/audio/T08_1_sel_NNN.wav   192 kHz mono float32
    SAM-CREPE/experiments/data/derived/sars/sam_input_sars/sars/meta.json                 {"train": [], "test": [...]}
    SAM-CREPE/experiments/data/derived/sars/sam_input_sars/sars/samples.csv               stem -> selection, categories, clip position
    SAM-CREPE/experiments/1-sam-whistle-reproduction/sam_input_sars.zip   the folder above, zipped (sars/...)

Requires: numpy, scipy.
Run:  SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/data_prep/make_sam_input.py
"""
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
from common.paths import RECORDING as REC, SAM_INPUT as OUT, SAM_INPUT_ZIP, WINDOWS_3S  # noqa: E402

INDEX = WINDOWS_3S / "index.csv" # where each test clip sits in T08_1.WAV (from make_3s_samples.py)
SR_OUT = 192_000 # SAM-Whistle's model was trained on 192 kHz audio
N_OUT = 1536 + 1499 * 384   # samples for exactly 1500 frames (n_fft 1536, hop 384, no centring)
PAD = 4800                  # extra 96 kHz samples each side so resampling edge effects are trimmed off


def main():
    sr, rec = wavfile.read(REC) # the whole recording (96 kHz, 24-bit samples read as int32)
    if rec.ndim > 1:
        rec = rec[:, 0] # first channel only
    # the window is cut at 96 kHz and upsampled exactly 2x, so the recording must be 96 kHz
    assert sr * 2 == SR_OUT, f"expected a 96 kHz recording, got {sr} Hz"
    n_in = N_OUT // 2  # 96 kHz samples per window

    # one window per selection (selections 5 and 17 appear in two categories)
    by_sel = defaultdict(list)
    with open(INDEX, newline="") as f:
        for row in csv.DictReader(f):
            by_sel[int(row["selection"])].append(row)

    if OUT.exists():
        shutil.rmtree(OUT) # start from an empty output folder each run
    audio_dir = OUT / "sars" / "audio" # SAM-Whistle's layout: <root>/audio/<stem>.wav
    audio_dir.mkdir(parents=True)
    rows = [] # one row of samples.csv per window
    for number in sorted(by_sel):
        r = by_sel[number][0] # either row will do: both categories share the clip
        clip_start, clip_dur = float(r["clip_start_s"]), float(r["clip_duration_s"])
        centre = clip_start + clip_dur / 2 # the window is centred on the test clip
        w0 = int(round(centre * sr)) - n_in // 2 # the window's first sample in T08_1.WAV
        # keep the window, plus its padding, inside the recording (moves windows near either end inwards)
        w0 = min(max(PAD, w0), len(rec) - n_in - PAD)
        seg = rec[w0 - PAD:w0 + n_in + PAD].astype(np.float64) / 2 ** 31   # int32 (24-bit << 8) -> [-1, 1)
        # upsample 96 -> 192 kHz, then cut off the padding (now 2 * PAD samples each side)
        up = resample_poly(seg, 2, 1)[2 * PAD:2 * PAD + N_OUT].astype(np.float32)
        assert len(up) == N_OUT # exactly 1500 frames, one SAM-Whistle block
        stem = f"T08_1_sel_{number:03d}"
        wavfile.write(audio_dir / f"{stem}.wav", SR_OUT, up) # float32 wav
        # where the window sits in T08_1.WAV, so its times can be put on the recording's clock later
        rows.append(dict(stem=stem, selection=number,
                         categories="; ".join(x["category"] for x in by_sel[number]),
                         window_start_in_T08_1_s=f"{w0 / sr:.4f}",
                         window_duration_s=f"{N_OUT / SR_OUT:.4f}",
                         clip_offset_in_window_s=f"{clip_start - w0 / sr:.4f}",
                         clip_duration_s=f"{clip_dur:.4f}"))

    # SAM-Whistle runs on the files listed under "test"; "train" stays empty so nothing else is scored
    meta = {"train": [], "test": [r["stem"] for r in rows]}
    (OUT / "sars" / "meta.json").write_text(json.dumps(meta, indent=1))
    with open(OUT / "sars" / "samples.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # zip the folder for the Colab notebook (make_archive adds the .zip extension itself)
    zip_path = shutil.make_archive(str(SAM_INPUT_ZIP.with_suffix("")), "zip", root_dir=OUT)   # top folder sars/
    print(f"{len(rows)} windows ({N_OUT} samples at {SR_OUT} Hz = {N_OUT / SR_OUT:.4f} s) -> {OUT}")
    print(f"zip: {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()