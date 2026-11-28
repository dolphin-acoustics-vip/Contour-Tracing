"""Plot whistle detections (and optionally annotations / CREPE output) over spectrograms.

Saves one PNG per time window (default 3s, the block size SAM-Whistle works in), skipping
windows with nothing to show.

Requires: numpy, scipy, matplotlib   (pip install numpy scipy matplotlib)

DCLDE results from step 1 (downloads the recordings and 2011 annotations on first use, about 0.6 GB):
    SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/common/plot_detections.py dclde
    SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/common/plot_detections.py dclde --stems Qx-Tt-SCI0608-N1-060814-121518 --start 20 --end 30

Any single recording (every overlay is optional):
    SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/common/plot_detections.py file --audio clip.wav [--detections clip_sam_whistle_dt.bin] \
        [--annotations clip.bin] [--crepe clip_f0.csv] --out some/folder

Legend: blue dashed = annotation (analyst), orange = detections, green dots = CREPE F0
(confidence > --crepe-min-conf).
"""
import argparse
import csv
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
from common.paths import DCLDE_DATA, SAM_DCLDE  # noqa: E402
from common.silbido_io import read_silbido  # noqa: E402,F401  (also re-exported for older callers)

# NOAA's public copy of DCLDE 2011; files are at <DCLDE_URL><species>/<stem>.wav and .ann
DCLDE_URL = "https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/development/"
DCLDE_TEST = {  # SAM-Whistle test set (Zhang et al. 2025, Table 2)
    "Qx-Dc-CC0411-TAT11-CH2-041114-154040-s": "common",
    "palmyra092007FS192-070924-205305": "bottlenose",
    "QX-Dc-FLIP0610-VLA-061015-165000": "common",
    "palmyra092007FS192-070924-205730": "bottlenose",
    "Qx-Dc-SC03-TAT09-060516-171606": "common",
    "Qx-Tt-SCI0608-N1-060814-121518": "bottlenose",
}
COLORS = {"annotation": "#2a78d6", "detection": "#eb6834", "crepe": "#1baf7a"} # blue, orange, green (see Legend above)


def read_crepe(path, min_conf):
    """CREPE output CSV (time, f0, confidence) -> array (time s, freq Hz) of confident frames."""
    with open(path, newline="") as f:
        rows = [(float(r["time"]), float(r["f0"]), float(r["confidence"])) for r in csv.DictReader(f)]
    a = np.array(rows).reshape(-1, 3) # reshape keeps a (0, 3) shape when the file has no rows
    return a[a[:, 2] > min_conf, :2] # keep confident frames, drop the confidence column


def plot_recording(audio, detections, out_dir, annotations=None, crepe=None, window=3.0,
                   start=None, end=None, fmin=5000, fmax=50000, crepe_min_conf=0.1):
    """Save one spectrogram PNG per `window` seconds of `audio` that has something to draw on it.

    detections, annotations: silbido .bin/.ann files (either may be None); crepe: a CREPE CSV (or None).
    start, end: the part of the recording to plot, in seconds (default: all of it).
    fmin, fmax: the frequency range shown, Hz. Returns the number of images saved.
    """
    sr, x = wavfile.read(audio)
    if x.ndim > 1:
        x = x[:, 0] # multi-channel: plot the first channel only
    duration = len(x) / sr
    # each layer: (kind, list of whistles as arrays (time s, freq Hz)); kind picks the colour and line style
    layers = [("detection", read_silbido(detections))] if detections else []
    if annotations:
        layers.insert(0, ("annotation", read_silbido(annotations))) # first, so detections are drawn on top
    crepe_pts = read_crepe(crepe, crepe_min_conf) if crepe else None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(audio).stem
    t = start or 0.0 # start of the current window, s
    stop = min(end or duration, duration)
    saved = 0
    while t < stop:
        t1 = min(t + window, duration) # end of the current window (the last one may be shorter)
        # the part of every whistle that falls inside this window
        segments = [(kind, w[(w[:, 0] >= t) & (w[:, 0] <= t1)])
                    for kind, ws in layers for w in ws]
        segments = [(kind, s) for kind, s in segments if len(s)] # drop whistles with no points here
        crepe_seg = crepe_pts[(crepe_pts[:, 0] >= t) & (crepe_pts[:, 0] <= t1)] if crepe_pts is not None else []
        if segments or len(crepe_seg): # skip windows with nothing to show
            # file name holds the window's start time, zero-padded so the PNGs sort in time order
            _plot_window(x[int(t * sr):int(t1 * sr)].astype(float), sr, t, segments, crepe_seg,
                         fmin, fmax, f"{stem}  {t:.1f}-{t1:.1f} s",
                         out_dir / f"{stem}_{t:07.1f}s.png")
            saved += 1
        t += window
    return saved


def _plot_window(x, sr, t0, segments, crepe_seg, fmin, fmax, title, path):
    """Draw one window: spectrogram of the samples x (starting at t0 s), the contour segments and the CREPE points."""
    # 8 ms frames every 2 ms, SAM-Whistle's spectrogram settings
    f, t, S = spectrogram(x, fs=sr, window="hamming", nperseg=int(0.008 * sr), noverlap=int(0.006 * sr))
    keep = (f >= fmin) & (f <= fmax) # only the frequency rows that are shown
    db = 10 * np.log10(S[keep] + 1e-12) # power in dB; the small constant avoids log(0) in silent bins
    fig, ax = plt.subplots(figsize=(10, 4))
    # darker = louder; values below the 40th percentile are drawn white, so faint background noise is hidden.
    # extent puts the image on the recording's time axis (s) and in kHz, so the contours line up with it
    ax.imshow(db, origin="lower", aspect="auto", cmap="gray_r", vmin=np.percentile(db, 40),
              extent=(t0 + t[0], t0 + t[-1], f[keep][0] / 1e3, f[keep][-1] / 1e3))
    labelled = set() # kinds already in the legend, so each appears there only once
    for kind, s in segments:
        label = None if kind in labelled else kind
        labelled.add(kind)
        ax.plot(s[:, 0], s[:, 1] / 1e3, "--" if kind == "annotation" else "-",
                color=COLORS[kind], lw=1.5, label=label)
    if len(crepe_seg):
        ax.plot(crepe_seg[:, 0], crepe_seg[:, 1] / 1e3, ".", color=COLORS["crepe"], ms=3, label="CREPE")
    ax.set_ylim(fmin / 1e3, fmax / 1e3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def download(url, dest):
    """Download url to dest, unless dest already exists (so each recording is fetched only once)."""
    if not dest.exists():
        print(f"downloading {dest.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True) # two modes: "dclde" and "file"

    # dclde mode: SAM-Whistle's detections from experiment 1 over the six DCLDE test recordings
    d = sub.add_parser("dclde", help="the six DCLDE test recordings from step 1")
    d.add_argument("--results", default=str(SAM_DCLDE), help="folder with outputs/*_dt.bin")
    d.add_argument("--data-dir", default=str(DCLDE_DATA), help="where recordings/annotations are kept")
    d.add_argument("--out", default=None, help="default: <results>/outputs/plots")
    d.add_argument("--stems", nargs="*", default=list(DCLDE_TEST))

    # file mode: any one recording, with whichever overlays are given
    f = sub.add_parser("file", help="any single recording")
    f.add_argument("--audio", required=True)
    f.add_argument("--detections", help="SAM-Whistle .bin (optional, e.g. to view CREPE output alone)")
    f.add_argument("--annotations")
    f.add_argument("--crepe", help="CREPE CSV with columns time,f0,confidence")
    f.add_argument("--out", required=True)

    for p in (d, f): # options shared by both modes
        p.add_argument("--window", type=float, default=3.0, help="seconds per image")
        p.add_argument("--start", type=float)
        p.add_argument("--end", type=float)
        p.add_argument("--fmin", type=float, default=5000)
        p.add_argument("--fmax", type=float, default=50000)
        p.add_argument("--crepe-min-conf", type=float, default=0.1)
    args = ap.parse_args()
    common = dict(window=args.window, start=args.start, end=args.end, fmin=args.fmin, fmax=args.fmax,
                  crepe_min_conf=args.crepe_min_conf)

    if args.mode == "file":
        n = plot_recording(args.audio, args.detections, args.out, args.annotations, args.crepe, **common)
        print(f"saved {n} images to {args.out}")
        return

    # dclde mode: fetch each recording and its annotations if needed, then plot its detections over them
    results, data = Path(args.results), Path(args.data_dir)
    out_root = Path(args.out) if args.out else results / "outputs" / "plots"
    for stem in args.stems:
        species = DCLDE_TEST[stem] # the folder it is in on the NOAA server
        # the .ann annotation file is saved as .bin: the same silbido format, under SAM-Whistle's name for it
        audio, anno = data / "audio" / f"{stem}.wav", data / "anno" / f"{stem}.bin"
        download(f"{DCLDE_URL}{species}/{stem}.wav", audio)
        download(f"{DCLDE_URL}{species}/{stem}.ann", anno)
        n = plot_recording(audio, results / "outputs" / f"{stem}_sam_whistle_dt.bin", out_root / stem, anno, **common)
        print(f"{stem}: saved {n} images to {out_root / stem}")


if __name__ == "__main__":
    main()
