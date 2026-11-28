"""Side-by-side figures: for each selection, one panel per run over the same spectrogram, to see how the traces change.

In each panel:
    background      the spectrogram of the audio SAM-Whistle ran on (<inputs>/<selection>/sam_input.wav)
    dashed black    the analysts' traces
    coloured lines  the run's contours that are mostly on an analyst's whistle, one colour per contour, so a
                    whistle found in 3 pieces shows 3 colours and a whistle found in one piece shows one
    thin red        the run's other contours (stray detections, or sounds the analysts did not trace)
    end marks       a short vertical bar at each contour's start and end, so separate contours (two sets of
                    marks) can be told from one joined contour (marks only at its two ends)
    circles         points join added in a gap (map, CREPE, harmonic or filled in), from <run>/<selection>_provenance.csv
    triangles       points extend added at a start or end
Panel titles give the selection's scores from the evaluation file, if one is given (--eval): coverage, pieces
and other detections during the whistle, each the mean over the selection's analysts.

"On an analyst's whistle" is the scorer's rule (evaluate_contours.py), so the colours match the scores: of the
contour's points inside the analyst's span, at least half are within 350 Hz of the trace. A contour that runs on
past the whistle therefore still counts as on it, and the overrun is visible as the part beyond the dashed line.

This script reads the analysts' traces, so it lives here, outside SAM-CREPE. It reads the run folders and writes
only the method's output folder (SAM_CREPE_OUTPUTS or SAM-CREPE/outputs)/<name>/ (default figures_<runs>), one PNG per selection; refuses if it exists, unless --replace.

Run with SAM-CREPE's environment, from the repo root, for example:
    SAM-CREPE\\.venv\\Scripts\\python SAM-CREPE\\experiments\\evaluation\\plot_runs.py --runs R0 R1 R4m R6 --eval SAM-CREPE\\outputs\\evaluation.csv
    SAM-CREPE\\.venv\\Scripts\\python SAM-CREPE\\experiments\\evaluation\\plot_runs.py --runs R0 R6 --stems T08_1_sel_026 T08_1_sel_040
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

SAM_CREPE = Path(__file__).resolve().parents[2]      # this file is SAM-CREPE/experiments/evaluation/plot_runs.py
sys.path.insert(0, str(SAM_CREPE))                   # the method: store, helpers
sys.path.insert(1, str(SAM_CREPE / "experiments"))   # common
from store import OUTPUTS, output_dir  # noqa: E402
from helpers.paths import DEFAULT_INPUTS  # noqa: E402
from helpers.model_outputs import file_offsets  # noqa: E402
from helpers.silbido_io import read_silbido  # noqa: E402
from common.analyst_reference import load_analysts  # noqa: E402

TOL_HZ = 350
# colours: categorical palette (dataviz reference palette), contours first, then the two provenance marks
CONTOUR_COLOURS = ["#2a78d6", "#e87ba4", "#6250d6", "#1baf7a"]
STRAY_COLOUR = "#e34948"
JOIN_COLOUR, EXTEND_COLOUR = "#eb6834", "#eda100"
INK, MUTED = "#0b0b0b", "#52514e"
JOIN_SOURCES = {"map", "crepe", "harmonic", "interpolated"}


def on_whistle(points, analysts):
    """The scorer's rule (evaluate_contours.costs): True if the contour has points inside an analyst's span and at
    least half of THOSE are within TOL_HZ of the trace. A contour that runs on past the whistle (an overrun) still
    counts, as it does in the scores."""
    for t, f in analysts.values():
        inside = (points[:, 0] >= t[0]) & (points[:, 0] <= t[-1])
        if inside.any() and np.mean(np.abs(points[inside, 1] - np.interp(points[inside, 0], t, f)) <= TOL_HZ) >= 0.5:
            return True
    return False


def load_run(run_dir, stem, offset_s):
    """The run's contours on the recording's clock, and (if it has a provenance file) every point's source:
    a list of (points [n x 2], sources or None)."""
    contours = [np.column_stack([w[:, 0] + offset_s, w[:, 1]]) for w in read_silbido(run_dir / f"{stem}.bin")]
    prov = run_dir / f"{stem}_provenance.csv"
    if not prov.exists():
        return [(c, None) for c in contours]
    by_whistle = defaultdict(list)
    for r in csv.DictReader(open(prov, newline="")):
        by_whistle[int(r["whistle"])].append(r["source"])
    # provenance rows are written in the same whistle order as the .bin
    return [(c, by_whistle.get(k)) for k, c in enumerate(contours)]


def source_kind(source):
    """'join', 'extend' or None (SAM-Whistle's own point)."""
    if source.startswith("extend"):
        return "extend"
    return "join" if source in JOIN_SOURCES else None


def scores(eval_csv):
    """{(run, stem): (coverage, pieces, other detections)}, each the mean over the selection's analysts."""
    out = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(eval_csv, newline="")):
        for key in ("sam_point_coverage", "sam_pieces", "sam_other_detections"):
            if r[key] not in ("", "nan"):
                out[(r["set"], r["stem"])][key].append(float(r[key]))
    return {k: tuple(np.mean(v[key]) if v[key] else np.nan
                     for key in ("sam_point_coverage", "sam_pieces", "sam_other_detections")) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="run folders in the method's output folder, one panel each, in this order")
    ap.add_argument("--eval", help="evaluation file from evaluate_contours.py, for the scores in the panel titles")
    ap.add_argument("--inputs", default=str(DEFAULT_INPUTS), help="inputs folder (for sam_input.wav and the time offsets)")
    ap.add_argument("--stems", nargs="*", help="only these selections (default: all in the first run)")
    ap.add_argument("--name", help="output folder in the method's output folder (default figures_<runs>)")
    ap.add_argument("--replace", action="store_true", help="delete and redo an existing figures folder of the same name")
    args = ap.parse_args()

    inputs = Path(args.inputs)
    run_dirs = {run: OUTPUTS / run for run in args.runs}
    for run, d in run_dirs.items():
        if not d.is_dir():
            sys.exit(f"run folder not found: {d}")
    stems = args.stems or sorted(p.stem for p in run_dirs[args.runs[0]].glob("*.bin"))
    score = scores(args.eval) if args.eval else {}
    out = output_dir(args.name or "figures_" + "_".join(args.runs), replace=args.replace)

    for stem in stems:
        folder = inputs / stem
        off = file_offsets(folder)
        analysts = load_analysts(stem)
        sr, x = wavfile.read(folder / "sam_input.wav")
        x = x.astype(np.float64)
        # SAM-Whistle's frames: 8 ms (1536 samples at 192 kHz), 2 ms hop; times to frame centres on the recording's clock
        f_hz, t_s, sxx = spectrogram(x, fs=sr, nperseg=1536, noverlap=1536 - 384, window="hann")
        t0 = off["sam_input.wav"]                                   # window start on the recording's clock
        db = 10 * np.log10(sxx + 1e-20)
        all_f = np.concatenate([f for _, f in analysts.values()]) if analysts else np.array([5000, 25000])
        f_lo, f_hi = max(2000, all_f.min() - 3000), min(50000, all_f.max() + 4000)
        band = (f_hz >= f_lo) & (f_hz <= f_hi)
        vmin, vmax = np.percentile(db[band], [60, 99.9])           # light background, so the traces stand out

        fig, axes = plt.subplots(1, len(args.runs), figsize=(4.3 * len(args.runs), 4.0), sharey=True, squeeze=False)
        for ax, run in zip(axes[0], args.runs):
            ax.pcolormesh(t_s, f_hz[band] / 1000, db[band], cmap="Greys", vmin=vmin, vmax=vmax, shading="auto",
                          rasterized=True, alpha=0.55)
            for t, f in analysts.values():
                ax.plot(t - t0, f / 1000, ls=(0, (4, 3)), lw=1.4, c=INK, zorder=3)
            k = 0
            for points, sources in load_run(run_dirs[run], stem, off["sam_detections.bin"]):
                tt, ff = points[:, 0] - t0, points[:, 1] / 1000
                if on_whistle(points, analysts):
                    colour = CONTOUR_COLOURS[min(k, len(CONTOUR_COLOURS) - 1)]
                    k += 1
                    ax.plot(tt, ff, c=colour, lw=2.0, zorder=4)
                else:
                    colour = STRAY_COLOUR
                    ax.plot(tt, ff, c=colour, lw=1.0, zorder=2)
                # where this contour starts and ends: separate contours show separate end marks, one joined
                # contour shows marks only at its two ends
                ax.scatter(tt[[0, -1]], ff[[0, -1]], s=36, c=colour, marker="|", linewidths=1.6, zorder=6)
                if sources and len(sources) == len(points):
                    kinds = np.array([source_kind(s) for s in sources], dtype=object)
                    for kind, colour, marker in (("join", JOIN_COLOUR, "o"), ("extend", EXTEND_COLOUR, "^")):
                        sel = kinds == kind
                        if sel.any():
                            ax.scatter(tt[sel], ff[sel], s=16, c=colour, marker=marker, edgecolors="white",
                                       linewidths=0.4, zorder=5)
            title = run
            if (run, stem) in score:
                cov, pieces, other = score[(run, stem)]
                title += f"\ncoverage {cov:.2f}   pieces {pieces:.1f}   other {other:.1f}"
            ax.set_title(title, fontsize=9, color=INK, loc="left")
            ax.set_xlabel("s", fontsize=8, color=MUTED)
            ax.tick_params(labelsize=7, colors=MUTED)
            ax.set_ylim(f_lo / 1000, f_hi / 1000)
        axes[0][0].set_ylabel("kHz", fontsize=8, color=MUTED)
        legend = [Line2D([], [], c=INK, ls=(0, (4, 3)), lw=1.4, label="analysts"),
                  Line2D([], [], c=CONTOUR_COLOURS[0], lw=2, label="contour on a whistle (one colour each)"),
                  Line2D([], [], c=STRAY_COLOUR, lw=1.0, label="other contour"),
                  Line2D([], [], ls="", marker="|", c=INK, markersize=8, mew=1.6, label="contour start / end"),
                  Line2D([], [], ls="", marker="o", mfc=JOIN_COLOUR, mec="white", label="added by join"),
                  Line2D([], [], ls="", marker="^", mfc=EXTEND_COLOUR, mec="white", label="added by extend")]
        fig.legend(handles=legend, loc="lower center", ncol=6, fontsize=8, frameon=False)
        sel_no = stem.split("_sel_")[-1]
        category = ""
        sample = folder / "sample.json"
        if sample.exists():
            import json
            category = ", ".join(json.loads(sample.read_text()).get("categories", []))
        fig.suptitle(f"selection {sel_no}" + (f" ({category})" if category else ""), fontsize=11, color=INK, x=0.01,
                     ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, 0.95))
        fig.savefig(out / f"{stem}.png", dpi=130)
        plt.close(fig)
        print(f"{stem}: written")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
