"""Side-by-side comparison of analysts, CREPE and SAM-Whistle on the test whistle samples.

For every sample in SAM-CREPE/experiments/data/derived/sars/windows_3s/ this writes, to
SAM-CREPE/experiments/2-sam-vs-crepe/results/sars/<category>/:

    <name>_compare.png          3 s spectrogram with every track (see the folder README for the legend)
    <name>_panels.png           the same tracks in separate panels: row 1 analysts, row 2 SAM-Whistle's
                                own images, row 3 CREPE (window view + the team's original plot)
    <name>_3s.wav               the 3 s window (copied)
    <name>_crepe.csv            CREPE output, window time
    <name>_crepe_original.png   the teammate's plot of the CREPE run on the original short clip
    <name>_sam.csv              SAM-Whistle detections, window time: whistle, time_s, freq_hz
    <name>_analyst_<who>.csv    each analyst's contour, window time: time_s, freq_hz
    <name>_sam_raw.png, _sam_pred_conf.png, _sam_pred_tonal.png   SAM-Whistle's own images

and at the top of the folder:
    summary.csv             one row per sample and analyst: SAM-Whistle, CREPE and the other analyst
                            measured against that analyst's contour
    analyst_agreement.csv   one row per whistle traced by two analysts: how closely they agree
    README.md is written by hand, not by this script.

Analyst contours: ROCCA's `Time [ms]` is on PAMGuard's clock, not the clip's. Each analyst traced on
their own clip, so that clip is first located in T08_1.WAV (cross-correlation, as in
make_3s_samples.py), then the contour is slid along the spectrogram within that clip (1 ms steps,
100 ms slack) to where it covers the most energy.

Requires: numpy, scipy, matplotlib.   
Assumes you have your virtual environment set up.
Run:  SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/evaluation/make_comparison.py
"""
import csv
import itertools
import re
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
from data_prep.make_3s_samples import locate, read_selections  # noqa: E402
from common.silbido_io import read_silbido  # noqa: E402
from common.paths import (RAW as DATA, WINDOWS_3S as SRC, TEST_SAMPLES as ORIGINAL, COMPARISON_SARS as OUT,  # noqa: E402
                   SAM_SARS as SAM_RESULTS, SAM_INPUT_INDEX as SAM_INDEX)
ANALYSTS = ["alex", "andrew", "jackie"]
ANALYST_STYLE = {"alex": ("#2a78d6", (0, (5, 2))), "andrew": ("#6250d6", (0, (2, 1.5))),
                 "jackie": ("#e87ba4", (0, (8, 2, 2, 2)))}

# One-line descriptions of the team biologist's sample categories (CREPE failure types)
CATEGORY_DESCRIPTION = {
    "Broadband Click Trace": "CREPE's track is disrupted by broadband echolocation clicks",
    "Complete Trace": "CREPE traces the whole whistle (reference cases)",
    "Contour Fragmentation": "CREPE's track breaks into separate pieces",
    "Cut-off Trace": "CREPE's track stops before the whistle ends",
    "Harmonic Pickup": "CREPE follows a harmonic instead of the fundamental",
    "Random Point Placement": "CREPE places scattered points off the whistle",
    "Vague Beginnings and Ends": "CREPE is unclear where the whistle starts and ends",
}

TOL_HZ = 350      # match tolerance - same tolerance in the SAM-Whistle evaluation
TOL_S = 0.006     # time tolerance (6 ms) - a detected point counts as on the analyst's contour only if it is within 6 ms of a contour point; 
                  # the tools place points every 2 to 5.3 ms so they never line up exactly
CREPE_CONF = 0.1  # CREPE confidence cut-off - CREPE points with confidence below 0.1 are ignored as in CREPE's pipeline
SAM_FMIN = 5000   # lowest frequency SAM-Whistle looks at (5 kHz) - it only analyses 5 to 50 kHz so it cannot see whistle parts below this
GRID_S = 0.005    # spacing for checking coverage (5 ms) - the analyst's contour is checked for a match every 5 ms along its length
SLACK_S = 0.1     # search margin (0.1 s) - when lining an analyst's contour up with the spectrogram
                  # it may be placed up to 0.1 s before or after the analyst's clip because a contour can run slightly past the clip it was traced on

def read_rocca(path):
    """Read one analyst contour exported from PAMGuard ROCCA (.csv) as an array of (time in s, frequency in Hz).

    Skips the header row, keeps the first two columns (time in ms, converted to s, and frequency in Hz) and shifts
    the times so the contour starts at 0. ROCCA's times are on PAMGuard's clock, not the recording's so the
    contour's real position in the recording is found later by lining it up with the spectrogram (align()).
    """
    rows = list(csv.reader(open(path, newline="")))[1:]
    a = np.array([(float(r[0]) / 1000, float(r[1])) for r in rows if len(r) >= 2])
    a[:, 0] -= a[0, 0]
    return a


def align(contour, t_spec, f_spec, db, lo, hi):
    """Find where in time an analyst's contour sits on the whistle in the spectrogram.

    The contour is slid along the time axis in 1 ms steps, from `lo` to `hi` seconds. At each position the
    loudness (dB) of the spectrogram under the contour's points is averaged. The position with the loudest
    average is where the contour lies on the whistle.

    Returns that time shift (s) and its margin (dB): how much louder the best position is than the best
    position at least 20 ms away. A large margin means the position is clear-cut; a small one means it
    should be checked by eye.
    """
    fi = np.clip(np.round(contour[:, 1] / (f_spec[1] - f_spec[0])).astype(int), 0, len(f_spec) - 1) # spectrogram row of each contour frequency
    shifts = np.arange(lo, max(lo + 0.001, hi), 0.001) # every position to try, 1 ms apart
    scores = np.array([db[fi, np.clip(np.searchsorted(t_spec, s + contour[:, 0]), 0, len(t_spec) - 1)].mean()
                       for s in shifts]) # average loudness under the contour at each position
    k = int(scores.argmax()) # the loudest position
    far = np.abs(shifts - shifts[k]) > 0.02 # positions at least 20 ms away from it
    return shifts[k], float(scores[k] - (scores[far].max() if far.any() else scores.min()))


def point_coverage(ref, points):
    """Coverage - the share of the reference contour that another track found (0 = none of it, 1 = all of it).

    The reference contour `ref` (time s, frequency Hz; one analyst's contour) is checked every 5 ms (GRID_S).
    A check counts as found if the other track `points` (SAM-Whistle, CREPE or the other analyst) has a point
    within 6 ms (TOL_S) and 350 Hz (TOL_HZ) of it. The same measure is used for all three tracks, which makes
    their scores directly comparable.
    """
    grid = np.arange(ref[0, 0], ref[-1, 0], GRID_S) # the times to check along the reference contour
    if not len(grid) or not len(points):
        return 0.0
    f_ref = np.interp(grid, ref[:, 0], ref[:, 1]) # the reference frequency at each of those times
    order = np.argsort(points[:, 0]) # put the other track's points in time order
    pt, pf = points[order, 0], points[order, 1]
    lo = np.searchsorted(pt, grid - TOL_S) # for each check time: the first point within 6 ms
    hi = np.searchsorted(pt, grid + TOL_S) # ... and the last one
    hit = [h > l and np.any(np.abs(pf[l:h] - fr) <= TOL_HZ) for l, h, fr in zip(lo, hi, f_ref)] # any of them within 350 Hz?
    return float(np.mean(hit)) # share of check times that were found


def measure(ref, sam, crepe):
    """Measure SAM-Whistle and CREPE against one analyst's contour `ref` (time s, frequency Hz).

    `sam` is SAM-Whistle's detections (a list of contours) and `crepe` is CREPE's output (time, pitch, confidence).
    Returns one row of results: what the analyst's contour looks like, how SAM-Whistle did and how CREPE did.
    """
    t0, t1 = ref[0, 0], ref[-1, 0] # where the analyst's whistle starts and ends (its span)
    grid = np.arange(t0, t1, GRID_S) # times along the whistle, every 5 ms
    f_ref = lambda t: np.interp(t, ref[:, 0], ref[:, 1]) # the analyst's frequency at any time t
    m = dict(ref_start_s=round(t0, 3), ref_dur_s=round(t1 - t0, 3), # the analyst's whistle: start and length
             ref_fmin_hz=round(ref[:, 1].min()), ref_fmax_hz=round(ref[:, 1].max()), # lowest and highest frequency
             ref_frac_below_5khz=round(float((f_ref(grid) < SAM_FMIN).mean()), 2)) # share below 5 kHz, which SAM-Whistle cannot see

    # Sort each SAM-Whistle detection that overlaps the whistle in time into one of two groups:
    # - a piece of the whistle - at least half its points (inside the span) are within 350 Hz of the analyst's contour
    # - an extra detection - anything else, labelled near-constant tone, harmonic or other
    pieces, covered, devs = [], np.zeros(len(grid), bool), []
    extra = dict(harmonic=0, tone=0, other=0)
    for w in sam:
        inside = (w[:, 0] >= t0) & (w[:, 0] <= t1) # this detection's points during the whistle
        if not inside.any():
            continue # not during the whistle: ignore it
        p = w[inside]
        on = np.abs(p[:, 1] - f_ref(p[:, 0])) <= TOL_HZ # which of those points are within 350 Hz of the analyst
        if on.mean() >= 0.5: # a piece of the whistle
            pieces.append((p[:, 0].min(), p[:, 0].max())) # when the piece starts and ends
            devs.extend(np.abs(p[on, 1] - f_ref(p[on, 0]))) # how far its points are from the analyst (Hz)
            covered |= (grid >= p[:, 0].min()) & (grid <= p[:, 0].max()) # the times the piece spans
        elif np.ptp(w[:, 1]) < 1000 and np.ptp(w[:, 0]) > 0.1:
            extra["tone"] += 1 # near-constant tone - frequency changes by less than 1 kHz over more than 100 ms
        elif min(abs(np.median(p[:, 1] / f_ref(p[:, 0])) - h) / h for h in (2, 3, 0.5)) < 0.08:
            extra["harmonic"] += 1 # harmonic - within 8% of 2, 3 or 0.5 times the analyst's frequency
        else:
            extra["other"] += 1 # anything else
    others = sum(extra.values()) # total extra detections
    pieces.sort() # pieces in time order
    gaps = [b[0] - a[1] for a, b in zip(pieces, pieces[1:]) if b[0] > a[1]] # silent time between one piece and the next
    sam_points = np.vstack(sam) if sam else np.zeros((0, 2)) # every SAM-Whistle point in the window, for coverage
    m.update(sam_pieces=len(pieces), # number of pieces (1 = found in one go)
             sam_coverage=round(float(covered.mean()), 2), # share of the whistle's time inside a piece (ignores frequency)
             sam_point_coverage=round(point_coverage(ref, sam_points), 2), # coverage (see point_coverage)
             sam_dev_hz=round(float(np.mean(devs))) if devs else "", # average distance of the pieces from the analyst (Hz)
             sam_gaps_ms=" ".join(f"{1000 * g:.0f}" for g in gaps), # length of each gap between pieces (ms)
             sam_other_detections=others, sam_extra_harmonic=extra["harmonic"],
             sam_extra_tone=extra["tone"], sam_extra_other=extra["other"],
             sam_missed_start_ms=round(1000 * (pieces[0][0] - t0)) if pieces else "", # whistle start missed (ms)
             sam_missed_end_ms=round(1000 * (t1 - pieces[-1][1])) if pieces else "") # whistle end missed (ms)

    # CREPE: its confident points during the whistle, sorted into on the whistle / at a harmonic / elsewhere
    conf = crepe[crepe[:, 2] > CREPE_CONF] # CREPE points with confidence above 0.1
    c = conf[(conf[:, 0] >= t0) & (conf[:, 0] <= t1)] # ... during the whistle
    m["crepe_point_coverage"] = round(point_coverage(ref, conf[:, :2]), 2) # coverage (see point_coverage)
    if len(c):
        fr = f_ref(c[:, 0]) # the analyst's frequency at each CREPE point
        on = np.abs(c[:, 1] - fr) <= TOL_HZ # on the whistle - within 350 Hz
        ratio = c[:, 1] / fr # CREPE's frequency divided by the analyst's
        harm = ~on & ((np.abs(ratio - 2) < 0.1) | (np.abs(ratio - 0.5) < 0.05)) # harmonic - about twice or half the frequency
        m.update(crepe_frames=len(c), crepe_on_frac=round(float(on.mean()), 2), # number of points, share on the whistle
                 crepe_harmonic_frac=round(float(harm.mean()), 2), # share at a harmonic
                 crepe_off_frac=round(float((~on & ~harm).mean()), 2)) # share elsewhere (for example on a background tone)
    else:
        m.update(crepe_frames=0, crepe_on_frac="", crepe_harmonic_frac="", crepe_off_frac="") # no confident CREPE points
    return m


def agreement(a, b):
    """How closely two analysts' contours `a` and `b` of the same whistle agree (human agreement)."""
    lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0]) # the time both contours run (their overlap)
    grid = np.arange(lo, hi, GRID_S) # times in the overlap, every 5 ms
    diff = np.abs(np.interp(grid, a[:, 0], a[:, 1]) - np.interp(grid, b[:, 0], b[:, 1])) if len(grid) else np.array([]) # frequency difference at each time (Hz)
    return dict(start_diff_ms=round(1000 * (b[0, 0] - a[0, 0])), end_diff_ms=round(1000 * (b[-1, 0] - a[-1, 0])), # how much later B starts and ends (ms)
                dur_a_s=round(a[-1, 0] - a[0, 0], 3), dur_b_s=round(b[-1, 0] - b[0, 0], 3), # length of each contour (s)
                overlap_s=round(max(0.0, hi - lo), 3), # how long both run (s)
                mean_freq_diff_hz=round(float(diff.mean())) if len(diff) else "", # average frequency difference (Hz)
                frac_within_350hz=round(float((diff <= TOL_HZ).mean()), 2) if len(diff) else "", # share of the overlap within 350 Hz
                b_covers_a=round(point_coverage(a, b), 2), a_covers_b=round(point_coverage(b, a), 2)) # coverage of each contour by the other


def heading(fig, category, lines):
    """Figure title - the category name in large type, then its description and the subtitle `lines` below it."""
    fig.suptitle(category, fontsize=16, fontweight="bold", y=0.995, va="top")
    text = CATEGORY_DESCRIPTION.get(category, "") + "\n" + "\n".join(lines)
    fig.text(0.5, 0.955, text, ha="center", va="top", fontsize=10.5, linespacing=1.5)


def plot(x, sr, refs, sam, crepe, span, category, lines, path):
    """Draw every track on one spectrogram of the 3 s window and save it as `<name>_compare.png`.

    `x` is the window's audio, `refs` the analysts' contours, `sam` SAM-Whistle's detections, `crepe` CREPE's
    output and `span` the start and end of the target whistle (shaded).
    """
    f, t, S = spectrogram(x.astype(float), fs=sr, window="hamming", nperseg=768, noverlap=576) # 8 ms frames every 2 ms (at 96 kHz)
    keep = (f >= 2000) & (f <= 30000) # show 2 to 30 kHz, where these whistles are
    db = 10 * np.log10(S[keep] + 1e-12) # loudness in decibels
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(top=0.76, bottom=0.1, left=0.07, right=0.98)
    heading(fig, category, lines)
    ax.imshow(db, origin="lower", aspect="auto", cmap="gray_r", vmin=np.percentile(db, 40), # darker = louder; the quietest 40% is white
              extent=(t[0], t[-1], f[keep][0] / 1e3, f[keep][-1] / 1e3))
    if span:
        ax.axvspan(*span, color="#eda100", alpha=0.12, lw=0) # shade the target whistle
    ax.axhline(SAM_FMIN / 1e3, color="#52514e", ls=":", lw=1) # dotted line at 5 kHz - SAM-Whistle sees nothing below it
    # drawing order: CREPE points underneath, analysts' dashes, SAM-Whistle lines on top
    c = crepe[crepe[:, 2] > CREPE_CONF] # CREPE points with confidence above 0.1
    if len(c):
        ax.plot(c[:, 0], c[:, 1] / 1e3, "o", color="#1baf7a", ms=4.5, alpha=0.45, mew=0,
                label="CREPE (confidence > 0.1)", zorder=2)
    for who, ref in refs.items(): # each analyst's contour in their own dash style
        color, dash = ANALYST_STYLE[who]
        ax.plot(ref[:, 0], ref[:, 1] / 1e3, color=color, ls=dash, lw=1.4, label=f"Analyst: {who.title()}",
                zorder=3)
    for i, w in enumerate(sam): # each SAM-Whistle detection as an orange line
        ax.plot(w[:, 0], w[:, 1] / 1e3, "-", color="#eb6834", lw=1.3, label="SAM-Whistle" if i == 0 else None,
                zorder=4)
        ax.plot(w[[0, -1], 0], w[[0, -1], 1] / 1e3, "|", color="#eb6834", ms=7, mew=1.5, zorder=4) # ticks at its start and end
    ax.set_ylim(2, 30)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time in Window (s)")
    ax.set_ylabel("Frequency (kHz)")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _spectrogram_axes(ax, t, f, db, span, title):
    """Draw a spectrogram panel (2 to 30 kHz, darker = louder, target whistle shaded) used by plot_panels."""
    ax.imshow(db, origin="lower", aspect="auto", cmap="gray_r", vmin=np.percentile(db, 40),
              extent=(t[0], t[-1], f[0] / 1e3, f[-1] / 1e3))
    if span:
        ax.axvspan(*span, color="#eda100", alpha=0.12, lw=0)
    ax.set_ylim(2, 30)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time in Window (s)", fontsize=9)
    ax.set_ylabel("Frequency (kHz)", fontsize=9)
    ax.set_title(title, fontsize=11)


def plot_panels(x, sr, refs, crepe, span, sam_pngs, category, lines, path):
    """Save `<name>_panels.png` - the same whistle in three rows: the analysts' contours (one panel each),
    SAM-Whistle's own images (its spectrogram, its confidence map and its contours) and CREPE's points."""
    f, t, S = spectrogram(x.astype(float), fs=sr, window="hamming", nperseg=768, noverlap=576) # same spectrogram as plot()
    keep = (f >= 2000) & (f <= 30000)
    f, db = f[keep], 10 * np.log10(S[keep] + 1e-12)
    fig = plt.figure(figsize=(18, 15.5))
    top, *rows = fig.subfigures(4, 1, height_ratios=[0.2, 1, 1, 1])
    top.text(0.5, 0.9, category, ha="center", va="top", fontsize=18, fontweight="bold")
    top.text(0.5, 0.45, CATEGORY_DESCRIPTION.get(category, "") + "\n" + "\n".join(lines),
             ha="center", va="top", fontsize=12, linespacing=1.5)
    for r in rows:
        r.subplots_adjust(top=0.82, bottom=0.14, left=0.05, right=0.98, wspace=0.12)

    # Row 1: one panel per analyst, each with only that analyst's contour
    analysts = list(refs.items()) or [(None, None)]
    axes = np.atleast_1d(rows[0].subplots(1, len(analysts)))
    rows[0].suptitle("Row 1: Manual Contours by Analysts (PAMGuard ROCCA)", fontsize=12.5, fontweight="bold",
                     x=0.01, ha="left", y=0.97)
    for ax, (who, ref) in zip(axes, analysts):
        _spectrogram_axes(ax, t, f, db, span, f"Analyst: {who.title()}" if who else "No Analyst Contour")
        if ref is not None:
            color, dash = ANALYST_STYLE[who]
            ax.plot(ref[:, 0], ref[:, 1] / 1e3, color=color, ls=dash, lw=1.8)

    # Row 2: SAM-Whistle's own images, copied from its Colab output
    axes = np.atleast_1d(rows[1].subplots(1, len(sam_pngs) or 1))
    rows[1].suptitle("Row 2: SAM-Whistle (its own images; 3.006 s window, 5 to 50 kHz)", fontsize=12.5,
                     fontweight="bold", x=0.01, ha="left", y=0.97)
    for ax, (label, png) in zip(axes, sam_pngs or [("Missing", None)]):
        if png is not None:
            ax.imshow(plt.imread(png), aspect="auto")
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    # Row 3: CREPE's confident points on the spectrogram
    ax = rows[2].subplots(1, 1)
    rows[2].suptitle("Row 3: CREPE Pitch Track (Best et al. bottlenose model)", fontsize=12.5,
                     fontweight="bold", x=0.01, ha="left", y=0.97)
    _spectrogram_axes(ax, t, f, db, span, "Pitch Estimates with CREPE Confidence above 0.1")
    c = crepe[crepe[:, 2] > CREPE_CONF]
    if len(c):
        ax.plot(c[:, 0], c[:, 1] / 1e3, "o", color="#1baf7a", ms=4, alpha=0.6, mew=0)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    """Build the whole comparison folder: for each test whistle, its figures, its tracks as CSVs and its
    measurements, then summary.csv and analyst_agreement.csv for all whistles."""
    sr, rec = wavfile.read(DATA / "T08_1.WAV") # the full recording (96 kHz)
    if rec.ndim > 1:
        rec = rec[:, 0] # keep the first channel only
    selections = read_selections() # the Raven selection table: where each whistle is
    index = list(csv.DictReader(open(SRC / "index.csv", newline=""))) # the 35 test samples and their 3 s windows
    sam_win = {int(r["selection"]): float(r["window_start_in_T08_1_s"]) # where SAM-Whistle's window starts in the recording
               for r in csv.DictReader(open(SAM_INDEX, newline=""))}
    traced = {a: {int(re.search(r"sel_(\d+)", p.name, re.I).group(1)): p # for each analyst: selection number -> their contour file
                  for p in (DATA / "manual_contours" / a).glob("*.csv")} for a in ANALYSTS}
    if OUT.exists():
        for p in OUT.iterdir(): # empty the output folder before rebuilding it, but keep the hand-written README
            if p.name != "README.md":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    summary, agree, located = [], [], {}
    for r in index: # one test sample at a time
        sel, cat = int(r["selection"]), r["category"] # its selection number and category
        name = r["file"].replace("_3s.wav", "")
        out = OUT / cat # one output folder per category
        out.mkdir(parents=True, exist_ok=True)
        _, x = wavfile.read(SRC / cat / r["file"]) # the sample's 3 s window of audio
        w3_start = float(r["window_start_s"]) # where the window starts in the recording (s)
        win_dur = len(x) / sr # its length (s)

        # SAM-Whistle detections, moved from the time of SAM-Whistle's window into the time of this window
        stem = f"T08_1_sel_{sel:03d}"
        shift = sam_win[sel] - w3_start # the difference between the two windows' start times
        sam = [w + [shift, 0] for w in read_silbido(SAM_RESULTS / f"{stem}_sam_whistle_dt.bin")]
        with open(out / f"{name}_sam.csv", "w", newline="") as fo: # save them as a CSV: whistle number, time, frequency
            wr = csv.writer(fo)
            wr.writerow(["whistle", "time_s", "freq_hz"])
            for i, w in enumerate(sam):
                wr.writerows([i, f"{t:.4f}", f"{fq:.1f}"] for t, fq in w)
        for kind in ["1.raw", "4.pred_conf", "2.pred_tonal"]: # copy SAM-Whistle's own images (spectrogram, confidence, contours)
            src = SAM_RESULTS / "outputs_sars" / "0.5" / stem / f"0_{kind}.png"
            if src.exists():
                shutil.copy(src, out / f"{name}_sam_{kind.split('.')[1]}.png")

        # CREPE (already in this window's time), plus the teammate's original CREPE plot of the short clip
        shutil.copy(SRC / cat / r["file"], out / r["file"]) # copy the window's audio
        original_png = next((ORIGINAL / cat).glob(f"{name}_f0*.png"), None)
        if original_png:
            shutil.copy(original_png, out / f"{name}_crepe_original.png")
        crepe_src = SRC / cat / r["crepe"]
        shutil.copy(crepe_src, out / f"{name}_crepe.csv")
        crepe = np.array([(float(c["time"]), float(c["f0"]), float(c["confidence"])) # CREPE's output: time, pitch, confidence
                          for c in csv.DictReader(open(crepe_src, newline=""))]).reshape(-1, 3)

        # Every analyst who traced this selection: find their clip in the recording, then line their contour up
        # with the whistle in the spectrogram (ROCCA's own times cannot be used, see read_rocca)
        f_s, t_s, S = spectrogram(x.astype(float), fs=sr, nperseg=1024, noverlap=512) # about 10.7 ms frames every 5.3 ms
        db = 10 * np.log10(S + 1e-12) # loudness in decibels
        db -= np.median(db, axis=1, keepdims=True) # remove the steady background noise at each frequency, leaving the whistle to stand out
        refs, info = {}, {}
        for who in ANALYSTS:
            if sel not in traced[who]:
                continue # this analyst did not trace this whistle
            contour = read_rocca(traced[who][sel])
            if (who, sel) not in located: # find the analyst's clip in the recording (once per clip)
                csr, clip = wavfile.read(traced[who][sel].with_suffix(".wav"))
                assert csr == sr
                start, score = locate(rec, sr, clip if clip.ndim == 1 else clip[:, 0], selections[sel], 10)
                located[(who, sel)] = (start / sr, len(clip) / csr, score)
            clip_start, clip_dur, score = located[(who, sel)]
            c0 = clip_start - w3_start # where the clip starts in this window (s)
            lo = max(0.0, c0 - SLACK_S) # earliest start to try for the contour
            hi = max(lo, min(win_dur, c0 + clip_dur + SLACK_S) - contour[-1, 0]) # latest start to try
            s, margin = align(contour, t_s, f_s, db, lo, hi) # the best start, and how clear-cut it is
            refs[who] = contour + [s, 0] # the contour, now in this window's time
            info[who] = dict(analyst_clip_start_in_T08_1_s=round(clip_start, 4),
                             analyst_clip_match_r=round(score, 4), align_margin_db=round(margin, 1))
            with open(out / f"{name}_analyst_{who}.csv", "w", newline="") as fo: # save the placed contour
                wr = csv.writer(fo)
                wr.writerow(["time_s", "freq_hz"])
                wr.writerows([f"{t:.4f}", f"{fq:.2f}"] for t, fq in refs[who])

        # Measurements: SAM-Whistle, CREPE and the other analyst, each against every analyst's contour
        first = None
        for who, ref in refs.items():
            m = measure(ref, sam, crepe)
            others = [o for o in refs if o != who]
            row = dict(category=cat, selection=sel, analyst=who, n_analysts=len(refs), **info[who], **m,
                       other_analyst=others[0] if others else "",
                       other_analyst_point_coverage=round(point_coverage(ref, refs[others[0]]), 2) if others else "") # human agreement
            summary.append(row)
            first = first or row # the first analyst's row is used for the figure titles
        for a, b in itertools.combinations(refs, 2): # every pair of analysts on this whistle
            agree.append(dict(category=cat, selection=sel, analyst_a=a, analyst_b=b, **agreement(refs[a], refs[b])))

        # Figures: the title lines, then the overlay figure and the three-row panel figure
        names = ", ".join(w.title() for w in refs) or "None"
        sub = f"Selection {sel}   |   Shaded: Target Whistle   |   Analysts: {names}"
        lines = [sub]
        if first:
            cov = (f"Coverage of {first['analyst'].title()}'s contour:   SAM-Whistle "
                   f"{first['sam_point_coverage']:.0%} ({first['sam_pieces']} piece(s))   |   "
                   f"CREPE {first['crepe_point_coverage']:.0%}")
            if first["other_analyst"]:
                cov += f"   |   {first['other_analyst'].title()} {first['other_analyst_point_coverage']:.0%}"
            lines.append(cov)
        span = (first["ref_start_s"], first["ref_start_s"] + first["ref_dur_s"]) if first else None
        plot(x, sr, refs, sam, crepe, span, cat, lines, out / f"{name}_compare.png")
        sam_pngs = [(label, out / f"{name}_sam_{kind}.png")
                    for label, kind in [("Spectrogram Analysed by SAM-Whistle", "raw"),
                                        ("Pixels with Whistle Confidence above 0.5", "pred_conf"),
                                        ("Whistle Contours Traced by Graph Search (one colour per contour)",
                                         "pred_tonal")]
                    if (out / f"{name}_sam_{kind}.png").exists()]
        plot_panels(x, sr, refs, crepe, span, sam_pngs, cat, [sub], out / f"{name}_panels.png")
        print(f"{cat:26s} sel {sel:3d}: analysts {', '.join(refs)}")

    # The two tables for all whistles: summary.csv (one row per whistle and analyst) and analyst_agreement.csv
    # (one row per whistle traced by two analysts)
    for fname, rows in [("summary.csv", summary), ("analyst_agreement.csv", agree)]:
        keys = list(dict.fromkeys(k for s in rows for k in s))
        with open(OUT / fname, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
    print(f"\n{len(index)} samples, {len(summary)} sample-analyst rows, {len(agree)} analyst pairs -> {OUT}")


if __name__ == "__main__":
    main()
