"""Figure for experiment 4: what SAM-Whistle's confidence map and CREPE's scores look like for one whistle.

Top two panels: each tool's scores over the whole whistle as a heat map (darker blue = higher score), with the
analysts' traces and SAM-Whistle's detected lines drawn on top. 
Bottom panels: each tool's scores at two single moments inside SAM-Whistle's gaps (marked 1 and 2 above). 
Also prints those two moments' numbers.

Writes results/g2_example_<sel>.png.

Run from the repository root:
    SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/4-gap-evidence/plot_evidence_example.py [--stem T08_1_sel_026]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1])) # lets Python find experiments/common/
from common.paths import GAP_EVIDENCE  # noqa: E402
from common.model_outputs import load_model_outputs  # noqa: E402
from common.analyst_reference import load_analysts, reference_on  # noqa: E402
import check_evidence as ce  # noqa: E402  (same folder)

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e" # background, text and secondary text colours
SAM_COL, BAND_COL = "#eb6834", "#0b0b0b" # SAM-Whistle's lines (orange) and the analysts' traces (black)
SCORE_COL, WINDOW_COL = "#2a78d6", "#cde2fb" # bottom panels: the score line (blue) and the analysts' window (pale blue)
BLUES = LinearSegmentedColormap.from_list( # heat map colours: white (score 0) to dark blue (score 1)
    "seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stem", default="T08_1_sel_026")
    args = ap.parse_args()

    o = load_model_outputs(args.stem) # the map, CREPE's scores and SAM-Whistle's detections
    an = load_analysts(args.stem) # the analysts' traces
    ref_c = reference_on(o.conf.t, an) # the analysts' line read at the map's frame times
    ref_k = reference_on(o.crepe.t, an) # ... and at CREPE's frame times
    g_c = ce.frame_groups(o.conf, ref_c, o.sam) # each map frame's group (A, b, B, C, D)
    s_c = ce.frame_scores(o.conf, g_c) # each map frame's whistle score
    g_k = ce.frame_groups(o.crepe, ref_k, o.sam) # the same for CREPE
    s_k = ce.frame_scores(o.crepe, g_k)
    j_of = np.clip(np.searchsorted(o.crepe.t, o.conf.t), 0, len(o.crepe.t) - 1) # the CREPE frame 1 ms after each map frame (same audio)

    # Pick two moments in SAM-Whistle's gaps (group B) where the analysts agree within about 2 map rows:
    # moment 1 - the map still sees the whistle; moment 2 - the map is blank (and CREPE's top choice is on the whistle, if possible)
    B = np.flatnonzero(g_c.group == "B") # gap frames
    narrow = (ref_c.hi - ref_c.lo) <= 200 # the analysts agree within 200 Hz
    seen = [i for i in B if s_c.on[i] >= 0.9 and narrow[i] and not g_c.bendy[i]] # map score 0.9 or more
    blank = [i for i in B if s_c.on[i] < 0.1 and narrow[i]] # map score below 0.1
    blank_crepe = [i for i in blank if s_k.on[j_of[i]] >= 0.1 and not s_k.top_off[j_of[i]]] or blank # ... where CREPE shows the whistle
    m1, m2 = seen[len(seen) // 2], blank_crepe[len(blank_crepe) // 2] # the middle one of each list
    t0 = o.conf.t[ref_c.n > 0][0] - 0.06 # plot from 60 ms before the analysts' start
    t1 = o.conf.t[ref_c.n > 0][-1] + 0.06 # ... to 60 ms after their end

    # Print the two moments' numbers: each tool's score at every frequency near the whistle
    for label, i in (("Moment 1 (gap, map still sees the whistle)", m1), ("Moment 2 (gap, map blank)", m2)):
        j = j_of[i] # the matching CREPE frame
        lo, hi = ref_c.lo[i], ref_c.hi[i] # the analysts' line at this moment (Hz)
        print(f"\n=== {label}: {o.conf.t[i]:.3f} s; analysts' band {lo:.0f}-{hi:.0f} Hz ===")
        print("Confidence map, one column (rows 125 Hz apart):")
        for r in np.flatnonzero((o.conf.f >= lo - 1000) & (o.conf.f <= hi + 1000)): # map rows within 1 kHz of the whistle
            mark = "  <- whistle window" if lo - 150 <= o.conf.f[r] <= hi + 150 else ""
            print(f"   {o.conf.f[r]:8.0f} Hz  {o.conf.values[i, r]:.3f}{mark}")
        print("CREPE, one frame (360 bins, 20 cents apart):")
        for b in np.flatnonzero((o.crepe.f >= lo - 1000) & (o.crepe.f <= hi + 1000)): # CREPE bins within 1 kHz of the whistle
            mark = "  <- whistle window" if lo - 150 <= o.crepe.f[b] <= hi + 150 else ""
            print(f"   {o.crepe.f[b]:8.0f} Hz  {o.crepe.values[j, b]:.4f}{mark}")
        k = np.argmax(o.crepe.values[j]) # CREPE's top choice at this moment
        print(f"   CREPE's top pick: {o.crepe.f[k]:.0f} Hz ({o.crepe.values[j, k]:.3f})")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13, 9.4), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.25, 1], hspace=0.55, wspace=0.18) # two heat maps, then the moments

    def heat(ax, grid, title):
        """One tool's scores as a heat map (time across, frequency up, darker blue = higher score), with the
        analysts' traces, SAM-Whistle's detected lines and the two chosen moments drawn on top."""
        tsel = (grid.t >= t0) & (grid.t <= t1) # frames in the plotted time range
        fsel = (grid.f >= 4000) & (grid.f <= 26000) # frequencies from 4 to 26 kHz
        im = ax.pcolormesh(grid.t[tsel] - t0, grid.f[fsel] / 1000, grid.values[np.ix_(tsel, fsel)].T,
                           cmap=BLUES, vmin=0, vmax=1, shading="nearest", rasterized=True)
        for t, f in an.values(): # each analyst's trace as a black dashed line
            ax.plot(t - t0, f / 1000, color=BAND_COL, lw=1.0, ls=(0, (2, 2)))
        for t, f in o.sam: # SAM-Whistle's detected lines as orange dots
            ax.plot(t - t0, f / 1000, ".", color=SAM_COL, ms=2.2)
        for m, lab in ((m1, "1"), (m2, "2")): # vertical lines at the two moments shown below
            x = o.conf.t[m] - t0
            ax.axvline(x, color=INK2, lw=0.8)
            ax.text(x, 25.4, lab, ha="center", va="bottom", color=INK, fontsize=9, fontweight="bold")
        ax.set_xlim(0, t1 - t0)
        ax.set_ylim(4, 26)
        ax.set_ylabel("Frequency (kHz)")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_facecolor(SURFACE)
        return im

    ax1 = fig.add_subplot(gs[0, :]) # top: the confidence map
    im = heat(ax1, o.conf, "SAM-Whistle confidence map: how likely each point is part of a whistle (every 2 ms, rows 125 Hz apart)")
    ax2 = fig.add_subplot(gs[1, :]) # middle: CREPE
    heat(ax2, o.crepe, "CREPE scores: how likely each frequency is the main pitch (every 2 ms, 360 pitch bins)")
    ax2.set_xlabel(f"Time (s) from {t0:.2f} s into T08_1.WAV")
    cb = fig.colorbar(im, ax=[ax1, ax2], fraction=0.015, pad=0.01)
    cb.set_label("Score (white = 0, dark blue = 1)")
    cb.outline.set_visible(False)
    ax1.plot([], [], color=BAND_COL, lw=1.0, ls=(0, (2, 2)), label="Analysts' traces") # legend entries only
    ax1.plot([], [], ".", color=SAM_COL, ms=6, label="SAM-Whistle's detected lines")
    ax1.legend(loc="upper right", frameon=False, fontsize=9, ncol=2, bbox_to_anchor=(1, 1.22))

    # Bottom: at each chosen moment, each tool's score at every frequency (one slice of the heat maps above)
    for col, (m, title) in enumerate(((m1, "Moment 1: SAM-Whistle gap, map still sees the whistle"),
                                      (m2, "Moment 2: SAM-Whistle gap, map blank"))):
        sub = gs[2, col].subgridspec(1, 2, wspace=0.28) # map on the left, CREPE on the right
        lo, hi = ref_c.lo[m], ref_c.hi[m] # the analysts' line at this moment (Hz)
        for k, (grid, idx, name) in enumerate(((o.conf, m, "Map"), (o.crepe, j_of[m], "CREPE"))):
            ax = fig.add_subplot(sub[0, k])
            sel = (grid.f >= 4000) & (grid.f <= 26000)
            ax.axvspan((lo - 150) / 1000, (hi + 150) / 1000, color=WINDOW_COL, lw=0,
                       label="Analysts' whistle +-150 Hz") # where the whistle score is read
            ax.plot(grid.f[sel] / 1000, grid.values[idx, sel], color=SCORE_COL, lw=1.6,
                    label="Score at each frequency") # the tool's score across frequency at this moment
            ax.set_ylim(0, 1.05)
            ax.set_xlim(4, 26)
            ax.set_xlabel("Frequency (kHz)")
            if k == 0:
                ax.set_ylabel("Score")
                ax.text(0, 1.22, title, transform=ax.transAxes, color=INK, fontsize=10)
            ax.set_title(name, loc="left", color=INK2, fontsize=9)
            ax.set_facecolor(SURFACE)
    ax.legend(loc="upper left", frameon=False, fontsize=8) # one legend for the bottom panels, in the last panel's empty corner
    fig.text(0.125, 0.015, "Vertical lines 1 and 2: the moments shown in the bottom panels, each a single 2 ms slice "
             f"of the heat maps. Selection {int(args.stem[-3:])}.", color=INK2, fontsize=9)
    GAP_EVIDENCE.mkdir(parents=True, exist_ok=True)
    out = GAP_EVIDENCE / f"g2_example_{args.stem.replace('T08_1_', '').replace('_', '')}.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main()