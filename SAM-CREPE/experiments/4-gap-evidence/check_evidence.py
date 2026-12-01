"""Experiment 4: in the moments where SAM-Whistle loses a whistle the analysts traced, do SAM-Whistle's confidence
map and CREPE still show the whistle? See README.md in this folder.

The two tools score on different scales (the map asks "is this part of a whistle?", CREPE asks "is this the main
pitch?"). Their raw scores are therefore never compared with each other. Each tool is only compared with its own
scores for other frequencies at the same moment, and with its own usual cut-off.

The work is done in three parts:
    1  frame groups - label every moment (frame) of the whistle: found by SAM-Whistle (A), a short hole (b), a gap (B),
       a gap below 5 kHz (C), or just past the whistle's start or end (D)
    2  scores - each tool's score for the whistle in every frame, and how it ranks against the same frame's other frequencies
    3  summary - one table row per tool and group, plus the check of whether CREPE covers the gaps the map misses

The model outputs are read by common/model_outputs.py (no analyst data) and the analysts' traces by
common/analyst_reference.py.

Run from the repository root:
    SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/4-gap-evidence/check_evidence.py  # selection 26 only, prints the table
    SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/4-gap-evidence/check_evidence.py --all  # all 33; also writes results/g2_evidence_check.csv
"""
import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])) # lets Python find experiments/common/
from common.paths import GAP_EVIDENCE, TEST_INPUTS_SARS  # noqa: E402
from common.model_outputs import load_model_outputs  # noqa: E402
from common.analyst_reference import load_analysts, reference_on  # noqa: E402

# --- Part 1: which group each frame belongs to, and where to read its whistle score ---
ON_TOL_HZ = 150      # whistle window (150 Hz) - the whistle score is read within 150 Hz of the analysts' line; the same for both tools
MATCH_TOL_HZ = 350   # match tolerance (350 Hz) - a SAM-Whistle point this close to the analysts' line counts as finding the whistle (SAM-Whistle's own tolerance)
MIN_GAP_S = 0.010    # shortest gap (10 ms) - shorter stretches where SAM-Whistle misses the whistle are small holes, not gaps SAM-CREPE must fill
CROP_LO_HZ = 5000    # SAM-Whistle's lowest frequency (5 kHz) - it only sees 5 to 50 kHz
D_SPAN_S = 0.030     # group D length (30 ms) - frames up to 30 ms past the analysts' start or end (SAM-CREPE's extension stops after 20 ms without evidence)
D_FIT_S = 0.020      # group D direction (20 ms) - the whistle's direction at each end is estimated from its last 20 ms
D_TOL_HZ = 500       # group D window (500 Hz) - wider than the whistle window because the frequency past the end is only an estimate
AMBIGUOUS_HZ = 500   # analysts disagree (500 Hz) - where two analysts' lines are further apart than this they may have traced different sounds; the frame is marked uncertain
BENDY_HZ = 150       # bendy whistle (150 Hz) - where joining an analyst's points with straight lines is off by more than this, the frame is marked uncertain

@dataclass
class FrameGroups:
    """For every frame of one tool: its group, and the frequency window its whistle score is read in."""
    group: np.ndarray       # "A" found by SAM-Whistle, "b" short hole, "B" gap, "C" gap below 5 kHz, "D" past an end, "" not used
    win_lo: np.ndarray      # bottom of the window the whistle score is read in (Hz)
    win_hi: np.ndarray      # top of that window (Hz)
    past_end_s: np.ndarray  # group D only: how far past the analysts' start or end the frame is (s)
    ambiguous: np.ndarray   # True where the analysts' lines are more than 500 Hz apart (uncertain)
    bendy: np.ndarray       # True where the straight-line reading of the analysts' line is off by more than 150 Hz (uncertain)

def run_lengths(mask):
    """For each True value, the length of the unbroken run of Trues it belongs to (0 where False).

        mask   [T, T, F, T, F, F, T, T, T]
        result [2, 2, 0, 1, 0, 0, 3, 3, 3]

    Used to tell a 2 ms hole in a SAM-Whistle detection from a 100 ms gap.
    """
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]]))) # where each run starts and stops
    out = np.zeros(len(mask), int)
    for start, end in zip(edges[::2], edges[1::2]): # each run, as a start and an end
        out[start:end] = end - start # every frame in the run gets the run's length
    return out

def covered_by_sam(t_frames, ref, sam, hop_s):
    """For each frame: did SAM-Whistle find this whistle here?

    True where a SAM-Whistle point is within half a frame in time and within 350 Hz (MATCH_TOL_HZ, SAM-Whistle's
    own tolerance) of the analysts' line. The frequency test matters: a SAM-Whistle line on another whistle or a
    harmonic at the same moment does not count. SAM-Whistle's points are used exactly as written.
    """
    if not sam:
        return np.zeros(len(t_frames), bool) # no SAM-Whistle detections: nothing found
    ts = np.concatenate([t for t, _ in sam]) # the times of all SAM-Whistle points
    fs = np.concatenate([f for _, f in sam]) # ... and their frequencies
    near_t = np.abs(t_frames[:, None] - ts[None, :]) <= hop_s / 2 + 1e-6 # which points fall in each frame (within half a frame)
    in_band = (fs[None, :] >= ref.lo[:, None] - MATCH_TOL_HZ) & (fs[None, :] <= ref.hi[:, None] + MATCH_TOL_HZ) # which are within 350 Hz of the analysts
    return np.any(near_t & in_band, axis=1) # found if any point passes both tests (frames the analysts did not trace never pass)

def extrapolate_ends(t_frames, ref):
    """Group D: where the whistle would be just past the analysts' start and end, if it carried on.

    At each end, a straight line is fitted through the last 20 ms (D_FIT_S) of the analysts' line and extended up
    to 30 ms (D_SPAN_S) beyond it (backwards in time at the start). That is where SAM-CREPE's extension would look
    next. The analysts say there is no whistle there, which makes any high score a false signal. Kept short (30 ms):
    straight lines extended 100 ms reached 27 to 31 kHz from whistles ending at 11 to 17 kHz.

    Uses only the analysts' traces. Returns the expected frequency (Hz) and how far past the end each frame is (s);
    both are NaN outside group D.
    """
    traced = ref.n > 0 # frames the analysts traced
    mid = (ref.lo + ref.hi) / 2 # the middle of the analysts' line at each frame
    expect = np.full(len(t_frames), np.nan)
    past = np.full(len(t_frames), np.nan)
    for edge, sign in ((t_frames[traced][0], -1), (t_frames[traced][-1], +1)): # the start (looking back in time) and the end (looking forward)
        fit = traced & (np.abs(t_frames - edge) <= D_FIT_S) # the last 20 ms of the line at this end
        if fit.sum() < 2:
            continue # too few points to fit a line
        slope, at_edge = np.polyfit(t_frames[fit] - edge, mid[fit], 1) # straight line through them: how fast the frequency changes, and its value at the end
        beyond = sign * (t_frames - edge) # how far each frame is past this end (s)
        zone = (beyond > 0) & (beyond <= D_SPAN_S) & ~traced # frames up to 30 ms past the end, not traced
        expect[zone] = at_edge + slope * (t_frames[zone] - edge) # the line, extended into those frames
        past[zone] = beyond[zone]
    return expect, past

def frame_groups(grid, ref, sam):
    """Label every frame of one tool with its group, and give the window its whistle score is read in.

        A  the analysts traced the whistle here, and SAM-Whistle found it
        b  traced, not found, but for less than 10 ms (MIN_GAP_S): a small hole, not a gap
        B  traced, not found for 10 ms or more, at 5 kHz or above: the gaps SAM-CREPE must fill
        C  the same, but below 5 kHz, where SAM-Whistle cannot see
        D  up to 30 ms past the analysts' start or end (see extrapolate_ends)

    Called once for each tool (grid = the map or CREPE), with the analysts' line read at that tool's frame times.
    The groups always come from SAM-Whistle's detections, because the gaps SAM-CREPE fills are SAM-Whistle's;
    experiment 4 then asks whether each tool still shows the whistle inside them.
    The window is the analysts' line +-150 Hz (groups A, b, B and C) or the estimated frequency +-500 Hz (group D).
    No model scores are read here.
    """
    hop_s = float(np.median(np.diff(grid.t))) # time between frames (2 ms)
    traced = ref.n > 0 # frames the analysts traced
    mid = (ref.lo + ref.hi) / 2 # the middle of the analysts' line
    covered = covered_by_sam(grid.t, ref, sam, hop_s) # frames where SAM-Whistle found the whistle
    uncovered = traced & ~covered # traced but not found
    short = uncovered & (run_lengths(uncovered) * hop_s < MIN_GAP_S - 1e-9) # not found for less than 10 ms: a small hole
    expect, past = extrapolate_ends(grid.t, ref) # group D frames and their expected frequency

    group = np.full(len(grid.t), "", dtype="<U1")
    group[traced & covered] = "A"
    group[uncovered & ~short & (mid >= CROP_LO_HZ)] = "B"
    group[uncovered & ~short & (mid < CROP_LO_HZ)] = "C"
    group[short] = "b"
    group[~np.isnan(expect)] = "D"
    win_lo = np.where(traced, ref.lo - ON_TOL_HZ, expect - D_TOL_HZ) # bottom of each frame's window
    win_hi = np.where(traced, ref.hi + ON_TOL_HZ, expect + D_TOL_HZ) # top of each frame's window
    return FrameGroups(group, win_lo, win_hi, past,
                       ambiguous=(ref.hi - ref.lo) > AMBIGUOUS_HZ, bendy=ref.interp_err > BENDY_HZ)


# --- Part 2: read each tool's scores in the windows from part 1 ---
GUARD_HZ = 500                  # buffer (500 Hz) - background frequencies start 500 Hz outside the whistle window and its harmonics
NEAR_HZ = 3000                  # nearby background (3 kHz) - frequencies within 3 kHz of the whistle, where SAM-CREPE's search could be misled
HARMONIC_RATIOS = (0.5, 2, 3)   # harmonics - half, twice and three times the whistle's frequency are not counted as background
BG_RANGE_HZ = (5000, 40000)     # background range (5 to 40 kHz) - frequencies both tools cover, giving both the same background
TOP_OFF_HZ = MATCH_TOL_HZ - ON_TOL_HZ   # top choice elsewhere (200 Hz past the window edge) - the tool's highest-scoring frequency is more than 350 Hz from the analysts' line

@dataclass
class FrameScores:
    """One tool's scores in the part 1 windows, for every frame. NaN where the frame is not used."""
    on: np.ndarray          # whistle score - the tool's highest score inside the whistle window
    rank_near: np.ndarray   # share of the nearby background (within 3 kHz) scoring below the whistle (ties count half)
    rank_all: np.ndarray    # the same against all background from 5 to 40 kHz
    top_off: np.ndarray     # True where the tool's top choice (its highest-scoring frequency) is more than 350 Hz from the analysts' line

def bin_edges(f):
    """The bottom and top frequency of each of a tool's frequency bins (halfway to the neighbouring bins).

    Works for the map's evenly spaced rows (125 Hz apart) and CREPE's unevenly spaced pitch bins alike. This makes
    "a bin touches the window" mean the same for both tools.
    """
    mid = (f[1:] + f[:-1]) / 2 # halfway between neighbouring bins
    return np.concatenate([[2 * f[0] - mid[0]], mid]), np.concatenate([mid, [2 * f[-1] - mid[-1]]])

def rank_in(x, background):
    """Share of the `background` scores below x (ties count half).

    Averaged over frames this is the AUC: the chance that the whistle scores higher than a background frequency
    of the same frame. 0.5 means no better than chance, 1 means the whistle always stands out.
    """
    if len(background) == 0:
        return np.nan # no background to compare with
    return (np.sum(background < x) + 0.5 * np.sum(background == x)) / len(background)

def frame_scores(grid, groups):
    """For every labelled frame of one tool: its whistle score, and how it ranks against the same frame's background.

    This is the first place model scores are read, and each tool is only compared with itself.

    whistle score  the highest score among the tool's bins that touch the window (a window falling between two
                   CREPE bins still gets the nearest one: neither tool is marked down for its bin spacing)
    background     bins outside the window and outside half, twice and three times its frequencies, each with a
                   500 Hz buffer; "near" means within 3 kHz of the window, "all" means anywhere from 5 to 40 kHz.
                   Only the selection's own whistle was traced. Another dolphin's whistle at the same moment
                   therefore counts as background, which can only lower a tool's ranks, never raise them.
    """
    lo_e, hi_e = bin_edges(grid.f) # the frequency range of each bin
    in_range = (grid.f >= BG_RANGE_HZ[0]) & (grid.f <= BG_RANGE_HZ[1]) # bins from 5 to 40 kHz
    n = len(grid.t)
    on, rank_near, rank_all = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    top_off = np.zeros(n, bool)
    for i in np.flatnonzero(groups.group != ""): # every frame that is in a group
        a, b = groups.win_lo[i], groups.win_hi[i] # its window (Hz)
        s = grid.values[i] # the tool's scores for every frequency at this moment
        inside = (hi_e >= a) & (lo_e <= b) # bins touching the window
        if not inside.any(): # for example the map, for a window below 5 kHz
            continue
        on[i] = s[inside].max() # the whistle score
        excluded = np.zeros(len(s), bool)
        for r in (1,) + HARMONIC_RATIOS: # the window itself and its harmonics, each with a 500 Hz buffer
            excluded |= (hi_e >= r * a - GUARD_HZ) & (lo_e <= r * b + GUARD_HZ)
        usable = in_range & ~excluded # the background: 5 to 40 kHz, minus the whistle and its harmonics
        near = usable & (hi_e >= a - NEAR_HZ) & (lo_e <= b + NEAR_HZ) # the nearby background: within 3 kHz
        rank_near[i] = rank_in(on[i], s[near]) # share of nearby background below the whistle
        rank_all[i] = rank_in(on[i], s[usable]) # share of all background below the whistle
        top = grid.f[np.argmax(s)] # the tool's top choice: its highest-scoring frequency
        top_off[i] = not (a - TOP_OFF_HZ <= top <= b + TOP_OFF_HZ) # more than 350 Hz from the analysts' line?
    return FrameScores(on, rank_near, rank_all, top_off)


# --- Part 3: summary per tool and group, and the run ---
GROUPS = ("A", "b", "B", "C", "D")
NATIVE_THR = {"conf": 0.5, "crepe": 0.1}   # each tool's usual cut-off - SAM-Whistle's graph search keeps map scores of 0.5 or more; the team keeps CREPE points above 0.1
D_FALSE_ALARM = 0.10   # second cut-off (10%) - set for each tool to let 10% of group D frames through, giving both tools the same false-signal rate

def summarise(source, parts):
    """One table row per group (and subset) for one tool, pooling all selections in `parts` [(FrameGroups, FrameScores), ...].

    The map is nearly all-or-nothing (99% of background below 0.14, the whistle near 1.0), which makes a background
    percentile useless as its cut-off. Instead each tool is shown at two cut-offs of its own:
        native   its usual one (NATIVE_THR)
        d10      the one that lets 10% of group D frames through: the same false-signal rate for both tools, which
                 makes their detection rates in groups A and B comparable. It is set from the analysts' labels of
                 these frames: use it for design decisions, not as a tuned value (the analysts' traces must not
                 tune the method).

    Columns: frames; auc_near and auc_all (does the whistle outscore the same frame's background? 0.5 = chance);
    above_native and above_d10 (share of frames whose whistle score passes that cut-off); median_on (the median
    whistle score). For group D every high value is bad: the tool scores where the analysts say there is no whistle.
    """
    def cat(get):
        return np.concatenate([get(g, s) for g, s in parts]) # join one value across all selections
    group, past = cat(lambda g, s: g.group), cat(lambda g, s: g.past_end_s)
    unsure = cat(lambda g, s: g.ambiguous | g.bendy) # frames marked uncertain
    on, r_near, r_all, top_off = (cat(lambda g, s, k=k: getattr(s, k)) for k in ("on", "rank_near", "rank_all", "top_off"))
    d_on = on[(group == "D") & ~np.isnan(on)] # whistle scores in group D
    thr_native = NATIVE_THR[source] # the tool's usual cut-off
    thr_d10 = float(np.quantile(d_on, 1 - D_FALSE_ALARM)) if len(d_on) else np.nan # the cut-off passed by 10% of group D

    rows = []
    for grp in GROUPS:
        base = (group == grp) & ~np.isnan(on) # this group's frames with a score
        subsets = [("all", base), ("clean", base & ~unsure)] # all frames, and only the certain ones
        if grp == "D":
            subsets += [(f"{lo}-{hi} ms past", base & (past > lo / 1000) & (past <= hi / 1000 + 1e-9))
                        for lo, hi in ((0, 10), (10, 20), (20, 30))] # group D split by distance past the end
        else:
            subsets.append(("top bin elsewhere", base & top_off)) # frames where the tool's top choice is elsewhere
        for label, m in subsets:
            k = int(m.sum()) # number of frames
            rows.append(dict(source=source, group=grp, subset=label, frames=k,
                             auc_near=round(float(np.nanmean(r_near[m])), 3) if k else np.nan,
                             auc_all=round(float(np.nanmean(r_all[m])), 3) if k else np.nan,
                             thr_native=thr_native,
                             above_native=round(float(np.mean(on[m] >= thr_native)), 3) if k else np.nan,
                             thr_d10=round(thr_d10, 3),
                             above_d10=round(float(np.mean(on[m] > thr_d10)), 3) if k else np.nan,
                             median_on=round(float(np.median(on[m])), 3) if k else np.nan))
    return rows

def gap_cover(pairs):
    """In SAM-Whistle's gaps (group B), where the map is below its own cut-off, how often does CREPE pass its own?

    Each map frame is paired with the CREPE frame 1 ms later (the same audio, see common/model_outputs.py). Only
    cut-offs are compared between the tools, never raw scores.
    pairs: [(map grid, map FrameGroups, map FrameScores, CREPE grid, CREPE FrameScores), ...]
    """
    map_low, crepe_on = [], []
    for conf, groups, conf_s, crepe, crepe_s in pairs: # one selection at a time
        j = np.clip(np.searchsorted(crepe.t, conf.t), 0, len(crepe.t) - 1) # the CREPE frame matching each map frame
        b = groups.group == "B" # gap frames
        map_low.append(conf_s.on[b] < NATIVE_THR["conf"]) # where the map is below 0.5
        crepe_on.append(crepe_s.on[j][b]) # CREPE's whistle score there
    map_low, crepe_on = np.concatenate(map_low), np.concatenate(crepe_on)
    return int(map_low.size), int(map_low.sum()), float(np.mean(crepe_on[map_low] >= NATIVE_THR["crepe"])) # gap frames, map below 0.5, share CREPE passes 0.1

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stems", nargs="*", default=["T08_1_sel_026"], help="selections (default: sel 26, the pilot)")
    ap.add_argument("--all", action="store_true", help="all selections in SAM-CREPE/experiments/data/model_outputs/test_inputs/sars; writes the CSV")
    args = ap.parse_args()
    stems = sorted(p.name for p in TEST_INPUTS_SARS.glob("T08_1_sel_*")) if args.all else args.stems # which selections to run

    parts = {"conf": [], "crepe": []}
    pairs = []
    for stem in stems: # one selection at a time
        outputs = load_model_outputs(stem) # the map, CREPE's scores and SAM-Whistle's detections
        analysts = load_analysts(stem) # the analysts' traces
        for grid in (outputs.conf, outputs.crepe): # each tool on its own frame times
            groups = frame_groups(grid, reference_on(grid.t, analysts), outputs.sam) # part 1
            parts[grid.name].append((groups, frame_scores(grid, groups))) # part 2
        (conf_g, conf_s), (_, crepe_s) = parts["conf"][-1], parts["crepe"][-1]
        pairs.append((outputs.conf, conf_g, conf_s, outputs.crepe, crepe_s)) # kept for the gap check

    rows = [row for source, p in parts.items() for row in summarise(source, p)] # part 3
    print(f"experiment 4 on {len(stems)} selection(s). Each source ranked against its own background. "
          f"For group D, high = false alarms.\n")
    print(f"{'source':6s} {'grp':3s} {'subset':18s} {'frames':>6s} {'auc_near':>8s} {'auc_all':>7s} "
          f"{'native':>6s} {'above':>6s} {'d10':>6s} {'above':>6s} {'median_on':>9s}")
    for r in rows:
        print(f"{r['source']:6s} {r['group']:3s} {r['subset']:18s} {r['frames']:6d} {r['auc_near']:8.3f} "
              f"{r['auc_all']:7.3f} {r['thr_native']:6.3f} {r['above_native']:6.3f} {r['thr_d10']:6.3f} "
              f"{r['above_d10']:6.3f} {r['median_on']:9.3f}")
    n_b, n_low, crepe_share = gap_cover(pairs) # does CREPE cover what the map misses?
    print(f"\nGaps (B, map grid): {n_b} frames; map below {NATIVE_THR['conf']} in {n_low} "
          f"({n_low / max(n_b, 1):.0%}); of those, CREPE >= {NATIVE_THR['crepe']} in {crepe_share:.0%}.")
    if args.all: # all 33 selections: save the table
        GAP_EVIDENCE.mkdir(parents=True, exist_ok=True)
        out = GAP_EVIDENCE / "g2_evidence_check.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwritten: {out}")

if __name__ == "__main__":
    main()