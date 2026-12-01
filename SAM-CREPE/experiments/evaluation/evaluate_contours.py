"""Score sets of SAM-Whistle-format contours against the analysts, so every method is measured the same way.

Each set is a folder of <stem>.bin files in sam_input.wav time (frames labelled by their start), e.g. the
relaxed graph search runs in SAM-CREPE/experiments/5-relaxed-graph-search/results/baselines/sars/minlen<M>_maxgap<G>/ (check_graph_search.py).
Contours and analysts are both put on T08_1.WAV's clock (sample.json offsets), then each whistle is
measured against each analyst with make_comparison.measure(), the step 4 measures:
    pieces, coverage, point coverage, missed start / end, frequency deviation, gaps, other detections
plus the costs relaxing the graph search can create, which measure() doesn't count:
    overrun_ms        how far the contours on the whistle run before its start and after its end
    off_frac          share of those contours' points inside the whistle's span that are > 350 Hz off it
                      (a contour that wanders onto another sound)
    window_contours   all contours in the 3 s window, on the whistle or not

Writes <out>: one row per set, selection and analyst; and prints, per set, the medians and a paired
comparison with the reference set (default: the published settings).

Run with the project environment, from the repo root:
    SAM-CREPE\\.venv\\Scripts\\python SAM-CREPE\\experiments\\evaluation\\evaluate_contours.py                       all folders in SAM-CREPE/experiments/5-relaxed-graph-search/results/baselines/sars
    SAM-CREPE\\.venv\\Scripts\\python SAM-CREPE\\experiments\\evaluation\\evaluate_contours.py --sets minlen100_maxgap150 --reference minlen150_maxgap50
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
from common.paths import BASELINES_SARS, TEST_INPUTS_SARS  # noqa: E402
from common.silbido_io import read_silbido  # noqa: E402
from common.analyst_reference import load_analysts  # noqa: E402
from evaluation.make_comparison import TOL_HZ, measure, point_coverage  # noqa: E402

NO_CREPE = np.zeros((0, 3))     # measure() also scores CREPE; we pass none and drop those columns
SAME_COVERAGE = 0.02            # paired comparison: coverage changes smaller than this count as "same"


def load_set(folder, stem):
    """Contours in folder/<stem>.bin, on T08_1's clock (frame centres)."""
    # every set is in sam_input.wav time, like sam_detections.bin, so it uses that file's offset
    # (window start in T08_1 plus half a frame: SAM-Whistle labels frames by their start)
    off = json.loads((TEST_INPUTS_SARS / stem / "sample.json").read_text())["to_T08_1_s"]["sam_detections.bin"]
    return [np.column_stack([w[:, 0] + off, w[:, 1]]) for w in read_silbido(folder / f"{stem}.bin")]


def costs(ref, contours):
    """overrun_ms and off_frac for the contours measure() counts as on the whistle (inside the analyst's
    span, at least half their points within TOL_HZ of the trace)."""
    t0, t1 = ref[0, 0], ref[-1, 0] # the analyst's start and end
    f_ref = lambda t: np.interp(t, ref[:, 0], ref[:, 1]) # the analyst's frequency at any time in the span
    before = after = 0.0 # the furthest any contour on the whistle reaches before t0 / after t1, s
    off, n = 0, 0 # points of those contours inside the span: how many are off the trace, out of how many
    for w in contours:
        inside = (w[:, 0] >= t0) & (w[:, 0] <= t1)
        if not inside.any():
            continue # entirely outside the analyst's span
        p = w[inside]
        on = np.abs(p[:, 1] - f_ref(p[:, 0])) <= TOL_HZ # each point within 350 Hz of the trace?
        if on.mean() < 0.5:
            continue # mostly off the trace: another sound, not a contour on this whistle
        before = max(before, t0 - w[0, 0]) # negative (no overrun) if it starts after t0; max() keeps the largest
        after = max(after, w[-1, 0] - t1)
        off += int((~on).sum())
        n += len(on)
    # overrun in ms (start and end together); off_frac is nan if no contour was on the whistle
    return dict(overrun_ms=round(1000 * (before + after)), off_frac=round(off / n, 3) if n else np.nan)


def score_set(folder, stems):
    """One row per selection and analyst."""
    rows = []
    for stem in stems:
        meta = json.loads((TEST_INPUTS_SARS / stem / "sample.json").read_text()) # for the category
        contours = load_set(folder, stem)
        analysts = load_analysts(stem) # {analyst: (t, f)} on T08_1's clock
        for who, (t, f) in analysts.items(): # each analyst's trace is scored as the reference in turn
            ref = np.column_stack([t, f])
            # make_comparison's measures (the same scorer as experiment 2), without its CREPE columns
            m = {k: v for k, v in measure(ref, contours, NO_CREPE).items() if not k.startswith("crepe")}
            m.update(costs(ref, contours)) # plus overrun_ms and off_frac
            # the other analyst's trace, if there is one: how well a second person covers this one (the ceiling)
            others = [np.column_stack(v) for k, v in analysts.items() if k != who]
            rows.append(dict(set=folder.name, stem=stem, category=meta["categories"][0], analyst=who,
                             window_contours=len(contours), **m,
                             other_analyst_point_coverage=round(point_coverage(ref, others[0]), 2) if others else ""))
    return rows


def per_selection(rows, key):
    """Mean of `key` over the analysts of each selection: one value per whistle for paired comparisons."""
    out = {} # selection: [value per analyst]
    for r in rows:
        if r[key] != "" and not (isinstance(r[key], float) and np.isnan(r[key])): # skip missing values
            out.setdefault(r["stem"], []).append(float(r[key]))
    return {s: float(np.mean(v)) for s, v in out.items()}


def summary(rows, ref_rows):
    """Medians for one set, and how each whistle changed relative to the reference set."""
    def med(key):
        v = list(per_selection(rows, key).values())
        return float(np.median(v)) if v else np.nan
    pieces = per_selection(rows, "sam_pieces")
    # the summary row: medians over whistles, except the share in one piece and the means of the counts
    s = dict(set=rows[0]["set"],
             point_coverage=med("sam_point_coverage"), one_piece=np.mean([p <= 1.0 for p in pieces.values()]),
             mean_pieces=float(np.mean(list(pieces.values()))),
             missed_start_ms=med("sam_missed_start_ms"), missed_end_ms=med("sam_missed_end_ms"),
             overrun_ms=med("overrun_ms"), off_frac=med("off_frac"), dev_hz=med("sam_dev_hz"),
             other_in_span=float(np.mean(list(per_selection(rows, "sam_other_detections").values()))),
             window_contours=float(np.mean(list(per_selection(rows, "window_contours").values()))))
    # paired comparison with the reference set, whistle by whistle (only whistles scored in both)
    a, b = per_selection(rows, "sam_point_coverage"), per_selection(ref_rows, "sam_point_coverage")
    d = np.array([a[k] - b[k] for k in a if k in b]) # coverage change per whistle
    # better / same / worse by more than SAME_COVERAGE; Wilcoxon signed-rank p (nan when nothing changed,
    # as the test is undefined if every difference is 0, e.g. the reference compared with itself)
    s.update(cov_better=int((d > SAME_COVERAGE).sum()), cov_same=int((np.abs(d) <= SAME_COVERAGE).sum()),
             cov_worse=int((d < -SAME_COVERAGE).sum()),
             cov_p=float(wilcoxon(d).pvalue) if np.any(d != 0) else np.nan)
    pa, pb = pieces, per_selection(ref_rows, "sam_pieces")
    dp = np.array([pa[k] - pb[k] for k in pa if k in pb]) # change in pieces per whistle (fewer is better)
    s.update(pieces_fewer=int((dp < 0).sum()), pieces_same=int((dp == 0).sum()), pieces_more=int((dp > 0).sum()))
    oa, ob = per_selection(rows, "overrun_ms"), per_selection(ref_rows, "overrun_ms")
    do = np.array([oa[k] - ob[k] for k in oa if k in ob])
    s.update(overrun_up_20ms=int((do > 20).sum())) # whistles that run over by 20 ms more than in the reference
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(BASELINES_SARS), help="folder holding the sets")
    ap.add_argument("--sets", nargs="*", help="set folders to score (default: all in --root)")
    ap.add_argument("--reference", default="minlen150_maxgap50", help="set the others are compared with")
    ap.add_argument("--out", default="evaluation.csv", help="per-whistle table, written in --root")
    args = ap.parse_args()

    root = Path(args.root)
    names = args.sets or sorted(p.name for p in root.iterdir() if p.is_dir()) # every subfolder is one set
    if args.reference not in names:
        names.append(args.reference) # the reference is always scored, so the others can be compared with it
    stems = sorted(p.name for p in TEST_INPUTS_SARS.glob("T08_1_sel_*")) # the 33 development selections
    rows = {n: score_set(root / n, stems) for n in names} # set name: its rows

    with open(root / args.out, "w", newline="") as f:
        all_rows = [r for n in names for r in rows[n]]
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)

    # human agreement: how much of one analyst's trace the other analyst covers (the same in every set)
    ceiling = per_selection(rows[args.reference], "other_analyst_point_coverage")
    print(f"{len(stems)} whistles; medians over whistles (each the mean of its analysts). "
          f"Ceiling (other analyst's point coverage): median {np.median(list(ceiling.values())):.2f}\n")
    # the printed table: (summary key, number format); the header shows each key cut to 6 characters
    cols = [("set", "{:20s}"), ("point_coverage", "{:6.2f}"), ("one_piece", "{:6.0%}"), ("mean_pieces", "{:6.2f}"),
            ("missed_start_ms", "{:6.0f}"), ("missed_end_ms", "{:6.0f}"), ("overrun_ms", "{:6.0f}"),
            ("off_frac", "{:6.3f}"), ("dev_hz", "{:6.0f}"), ("other_in_span", "{:6.2f}"), ("window_contours", "{:6.1f}")]
    print(" ".join(f"{h[:6]:>6s}" if h != "set" else f"{h:20s}" for h, _ in cols)
          + "   coverage vs ref: better/same/worse (p)   pieces fewer/same/more   overrun +20ms")
    for n in names:
        s = summary(rows[n], rows[args.reference])
        print(" ".join(fmt.format(s[k]) for k, fmt in cols)
              + f"   {s['cov_better']:2d}/{s['cov_same']:2d}/{s['cov_worse']:2d} (p {s['cov_p']:.3f})"
              + f"          {s['pieces_fewer']:2d}/{s['pieces_same']:2d}/{s['pieces_more']:2d}"
              + f"            {s['overrun_up_20ms']:2d}")
    print(f"\nwritten: {root / args.out}")


if __name__ == "__main__":
    main()
