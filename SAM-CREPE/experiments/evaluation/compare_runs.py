"""Per-selection table of one measure for every run, from the file evaluate_contours.py writes.

evaluate_contours.py prints only the medians over all selections. This shows each selection on its own row, one
column per run, so you can see where a run gained or lost against the reference run (by default R0, published
SAM-Whistle). Each value is the mean over that selection's analysts (as evaluate_contours.py averages them).

Next to each value:  "+" better than the reference by more than the margin, "-" worse, nothing if about the same.
Better means higher for coverage, lower for pieces, missed start or end, overrun, off fraction, frequency
deviation, other detections and contours per window.

Reads only the evaluation file; writes per_selection_<measure>.csv next to it.

Run with SAM-CREPE's (or the project's) environment, from the repo root, for example:
    SAM-CREPE\\.venv\\Scripts\\python SAM-CREPE\\experiments\\evaluation\\compare_runs.py --csv SAM-CREPE\\outputs\\evaluation.csv
    SAM-CREPE\\.venv\\Scripts\\python SAM-CREPE\\experiments\\evaluation\\compare_runs.py --csv SAM-CREPE\\outputs\\evaluation.csv --measure sam_pieces
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

# measure: (higher is better, margin that counts as a real change, number format)
MEASURES = {
    "sam_point_coverage": (True, 0.02, "{:.2f}"),
    "sam_pieces": (False, 0.0, "{:.1f}"),
    "sam_missed_start_ms": (False, 5.0, "{:.0f}"),
    "sam_missed_end_ms": (False, 5.0, "{:.0f}"),
    "overrun_ms": (False, 5.0, "{:.0f}"),
    "off_frac": (False, 0.02, "{:.2f}"),
    "sam_dev_hz": (False, 20.0, "{:.0f}"),
    "sam_other_detections": (False, 0.0, "{:.1f}"),
    "window_contours": (False, 0.0, "{:.0f}"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", required=True, help="the file evaluate_contours.py wrote")
    ap.add_argument("--measure", default="sam_point_coverage", choices=list(MEASURES), help="which measure to show")
    ap.add_argument("--reference", default="R0", help="run every other run is compared with (default R0, published SAM-Whistle)")
    ap.add_argument("--runs", nargs="*", help="runs to show, in this order (default: all, in file order)")
    args = ap.parse_args()

    path = Path(args.csv)
    rows = list(csv.DictReader(open(path, newline=""))) # one row per run ("set"), selection ("stem") and analyst
    higher_better, margin, fmt = MEASURES[args.measure]
    # the runs in the order they first appear in the file (dict.fromkeys keeps order and drops repeats)
    runs = args.runs or list(dict.fromkeys(r["set"] for r in rows))
    if args.reference not in runs: # nothing to compare against
        raise SystemExit(f"reference {args.reference!r} is not in {path} (runs: {', '.join(runs)})")

    values = defaultdict(lambda: defaultdict(list)) # selection: run: [value per analyst]
    category = {} # selection: its CREPE failure category (the first one, if it has two)
    for r in rows:
        # skip empty values: measures that could not be computed for that analyst's whistle in that run
        if r["set"] in runs and r[args.measure] not in ("", "nan"):
            values[r["stem"]][r["set"]].append(float(r[args.measure]))
            category[r["stem"]] = r["category"]
    stems = sorted(values)

    def mark(v, ref):
        """'+' if v is better than the reference value by more than the margin, '-' if worse, ' ' otherwise."""
        if np.isnan(v) or np.isnan(ref) or abs(v - ref) <= margin:
            return " "
        return "+" if (v > ref) == higher_better else "-"

    table, counts = [], {run: [0, 0, 0] for run in runs}  # better, same, worse
    width = max(len(run) for run in runs) + 2 # column width: the longest run name plus room for the mark
    # the table: one row per selection, one column per run
    print(f"{args.measure}, mean over each selection's analysts; +/- = better/worse than {args.reference} "
          f"(by more than {margin}); {'higher' if higher_better else 'lower'} is better\n")
    print(f"{'selection':10s} {'category':28s} " + " ".join(f"{run:>{width}s}" for run in runs))
    for stem in stems:
        # this selection's value in each run: the mean over its analysts (nan if no analyst had a value)
        mean = {run: float(np.mean(values[stem][run])) if values[stem][run] else np.nan for run in runs}
        ref = mean[args.reference]
        cells = []
        for run in runs:
            m = mark(mean[run], ref) if run != args.reference else " " # the reference is never marked
            if run != args.reference and not np.isnan(mean[run]):
                counts[run][{"+": 0, " ": 1, "-": 2}[m]] += 1 # tally better / same / worse
            cells.append(("-" if np.isnan(mean[run]) else fmt.format(mean[run])) + m) # "-" = no value
        print(f"{stem.split('_sel_')[-1]:10s} {category[stem][:28]:28s} " + " ".join(f"{c:>{width}s}" for c in cells))
        table.append(dict(selection=stem, category=category[stem], **{run: mean[run] for run in runs}))

    # summary rows over all selections (nan-aware, so selections with no value are left out)
    med = {run: np.nanmedian([t[run] for t in table]) for run in runs}
    avg = {run: np.nanmean([t[run] for t in table]) for run in runs}
    print(f"\n{'median':39s} " + " ".join(f"{fmt.format(med[run]) + ' ':>{width}s}" for run in runs))
    print(f"{'mean':39s} " + " ".join(f"{fmt.format(avg[run]) + ' ':>{width}s}" for run in runs))
    print(f"{'better / same / worse':39s} " + " ".join(
        f"{'ref' if run == args.reference else '{}/{}/{}'.format(*counts[run]):>{width}s}" for run in runs))

    # the same table as a CSV (values without the +/- marks), next to the evaluation file
    out = path.parent / f"per_selection_{args.measure}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["selection", "category"] + runs)
        w.writeheader()
        w.writerows(table)
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
