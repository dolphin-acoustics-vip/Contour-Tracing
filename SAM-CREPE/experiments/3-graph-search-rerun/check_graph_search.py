"""Check experiment 3 and run the graph search baseline: SAM-Whistle's own graph search run locally on the
saved confidence maps with its published or relaxed settings.

For each selection in SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/ this:
  1. builds SAM-Whistle's TonalTracker (SAM-CREPE/external/SAM-Whistle, unmodified) with the same settings as the
     Colab run (the eval_tonal.py flags, parsed by SAM-Whistle's own tyro config), on sam_input.wav, plus
     the --minlen-ms and --maxgap-ms given here;
  2. replaces its spectrogram with the saved confidence map (conf_map.npz) instead of running the model,
     which is what TonalTracker.sam_inference() would have put there;
  3. runs graph search as eval_tonal.extract_tonals() does (reset, thre 0.5, build_graph), then turns the
     graph into contours with get_tonals_safe(): a copy of SAM-Whistle's get_tonals() loop that skips
     fragments of 3 points or fewer instead of crashing on them (see get_tonals_safe);
  4. compares the contours with sam_detections.bin from Colab and saves them.

experiment 3: at the published settings (minlen 150, maxgap 50) every selection must match Colab exactly
also writes SAM-CREPE/experiments/3-graph-search-rerun/results/g1_graph_search_check.csv.
Baseline: other settings are expected to differ from Colab - the output table shows by how much

Outputs, per setting, in SAM-CREPE/experiments/5-relaxed-graph-search/results/baselines/sars/minlen<M>_maxgap<G>/:
    <stem>.bin   the contours, silbido format (SAM-Whistle's own writer), same time base as
                 sam_detections.bin: seconds from the start of sam_input.wav, frames labelled by their start
    <csv name>   one row per selection (--csv, default graph_search.csv)

Run with SAM-CREPE's environment (Python >= 3.12, torch, jpype) with JAVA_HOME set so JPype can start
the JVM that runs silbido's graph code (the .jar files in sam_whistle/evaluate/tonal_extraction/jar), from the repository root:
    $env:JAVA_HOME = 'C:\\Program Files\\Java\\jdk-23'
    SAM-CREPE\\.venv\\Scripts\\python SAM-CREPE\\experiments\\3-graph-search-rerun\\check_graph_search.py [--minlen-ms 150] [--maxgap-ms 50]
        [--csv graph_search.csv] [--stems T08_1_sel_011 ...]
"""
import argparse
import contextlib
import csv
import io
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
from common.paths import BASELINES_SARS, GRAPH_SEARCH_RERUN, SAM_WHISTLE_CODE, TEST_INPUTS_SARS  # noqa: E402
from common.silbido_io import read_silbido  # noqa: E402

# SAM-Whistle is not pip-installed in a way that puts it on the path here so import it from the clone
# Importing tonal_tracker also imports tonal_extraction/__init__.py, which starts the JVM (needs JAVA_HOME).
sys.path.insert(0, str(SAM_WHISTLE_CODE))
import tyro  # noqa: E402
from sam_whistle.config import TonalConfig  # noqa: E402
from sam_whistle.evaluate.tonal_extraction.tonal_tracker import TonalTracker  # noqa: E402
from sam_whistle.utils.write_binary import writeTimeFrequencyBinary  # noqa: E402

# the flags of the Colab run (experiment 1 notebook, cell 1f), minus the eval_tonal.py-only ones
# (--model, --min_thre/--max_thre/--thre_num, which only pick the model and the thresholds to sweep).
# --use_conf makes TonalTracker expect a confidence map (0-1) rather than a dB spectrogram; the
# spect_cfg flags must match because they set the spectrogram shape the map has to fit
COLAB_FLAGS = ["--use_conf", "--spect_cfg.normalize", "zscore", "--spect_cfg.no_center",
               "--spect_cfg.interp", "linear", "--spect_cfg.kernel_size", "3", "--log_dir", "logs/sam"]
# confidence a spectrogram peak needs to become a graph node 
# (TonalConfig.thre_norm; the Colab run used --min_thre 0.5 --max_thre 0.5, i.e. this single threshold)
THRESHOLD = 0.5
PUBLISHED = dict(minlen_ms=150, maxgap_ms=50)   # TonalConfig defaults - as in the paper

class _Tracker(TonalTracker):
    """SAM-Whistle's TonalTracker, reading its audio from <selection folder>/sam_input.wav instead of SAM-Whistle's
    own layout (<root_dir>/audio/<stem>.wav). sam_input.wav is a copy of that file (data_prep/make_test_inputs.py).
    Never loads annotations: there are none for these selections (the full SAM-Whistle returns an empty list), and the
    trimmed copy in external/SAM-Whistle/ has no annotation reader (utils/anno.py), as in helpers/graph_search.py."""

    def _load_spectrogram(self, stem):
        self.audio_dir = TEST_INPUTS_SARS / stem # SAM-Whistle reads <audio_dir>/<name>.wav
        return super()._load_spectrogram("sam_input")

    def _load_gt_tonals(self, stem):
        return [] # no annotations, as before; the graph search never uses them

@dataclass
class Contour:
    """What SAM-Whistle's writer expects (as eval_tonal.tonal_save builds it)."""
    time: np.ndarray
    freq: np.ndarray

def contours_match(a, b, tol=1e-9):
    """Same number of contours with the same points, in any order. Returns (match, max abs difference).

    a, b: lists of arrays with columns (time s, freq Hz). The Java graph code does not promise an order,
    so both lists are sorted by (start time, start frequency, length) before pairing them up.
    """
    if len(a) != len(b):
        return False, float("nan") # different number of contours
    key = lambda c: (round(float(c[0, 0]), 6), round(float(c[0, 1]), 3), len(c))
    worst = 0.0
    for x, y in zip(sorted(a, key=key), sorted(b, key=key)):
        if x.shape != y.shape:
            return False, float("nan") # a pair with different numbers of points
        worst = max(worst, float(np.abs(x - y).max())) # largest time or frequency difference
    return worst <= tol, worst

def get_tonals_safe(tracker):
    """SAM-Whistle's TonalTracker.get_tonals() (tonal_tracker.py:376-423), line for line, 
    EXCEPT that fragments with 3 points or fewer are skipped instead of crashing

    get_tonals() keeps a fragment if it is longer than minlen and its points are not too sparse: 
    the mean time from each point to the point 3 later must be under 18 frames (36 ms). 
    That sparsity check raises ValueError on fragments of <= 3 points. 
    At the published settings they can't pass the length test (3 points 50 ms apart span at most 100 ms < 150 ms)
    but with a lower minlen or a longer maxgap they can. 
    Skipping them is what the check would do anyway: it has no 3-apart pairs to average.

    Returns (contours, n_skipped): contours as a list of arrays (time s, freq Hz) as get_tonals() returns.
    """
    kept, n_skipped = kept_edges(tracker)
    return [points for _, _, points in kept], n_skipped

def kept_edges(tracker):
    """The loop of get_tonals_safe(), keeping each contour's graph and edge as well 
    (SAM-CREPE's get_fragments.py needs to know where each piece was cut at a crossing).

    Returns (kept, n_skipped): kept is a list of (graph id, edge, points array (time s, freq Hz)).
    """
    kept, n_skipped = [], 0
    for subgraph in tracker.active_set.getResultGraphs():
        graph = subgraph.disambiguate(tracker.cfg.disambiguate_s, tracker.freq_bin, False, False)
        for edge in graph.topological_sort():
            tone = edge.content
            if tone.get_duration() <= tracker.minlen_s:
                continue # too short (get_tonals counts these as discarded)
            samples = np.array(tone.get_time()) / 0.002 # as stat_avg_nth_wait_times(tone, 3)
            if len(samples) <= 3:
                n_skipped += 1 # where get_tonals() would crash
                continue
            if np.mean(samples[3:] - samples[:-3]) < 18:
                kept.append((int(subgraph.getGraphId()), edge, np.array([[t.time, t.freq] for t in tone])))
    return kept, n_skipped

def run_graph_search(stem, conf, minlen_ms, maxgap_ms):
    """SAM-Whistle's graph search on a saved confidence map. Returns (contours, n_skipped): 
    contours as a list of arrays with columns (time s from the start of sam_input.wav, frames labelled by their start;
    freq Hz)."""
    return get_tonals_safe(build_tracker(stem, conf, minlen_ms, maxgap_ms))


def build_tracker(stem, conf, minlen_ms, maxgap_ms, threshold=THRESHOLD):
    """A TonalTracker whose graph has been built from a saved confidence map, ready for get_tonals_safe() or kept_edges()."""
    # Parse the settings with SAM-Whistle's own config parser, as eval_tonal.py does, so every default
    # we don't set (max slope 1000 Hz/ms, ...) is SAM-Whistle's own. 
    # minlen and maxgap reach both the Python filter and the Java pruning through this config.
    # root_dir is the selection's folder: it has no anno/ subfolder, so no annotations are loaded (as before)
    cfg = tyro.cli(TonalConfig, args=COLAB_FLAGS + ["--root_dir", str(TEST_INPUTS_SARS / stem),
                                                   "--minlen_ms", str(minlen_ms), "--maxgap_ms", str(maxgap_ms)])
    # The constructor loads sam_input.wav from the selection's folder and builds the normalised spectrogram,
    # the input sam_inference() would feed the model.
    # We only need it for the shape check and the tracker's settings (hop, frequency offset, ...)
    # its values are replaced below:
    with contextlib.redirect_stdout(io.StringIO()): # TonalTracker prints per-file chatter
        tracker = _Tracker(cfg, stem)
    # conf_map.npz was saved from tracker.spect_map right after sam_inference() on Colab, so it has
    # the same layout (361 rows, row 0 = 5 kHz; one column per 2 ms frame).
    assert tracker.spect_map.shape == conf.shape, f"{stem}: map {conf.shape} vs tracker {tracker.spect_map.shape}"
    tracker.spect_map = conf # what sam_inference() would have set
    # The next lines are eval_tonal.extract_tonals() without its scoring and saving.
    tracker.reset() # empty the graph, start at frame 0
    tracker.thre = threshold
    with contextlib.redirect_stdout(io.StringIO()):
        tracker.build_graph() # peaks per frame -> linked graph (Java)
    return tracker # get_tonals_safe(): graph -> contours

def main():
    # Get arguments
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--minlen-ms", type=int, default=PUBLISHED["minlen_ms"], help="shortest contour kept (150 = published)")
    ap.add_argument("--maxgap-ms", type=int, default=PUBLISHED["maxgap_ms"], help="longest gap a contour may bridge (50 = published)")
    ap.add_argument("--csv", default="graph_search.csv", help="name of the per-selection table, written in the setting's folder")
    ap.add_argument("--stems", nargs="*", help="only these selections (default: all)")
    args = ap.parse_args()

    stems = args.stems or sorted(p.name for p in TEST_INPUTS_SARS.glob("T08_1_sel_*"))
    published = args.minlen_ms == PUBLISHED["minlen_ms"] and args.maxgap_ms == PUBLISHED["maxgap_ms"]
    out_dir = BASELINES_SARS / f"minlen{args.minlen_ms}_maxgap{args.maxgap_ms}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for stem in stems:
        folder = TEST_INPUTS_SARS / stem
        conf = np.load(folder / "conf_map.npz")["conf"] # [361 freq rows x 1500 frames]
        local, n_skipped = run_graph_search(stem, conf, args.minlen_ms, args.maxgap_ms)
        writeTimeFrequencyBinary(str(out_dir / f"{stem}.bin"), [Contour(c[:, 0], c[:, 1]) for c in local])
        # the contours SAM-Whistle wrote on Colab (eval_tonal.tonal_save), same time base as `local`
        colab = read_silbido(folder / "sam_detections.bin")
        # at relaxed settings the contours are expected to differ; the table then shows by how much
        match, worst = contours_match(local, colab)
        rows.append(dict(stem=stem, minlen_ms=args.minlen_ms, maxgap_ms=args.maxgap_ms,
                         colab_contours=len(colab), local_contours=len(local),
                         colab_points=sum(len(c) for c in colab), local_points=sum(len(c) for c in local),
                         skipped_le3_points=n_skipped, match=match, max_abs_diff=worst))
        print(f"{stem}: Colab {len(colab):2d} contours / local {len(local):2d}  "
              f"{'MATCH' if match else 'DIFFERENT'}  (max diff {worst:.3g}; skipped {n_skipped} tiny)")

    n = sum(r["match"] for r in rows)
    print(f"\n{n} of {len(rows)} selections match Colab exactly "
          f"(minlen {args.minlen_ms} ms, maxgap {args.maxgap_ms} ms, threshold {THRESHOLD})")
    tables = [out_dir / args.csv]
    if published and not args.stems: # the full published run is also the experiment 3 record
        GRAPH_SEARCH_RERUN.mkdir(parents=True, exist_ok=True)
        tables.append(GRAPH_SEARCH_RERUN / "g1_graph_search_check.csv")
    for out in tables:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"written: {out}")
    print(f"contours: {out_dir}")


if __name__ == "__main__":
    main()