"""This script reads the analysts' contours (the ground truth). 
Imported by evaluation scripts (experiment 4, step 3 scoring) only.

Reads SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/<stem>/analyst_*.csv. Times on T08_1.WAV's clock as in model_outputs.py.
"""
import csv
import json
from dataclasses import dataclass

import numpy as np

from common.paths import TEST_INPUTS_SARS

# Protocol: a silence under 20 ms is still one whistle. Don't draw the reference across longer gaps in a trace.
MAX_TRACE_GAP_S = 0.020

def load_analysts(stem):
    """{name: (t, f)} each analyst's traced points; t in T08_1 seconds, f in Hz (on a 93.75 Hz grid)."""
    folder = TEST_INPUTS_SARS / stem
    meta = json.loads((folder / "sample.json").read_text())
    off = meta["to_T08_1_s"]["analyst_*.csv"]
    analysts = {}
    for who in meta["analysts"]:
        with open(folder / f"analyst_{who}.csv", newline="") as fh:
            rows = np.array([(float(r["time_s"]), float(r["freq_hz"])) for r in csv.DictReader(fh)])
        analysts[who] = (rows[:, 0] + off, rows[:, 1])
    return analysts

@dataclass
class Reference:
    """The analysts' whistle at a set of frame times. NaN where no analyst traced."""
    lo: np.ndarray          # (n_time,) lowest analyst frequency at this frame, Hz
    hi: np.ndarray          # (n_time,) highest, Hz (= lo with one analyst)
    n: np.ndarray           # (n_time,) how many analysts traced this frame
    interp_err: np.ndarray  # (n_time,) Hz, how far a straight line misses the traced points around this frame

def trace_on_frames(t_pts, f_pts, t_frames):
    """One analyst's trace at the given frame times, by straight lines between the traced points.

    Returns (f, err), both (len(t_frames),):
        f    Hz; NaN before the first point, after the last, and inside gaps > MAX_TRACE_GAP_S
        err  Hz; leave-one-out error of the two traced points either side: drop the point, predict it
             from its neighbours. Pessimistic (doubles the spacing) but flags bends and steps.
    """
    assert np.all(np.diff(t_pts) > 0), "analyst times must strictly increase"
    f = np.interp(t_frames, t_pts, f_pts, left=np.nan, right=np.nan)
    i = np.clip(np.searchsorted(t_pts, t_frames, side="right") - 1, 0, len(t_pts) - 2) # traced point before each frame
    f[t_pts[i + 1] - t_pts[i] > MAX_TRACE_GAP_S] = np.nan

    loo = np.zeros(len(t_pts))
    if len(t_pts) >= 3:
        w = (t_pts[1:-1] - t_pts[:-2]) / (t_pts[2:] - t_pts[:-2]) # where each point sits between its neighbours
        loo[1:-1] = np.abs(f_pts[1:-1] - (f_pts[:-2] + w * (f_pts[2:] - f_pts[:-2])))
        loo[0], loo[-1] = loo[1], loo[-2] # end points have one neighbour; borrow
    err = np.maximum(loo[i], loo[i + 1])
    err[np.isnan(f)] = np.nan
    return f, err


def reference_on(t_frames, analysts):
    """All analysts' traces at these frame times (e.g. grid.t), as a band from the lowest to the highest trace."""
    traced = [trace_on_frames(t, f, t_frames) for t, f in analysts.values()]
    F = np.array([f for f, _ in traced]) # [analyst x time]
    E = np.array([e for _, e in traced])
    # fmin/fmax ignore NaN (an analyst who didn't trace that frame) and give NaN only if no analyst did
    return Reference(lo=np.fmin.reduce(F, axis=0), hi=np.fmax.reduce(F, axis=0),
                     n=np.sum(~np.isnan(F), axis=0), interp_err=np.fmax.reduce(E, axis=0))
