"""What the models produced for one selection: SAM-Whistle's confidence map and contours, CREPE's scores.

No analyst data here so it cannot see the manual references -> the analysts live in analyst_reference.py, which only evaluation scripts import.

Reads SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/<stem>/. All times are on T08_1.WAV's clock (seconds), using the offsets in sample.json.
"""
import json
from dataclasses import dataclass

import numpy as np

from common.paths import TEST_INPUTS_SARS
from common.silbido_io import read_silbido


@dataclass
class ScoreGrid:
    """One evidence source's scores on its own grid. Both sources use this layout."""
    name: str             # "conf" (SAM-Whistle) or "crepe"
    values: np.ndarray    # [time x freq] score per frame and frequency bin, 0-1, exactly as the model wrote it
    t: np.ndarray         # (n_time,) centre of each frame, T08_1 seconds
    f: np.ndarray         # (n_freq,) frequency of each bin, Hz


@dataclass
class ModelOutputs:
    """Everything the models produced for one selection. Deliberately has no analyst field."""
    stem: str
    conf: ScoreGrid       # SAM-Whistle confidence: 5-50 kHz, 125 Hz apart, 2 ms frames
    crepe: ScoreGrid      # CREPE: 634 Hz-40.1 kHz, 20 cents apart (log), 2 ms frames, 1 ms later than conf
    sam: list             # [(t, f), ...] SAM-Whistle's published contours (frame centres)


def load_model_outputs(stem):
    """Load one selection's model outputs from SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/<stem>/ and put every time on T08_1's
    clock. Scores are returned exactly as the models wrote them; the map is only transposed to [time x freq]."""
    folder = TEST_INPUTS_SARS / stem
    off = json.loads((folder / "sample.json").read_text())["to_T08_1_s"]  # file time -> T08_1 time

    c = np.load(folder / "conf_map.npz") # file names as written by make_test_inputs.py
    a = np.load(folder / "crepe_act.npz")
    conf = ScoreGrid("conf", c["conf"].T, c["time_s"] + off["conf_map.npz"], c["freq_hz"].astype(float))
    crepe = ScoreGrid("crepe", a["activation"], a["time"] + off["crepe_act.npz"], a["freq_hz"].astype(float))
    sam = [(w[:, 0] + off["sam_detections.bin"], w[:, 1]) for w in read_silbido(folder / "sam_detections.bin")]
    return ModelOutputs(stem, conf, crepe, sam)
