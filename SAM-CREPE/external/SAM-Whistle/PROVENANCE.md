# SAM-Whistle, the files SAM-CREPE's stage A uses

This folder is a subset of SAM-Whistle's Python package, holding only the files whose code runs when `SAM-CREPE/get_fragments.py` builds the graph (through `SAM-CREPE/helpers/graph_search.py`), when experiments 3 and 5 rerun the graph search (`SAM-CREPE/experiments/3-graph-search-rerun/check_graph_search.py`), and when SAM-CREPE writes its `.bin` files (`SAM-CREPE/finalise.py`). It was made from a full copy of SAM-Whistle, so that the graph search can be run without SAM-Whistle's model code and its dependencies.

Source: https://github.com/xixinzhang/sam_whistle, commit 8b48829203a1427e985dddae2619d862ad1395cd (2025-10-30, "fix bug of visualization shape"), copied on 2026-11-13 into `SAM-CREPE/external/SAM-Whistle/`; this subset made from that copy on 2026-11-19.

## Files

Copied unchanged:

- `sam_whistle/__init__.py`
- `sam_whistle/config.py`: `TonalConfig` and its defaults
- `sam_whistle/evaluate/__init__.py` (empty)
- `sam_whistle/evaluate/tonal_extraction/__init__.py`: starts Java and loads the silbido classes
- `sam_whistle/evaluate/tonal_extraction/jar/` (`silbido-classes-1.1-beta2.jar`, `Jama-1.0.3.jar`, `commons-math3-3.2.jar`): the graph code
- `sam_whistle/utils/audio.py`: loading the audio and making the spectrogram
- `sam_whistle/utils/tone.py`: peak picking
- `sam_whistle/utils/write_binary.py`: SAM-Whistle's writer for its `.bin` contour files, used by `SAM-CREPE/finalise.py` and `check_graph_search.py`

## Changes from the published code

- `sam_whistle/evaluate/tonal_extraction/tonal_tracker.py`: removed the line `from sam_whistle.model import *`. The model classes are only used in `TonalTracker`'s inference methods (`sam_inference` and the other model methods), which stage A never calls because it reads a confidence map that was already made. Calling one of those methods in this copy raises `NameError`.
- `sam_whistle/utils/__init__.py`: new file importing only `audio` and `tone`. The published one also imports `graph`, `prompt`, `visualize`, `anno` and `eval`, which stage A does not use and which need further packages.

Left out: `model/`, `datasets/`, `main.py`, `evaluate/eval_conf.py`, `evaluate/eval_tonal.py`, the other `utils/` modules (including `anno.py`, the annotation reader: the graph search never loads annotations), `pyproject.toml` and `README.md`.

## Running it

Needs `numpy`, `scipy`, `matplotlib`, `tqdm`, `tyro`, `torch` (CPU build is enough), `torchaudio`, `librosa` and `jpype1`, and a JDK with `JAVA_HOME` set.

Checked with this subset: stage A's fragments match experiment 5's contours in all 33 development selections (`get_fragments.py` reports this in `fragments.csv`), experiment 3 still matches SAM-Whistle's Colab output exactly, and experiments 5 and 6 reproduce their stored results.

## Licence

The upstream repository has no licence file. Check with its authors before sharing this copy outside the VIP.
