# SAM-CREPE experiments

VIP Dolphin Acoustics, autumn 2026. The experiments behind SAM-CREPE (the method in the folder above: `../README.md` for how to run it, `../DESIGN.md` for how it works). They are numbered in the order the report tells them, and each has its own folder holding its README, its scripts and a `results/` folder. Every README uses the same headings: Question, Why, Method, Result, Decision, How to reproduce.

## Report section to folder

| Report | Folder | Headline result |
|---|---|---|
| Experiment 1 | `1-sam-whistle-reproduction/` | SAM-Whistle on DCLDE 2011 matches the paper: F1 0.889 (paper 0.897), fragmentation 1.16 (1.15) |
| Experiment 2 | `2-sam-vs-crepe/` | The tools fail in complementary ways so SAM-Whistle is the base and CREPE the evidence. Median coverage of an analyst's contour: by the other analyst 0.95 (human agreement, the realistic ceiling), CREPE 0.94, SAM-Whistle 0.90 |
| Experiment 3 | `3-graph-search-rerun/` | The graph search rerun from saved maps matches SAM-Whistle in 33 of 33 whistles, so the work can be done on a CPU |
| Experiment 4 | `4-gap-evidence/` | In 67% of gap frames the map still marks the whistle: the loss is in the graph search, not the network. CREPE is the better end-of-whistle cue (11% false signals against 21%) |
| Experiment 5 | `5-relaxed-graph-search/` | Tuning the graph search cannot fix fragmentation; 100/50 (coverage 0.88) is the bar to beat |
| Method | `../` (`../README.md`, `../DESIGN.md`) | The pipeline: fragments, clean, join, merge, extend, finalise |
| Experiment 6 | `6-ablation/` | Full SAM-CREPE (R6) against published SAM-Whistle (R0): coverage 0.85 to 0.91, missed start 24 to 6 ms, contours per window 9.4 to 4.3 |
| Evaluation measures | `evaluation/` | What every score means, and the scorer used by experiments 2, 5 and 6 |

All sars results are on the 33 development selections the method was designed on (`../inputs/`). They show the design works on that data, not how well it does on new recordings.

## Layout

| Folder | What |
|---|---|
| `<number>-<name>/` | One folder per experiment: `README.md`, its scripts, `results/` |
| `evaluation/` | The scorer and measure definitions; with `common/`, the only code that reads the analysts' traces |
| `common/` | Code shared by the experiments and data preparation: every location (`paths.py`), `.bin` reader, model output and analyst loaders, spectrogram plots |
| `data_prep/` | Makes the experiments' inputs from the team's recording (below) |

The data lives in `data/` in this folder (`SAM-CREPE/experiments/data/`, not in git): `raw/` (the team's files, never modified), `derived/` (made by `data_prep/`) and `model_outputs/` (SAM-Whistle and CREPE runs that the experiments read). The data used in the experiments can be found on Microsoft Teams at `AutoTracing/SAM-CREPE data inputs/dataa.zip`. Every location is set in `common/paths.py`.

Experiments 3 to 6 need only `data/model_outputs/` (in particular `data/model_outputs/test_inputs/sars/`). Experiment 2 and data preparation steps 1, 2 and 4 below also need `data/raw/sars_T08_1/` (the team's recording `T08_1.WAV`, `MasterT08_1.selections.txt`, `manual_contours/` and `test_whistle_samples/`).

## Set up (once)

The experiments use SAM-CREPE's own environment (`../README.md`, "Set up"), and a JDK for anything that runs SAM-Whistle's graph search (experiments 3 and 5, and experiment 6's stage A). From the repository root, in PowerShell:

```bash
$env:JAVA_HOME = 'C:\Program Files\Java\jdk-23'
```

SAM-Whistle's neural network needs an NVIDIA GPU, so the confidence maps are made on Google Colab (`../colab/create_sam_whistle_maps.ipynb`, and experiment 1's notebook). Everything else runs on a CPU.

## Run order from scratch

1. `data_prep/make_3s_samples.py`: finds each test whistle in `T08_1.WAV` and cuts a 3 s window (CREPE input).
2. `data_prep/make_sam_input.py`: the same windows at 192 kHz for SAM-Whistle; run SAM-Whistle on Colab and CREPE's `predict.py --save_activations` on them.
3. `evaluation/make_comparison.py`: experiment 2.
4. `data_prep/make_test_inputs.py`: one folder per selection in `data/model_outputs/test_inputs/sars/`, the input of experiments 3 to 5.
5. `data_prep/make_dev_inputs.py`: copies those folders into SAM-CREPE's `inputs/` without the analysts' traces (`../DESIGN.md`, "Step 1: what an inputs folder holds"), the input of experiment 6, and the traces into SAM-CREPE's `references/`, for its figures.
6. Experiments 3, 4 and 5, then experiment 6 (the ablation), with the commands in their READMEs.

With `data/model_outputs/test_inputs/sars/` already in place, start at step 5:

```
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\data_prep\make_dev_inputs.py
```

Every result folder can be checked against a fresh run: on 26/27 November 2026 experiments 2 to 6 were rerun with this environment, and every result file was byte-for-byte identical to what is stored here (apart from the ablation's scoring tables, which had been saved before the last method changes and were replaced; see `6-ablation/README.md`).
