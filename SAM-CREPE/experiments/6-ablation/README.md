# Experiment 6: ablation, the comparison runs R0 to R6

Date: 2026-11-13

Data: the 33 development selections of the sars recording, with the analysts' traces (64 traces; 2 analysts for most selections). Settings: the defaults in `../../settings.py` for every run.

**What was run:** Each run adds one step of SAM-CREPE, so the effect of each step can be seen on its own. R0 and R1 are SAM-Whistle with no repair: R0 at its published settings, R1 at the best settings-only alternative found in experiment 5 (`../5-relaxed-graph-search/`), the bar SAM-CREPE has to beat.

| Run | Fragments (minlen / maxgap, ms) | Steps switched on |
|---|---|---|
| R0 | 150 / 50 | none (published SAM-Whistle) |
| R1 | 100 / 50 | none |
| R2 | 50 / 50 | clean |
| R3 | 50 / 50 | clean, join on the map only |
| R4 | 50 / 50 | clean, join on the map and CREPE |
| R4m | 50 / 50 | as R4, plus merge parallel duplicates |
| R5 | 50 / 50 | as R4m, plus extend |
| R6 | 50 / 50 | all steps: as R5, plus finalise |

Every run was scored with `../evaluation/evaluate_contours.py`, the scorer used in experiment 5, against R0.

**Checked:** R0 and R1 reproduce published SAM-Whistle and experiment 5's 100/50 run exactly (the same coverage, pieces and contours per window), and stage A's fragments match experiment 5's contours in 33 of 33 selections at minlen 150. On 26 November 2026 the whole ablation was rerun from scratch with `run_all.ps1` into an empty folder: every `.bin`, provenance and decisions file was byte-for-byte identical to `results/`.

**Measures:** Each selection's value is the mean over its analysts; the table gives the median or mean over the 33 selections.

- **Coverage:** the share of the analyst's trace that has a detected point within 6 ms and 350 Hz (median). The second analyst reaches 0.94.
- **One piece:** the share of whistles found as a single contour.
- **Pieces:** the mean number of contours mostly on the whistle.
- **Missed start:** how much of the whistle's start is not detected (median, ms).
- **Other detections:** contours during the whistle that are not on it (mean).
- **Contours per window:** all contours in the 3 s window (mean), a measure of clutter.
- **Better / same / worse:** for each selection, coverage changed by more than 0.02 compared with R0, or not; p is a paired Wilcoxon signed-rank test.

**Results:**

| Run | Coverage | One piece | Pieces | Missed start (ms) | Other detections | Contours per window | Coverage vs R0: better / same / worse |
|---|---|---|---|---|---|---|---|
| R0 published | 0.85 | 76% | 1.26 | 24 | 1.95 | 9.4 | reference |
| R1 | 0.88 | 58% | 1.53 | 19 | 3.53 | 15.3 | 11 / 22 / 0 (p = 0.003) |
| R2 | 0.88 | 55% | 1.65 | 19 | 0.32 | 6.8 | 13 / 20 / 0 (p = 0.001) |
| R3 | 0.88 | 55% | 1.52 | 19 | 0.21 | 6.0 | 13 / 20 / 0 (p = 0.001) |
| R4 | 0.88 | 55% | 1.50 | 19 | 0.21 | 5.9 | 13 / 20 / 0 (p = 0.001) |
| R4m | 0.88 | 76% | 1.17 | 19 | 0.12 | 4.8 | 12 / 19 / 2 (p = 0.005) |
| R5 | 0.91 | 76% | 1.17 | 6 | 0.12 | 4.8 | 20 / 11 / 2 (p < 0.001) |
| **R6** | **0.91** | **76%** | **1.17** | **6** | **0.09** | **4.3** | **20 / 11 / 2 (p < 0.001)** |

R6, the full pipeline, is the best run. Compared with published SAM-Whistle it finds more of each whistle (coverage 0.85 to 0.91, better in 20 selections and worse in 2), breaks whistles into fewer pieces (1.26 to 1.17 on average; the share in one piece is the same, 76%, see the note in `../evaluation/README.md` on how that share is counted), misses much less of each start (24 to 6 ms), and produces far fewer stray contours (1.95 to 0.09 other detections during a whistle; 9.4 to 4.3 contours per window).

These are the results after the review of the figures on 2026-11-13 (see "Changes after reviewing the figures" below). Before it, R6 scored coverage 0.90, 79% in one piece, 1.14 pieces and a missed start of 11 ms: the share in one piece fell because a join that crossed a click is no longer made (sel 011 is now in two pieces, as the evidence supports). The `evaluation.csv` saved on 13 November had been written before that review; it was replaced on 26 November by the rescored current runs (the old copy is not in the repository).

**What each step contributes:**

- **Clean** removes almost all stray contours: other detections fall from 3.53 (R1) to 0.32 and contours per window from 15.3 to 6.8, with no loss of coverage.
- **Join** reduces the pieces from 1.65 to 1.50. Adding CREPE to join changes almost nothing (R3 and R4): in gaps, the map is the main evidence, as experiment 4 predicted.
- **Merge** raises the share of whistles in one piece from 55% to 76%. It mostly corrects how duplicates are counted: SAM-Whistle often traces one whistle twice, about 125 Hz apart.
- **Extend** gives the coverage gain (0.88 to 0.91) and cuts the missed start from 19 to 6 ms. This is where CREPE contributes most: it decides how far each start is extended.
- **Finalise** reduces the remaining stray contours (0.12 to 0.09) by applying the protocol's 100 ms minimum and the tone rule again.

**Changes after reviewing the figures (2026-11-13):** The side-by-side figures (`results/figures_R0_R1_R4m_R6/`) showed four kinds of problem. Each fix is a setting in `../../settings.py`:

- **Join routes climbing a click or jumping to a tone (sel 011, 032, 051).** A steepness limit alone cannot fix this, because a correct join (sel 023) falls as steeply over 20 ms (300 kHz/s) as some wrong ones. Two narrower rules: a route may not climb or fall faster than 320 kHz/s sustained over 20 ms (`max_sustained_slope_hz_per_s`; the analysts' traces reach 318 at their 99th percentile, 353 at most), which stops the click route in sel 011; and short flat fragments inside a tone band are removed (`remove_tone_band_fragments`), which stops the jump to the 20 kHz piece in sel 032. Sel 051 still joins to a piece at 20 to 21 kHz: that piece varies by more than 1 kHz and has its own harmonic, so it is probably a real sound, not the tone.
- **Starts not extended far enough (sel 006, 007, 009, 023, 028, 065 and others).** Many whistles start with a short hook that falls before the minimum, the opposite of the direction extend predicted from. Extend now looks more widely when there is no evidence on its predicted line (`extend_prediction = free`), and the same 320 kHz/s limit stops it climbing a click. Coverage improved in 9 selections (sel 006: 0.89 to 0.98) and got worse in none. In the remaining missed starts there is no usable evidence (no map, CREPE or harmonic evidence on the analyst's trace).
- **Two whistles joined into one (sel 016).** The figures now mark each contour's start and end: sel 016 is one contour from 1.8 to 2.9 s. The joining drop (6.6 kHz in 25 ms, 263 kHz/s) is within what real whistles do and the route has evidence at least every 20 ms, so by the protocol it is one whistle. No analyst traced it; to check with the team.
- **A whistle not detected at all (sel 008, around 2.3 to 2.7 s).** The map and CREPE both have evidence there (63% and 62% of moments), but SAM-Whistle's graph search keeps no contour in that band, even with no minimum length. SAM-CREPE starts from fragments, so it cannot recover a whistle with none. Not scored (no analyst traced it).

**Where R6 is worse than published SAM-Whistle:**

- **Coverage, 2 selections.** Sel 005 (0.81 to 0.78): a merge kept the trace beside the whistle rather than the one on it. Sel 040 (0.97 to 0.90): a join continues the whistle past the analysts' end.
- **Pieces, 5 selections with more.** In 3 (sel 002, 019, 074) published SAM-Whistle missed the whistle for at least one analyst (0 pieces) and R6 finds it, so this is a gain. The 2 real losses (sel 012 and 056) are parallel duplicates that merge did not combine, because the two traces are more than 350 Hz apart for over 20% of their overlap.
- **Overrun, 6 selections run further past the analysts' end than published SAM-Whistle does (by more than 5 ms).** Sel 023 and 040 (to 422 and 504 ms past the end): joins carry the whistle on, which raises the question of how long one whistle can be (the protocol gives only a minimum). Sel 002 (to 42 ms), 074 (to 26 ms), 005 (to 10 ms), 006 (to 8 ms).

**Limits:**

- **The same 33 selections were used to design SAM-CREPE.** These results show that the design works on the data it was built on; they are not an estimate of performance on new recordings. The settings must be frozen and tested on unseen sars recordings before any performance is reported.
- **Only the default settings were run.** A settings search (not part of this experiment, and not in the repository) was run before the changes of 2026-11-13 and needs rerunning with the new defaults before any other settings are chosen.
- **A timing offset of a few ms** between the analysts' traces and both models (`../../DESIGN.md`, "To watch and to experiment with later") affects the start and end measures in ms, and makes extended points on steep sweeps look further from the trace than they are.

**How to reproduce:** From the repository root (needs a JDK for stage A). If `SAM-CREPE\inputs` does not exist yet, make it first (and `SAM-CREPE\references`, for the figures) from `SAM-CREPE\experiments\data\model_outputs\test_inputs\sars\`:

```
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\data_prep\make_dev_inputs.py
SAM-CREPE\experiments\6-ablation\run_all.ps1 -Outputs <an empty folder>
```

It runs stage A with `--inputs SAM-CREPE\inputs`, the 33 development selections, rather than SAM-CREPE's default inputs folder (`inputs_sars_T08`); stage B follows stage A.

It makes SAM-Whistle's fragments at minlen 50, 100 and 150, runs R0 to R6 and scores them, writing everything to the folder given. Without `-Outputs` it writes to `results/`, but every run there already exists and SAM-CREPE never overwrites a run: give an empty folder and compare it with `results/`. Running `../../run.py` on its own writes to `SAM-CREPE/outputs/` instead, unless the environment variable `SAM_CREPE_OUTPUTS` points elsewhere (which is what `run_all.ps1` sets). The two figure folders are not remade by run_all.ps1. Make them afterwards, with `SAM_CREPE_OUTPUTS` set to the same folder: $env:`SAM_CREPE_OUTPUTS = '<the folder>'`, then `SAM-CREPE\.venv\Scripts\python SAM-CREPE\figures.py --sam-run R0 --run R6` and `SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\evaluation\plot_runs.py --runs R0 R1 R4m R6 --eval <the folder>\evaluation.csv --inputs SAM-CREPE\inputs`. `plot_runs.py` needs `--inputs`: its default is SAM-CREPE's `inputs_sars_T08`, whose windows are cut differently.

**Files in `results/`:**

| File or folder | Contents |
|---|---|
| `fragments_minlen<M>_maxgap50/` | Stage A: SAM-Whistle's graph search fragments per selection |
| `R0/` to `R6/` | One folder per run: `<selection>.bin` (SAM-Whistle format), `<selection>_provenance.csv` (where every point came from), `decisions.csv` (every decision with its reason), `settings.json` |
| `evaluation.csv` | One row per run, selection and analyst, from `../evaluation/evaluate_contours.py` |
| `per_selection_<measure>.csv` | One measure for every selection and run, from `../evaluation/compare_runs.py` |
| `figures_R0_R1_R4m_R6/`, `figures_R0_R6/` | Side-by-side figures per selection (`../evaluation/plot_runs.py`, `../../figures.py`) |
