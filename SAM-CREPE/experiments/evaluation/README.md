# How SAM-CREPE's results are measured

This page explains every number in the experiment READMEs (experiment 5 and the ablation in particular), for a reader who has not worked with whistle detection before. The code in this folder is the only code that reads the analysts' traces; the method (`../../`) never does.

## The words used

- **Whistle:** a dolphin's tonal call. Its pitch (frequency) rises and falls over time, typically between about 5 and 25 kHz, and it lasts from a tenth of a second to a second or two.
- **Spectrogram:** a picture of sound, with time across, frequency up, and loudness as darkness. A whistle shows up as a thin curved line.
- **Contour:** a whistle drawn as a line of points, each point a time and a frequency. Both the computer and the analysts produce contours.
- **Detection:** a contour produced by the computer (SAM-Whistle, or SAM-Whistle repaired by SAM-CREPE).
- **Analyst trace:** a contour drawn by hand by a member of the team, following the team's annotation protocol. It is the reference the detections are judged against: we assume the analyst is right.
- **Selection:** one whistle chosen from the recording for testing. Each selection is analysed in a 3 second window of audio around the whistle. There are 33 selections, traced by one or two analysts each, so 64 analyst traces in total.
- **Run:** one complete pass of the method over all 33 selections with one set of settings (R0 to R6). Each run produces a set of detections for every selection.

## When does a detection "match" a trace?

A detected point matches the analyst's trace if it is close in both frequency and time:

- **within 350 Hz** of the trace's frequency. This is the tolerance SAM-Whistle's own authors use. For scale, 350 Hz is about 3% of a 12 kHz whistle.
- **within 6 ms** of the trace's time. The computer and the analysts place their points at slightly different moments, so an exact time match is not expected.

## The measures, one by one

### Coverage

How much of the whistle was found. Picture the analyst's trace with a dot every 5 ms along it: a 1 second whistle has 200 dots. For each dot, look for any detected point that matches it (within 350 Hz and 6 ms). Coverage is the share of dots that have a match: if 180 of the 200 do, coverage is 0.90. 1.00 means the whole whistle was found; 0 means none of it.

It does not matter which detection supplied the matching points, or how many detections there are. That is why coverage is always read together with pieces and other detections.

### Pieces

Into how many parts the whistle was broken. Every detection that overlaps the whistle in time is checked: if at least half of its points (during the whistle) match the trace, it is counted as a **piece** of that whistle.

- **1 piece:** the whistle was found as one whole contour, the ideal.
- **2 or more:** the whistle was found in parts (fragmented), or the same stretch was traced twice side by side (a duplicate). Both count against the method, because an analyst would have to stitch or tidy them.
- **0 pieces:** the whistle was not found at all.

### Whistles in one piece

The share of the 33 selections whose whistle was found in one piece. Read the note at the end of this page: as currently calculated, it also counts whistles that were not found at all.

### Other detections

Detections during the whistle that are not pieces of it: something else was detected while the whistle was happening. These are stray detections, a steady background tone, a harmonic (a fainter copy of the whistle at two or three times its frequency), or another sound. Lower is better: each one is something an analyst would have to check and delete.

### Contours per window

All detections in the whole 3 second window, whether on the whistle or not. A measure of clutter: how much an analyst would have to look through. Lower is better, as long as coverage does not fall.

### Missed start and missed end

How much of the beginning (or the end) of the whistle was not detected, in milliseconds: from where the analyst's trace starts to where the first piece starts. Whistle starts are often faint, so this is where most detectors lose part of the whistle. Lower is better.

### Overrun

How far the detection runs past the whistle, in milliseconds: how much it starts too early plus how much it continues after the analyst's trace ends. This happens when a detection carries on into a following sound, or when two whistles are joined into one. Lower is better.

### Frequency deviation and off fraction

How closely the pieces follow the trace: the average distance in Hz between the detected points and the trace (frequency deviation), and the share of the pieces' points that are more than 350 Hz away (off fraction). Lower is better for both.

## From 64 traces to one number per run

1. Each analyst trace is scored on its own, against all of the run's detections in that selection's window.
2. Each selection gets one value per measure: the average over its analysts. So "1.5 pieces" means one analyst's trace was found in 1 piece and the other's in 2.
3. Each run gets one value per measure, over the 33 selections. For coverage, missed start and overrun this is the **median** (the middle value, so one very good or very bad selection does not pull it); for pieces, other detections and contours per window it is the **mean** (the average).

## Comparing two runs

- **Better / same / worse:** for each selection, did coverage go up by more than 0.02, down by more than 0.02, or stay within 0.02 compared with the reference run (usually published SAM-Whistle, R0)? For example "18 / 13 / 2" means 18 selections improved, 13 hardly changed and 2 got worse. Changes smaller than 0.02 are treated as no change, because they are within the noise of the measurement.
- **p (Wilcoxon signed-rank test):** a statistical test of whether the per-selection changes lean consistently one way, or could have arisen by chance. A small p (below 0.05, and especially below 0.01) means the improvement is consistent across selections rather than a fluke of a few. It says nothing about how large the improvement is.

## What the best possible score looks like

Two analysts tracing the same whistle do not agree perfectly. Scoring one analyst's trace as if it were a detection of the other's gives a coverage of **0.94** (median). This is a realistic ceiling: a detector cannot be expected to agree with an analyst better than another analyst does.

## Things to keep in mind

- **Coverage alone can be misleading.** A method that drew lines everywhere would cover every whistle. Always read coverage with pieces, other detections and contours per window.
- **A small timing difference.** The analysts' traces sit about 6 ms earlier in time than both computer models. This uses up most of the 6 ms time tolerance on fast-changing whistles, so coverage is slightly lower than it should be, for every run alike.
- **"Whistles in one piece" also counts missed whistles.** As calculated now, a selection counts as "in one piece" if its average number of pieces is 1 or less, so a whistle that was not found at all (0 pieces) also counts. With the stricter rule "exactly one piece for every analyst's trace", published SAM-Whistle finds 61% of whistles in one piece (not 76%) and SAM-CREPE (R6) 70% (not 79%): the improvement is larger than reported. Published SAM-Whistle misses at least one analyst's whistle entirely in 5 selections, SAM-CREPE in 3.
- **These are the development selections.** The method was designed and tuned on the same 33 selections it is measured on here, so the results show that the design works on them, not how well it will do on new recordings.

## Where this is calculated

All in this folder: `make_comparison.py` (coverage, pieces, other detections, missed start and end, frequency deviation; it also builds experiment 2's comparison), `evaluate_contours.py` (overrun, off fraction, contours per window, the summary over selections and the comparison between runs), `compare_runs.py` (per-selection tables) and `plot_runs.py` (side-by-side figures of any runs). The same code scored SAM-Whistle in experiment 5 (`../5-relaxed-graph-search/`) and every ablation run (`../6-ablation/`), so all results are measured the same way.

Usage, from the repository root:

```
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\evaluation\evaluate_contours.py --root <folder of run folders> --sets R0 R6 --reference R0 --out evaluation.csv
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\evaluation\compare_runs.py --csv <folder>\evaluation.csv --measure sam_pieces
$env:SAM_CREPE_OUTPUTS = '<folder of run folders>'; SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\evaluation\plot_runs.py --runs R0 R6
```

Without `--root`, `evaluate_contours.py` scores experiment 5's folders. Only runs on the development set (`SAM-CREPE/inputs/`) can be scored: the scorer uses the development windows' time offsets (`SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/`), and runs on any other inputs folder, such as SAM-CREPE's default `inputs_sars_T08`, would be shifted by the wrong amount without any error. `plot_runs.py` reads and writes in the method's output folder (`SAM_CREPE_OUTPUTS`, see `../../helpers/paths.py`).
