# Experiment 2: SAM-Whistle against CREPE on the sars whistles

Results are from 22 October 2026 on 33 bottlenose dolphin whistles from the sars recording T08_1. The full write-up with every measure defined can be found in this folder's `results/sars/README.md`.

**Question:** Where do SAM-Whistle and CREPE each fail on the team's own data, and how close do they come to the agreement between two human analysts?

**Why:** To choose how, or whether, to combine the two tools. If they fail in the same places, combining them adds nothing.

**Method:**

- Data: 33 whistles chosen by the team as examples of known CREPE behaviours, in 7 categories. 31 were traced by two analysts in PAMGuard ROCCA, so there are 64 analyst traces.
- Tools: CREPE with the bottlenose dolphin model of Best et al. (2025), points with confidence above 0.1; SAM-Whistle with its published model and settings.
- Each analyst contour was placed in the recording by matching the analyst's clip sample by sample, then sliding the contour to where it lies on the most spectrogram energy.
- Coverage: the share of an analyst's contour (sampled every 5 ms) with a test point within 6 ms and 350 Hz. 350 Hz is SAM-Whistle's own matching tolerance.
- Human agreement: for the 31 whistles traced by two analysts (Alex with Andrew, or Alex with Jackie), one analyst's contour is taken as the reference and the other analyst's contour is scored against it, exactly as if it were a detector. Done both ways round, this gives 62 comparisons. It shows how closely two trained people agree, and so the best score any automatic method can realistically reach.

**Result:** On the same 62 comparisons (each double-traced whistle, with each of its analysts as the reference in turn):

| Test track | Median coverage | Mean coverage |
|---|---|---|
| The other analyst (human agreement) | 0.95 | 0.92 |
| CREPE | 0.94 | 0.87 |
| SAM-Whistle | 0.90 | 0.80 |

The two tools fail in complementary ways:

- SAM-Whistle separates whistles and ignores clicks (mean coverage 0.88 against CREPE's 0.69 in the Broadband Click Trace category), but loses parts of each whistle. It missed the start by more than 30 ms in 10 of the 31 whistles it found, split 4 whistles with 6 gaps of 46 to 138 ms (all beyond its 50 ms gap limit), and produced 61 extra detections during the targets: 45 harmonics, 15 near-constant tones and 1 other.
- CREPE follows a whistle continuously, but has no notion of separate whistles and drifts onto tonal noise: in 11 whistles more than 20% of its points were off the whistle, often on a constant tone near 19.4 kHz.

Analysts agree on when a whistle starts (median 5 ms apart) and on its frequency, but in 4 whistles disagree about where it ends by more than 100 ms.

**Decision:** The two methods should be combined with SAM-Whistle as the primary framework and CREPE as a supplementary source of acoustic evidence. SAM-Whistle provides the structural information, identifying where individual whistles occur, while CREPE provides local pitch estimates from the audio in regions where SAM-Whistle fails to capture the whistle. CREPE is unsuitable as the primary method because it estimates one pitch at a time and cannot distinguish overlapping whistles.

Human agreement is also used as the realistic ceiling in later experiments: two analysts agree on about 95% of a contour (differing mostly on where a whistle ends), therefore a method cannot be expected to agree with one analyst more closely than another analyst does. Experiments 5 and 6 report it as 0.94, because they first average each whistle over its analysts and then take the median over the 33 whistles, instead of the median over the 62 single comparisons used here.

**How to reproduce:** From the repository root, after the data preparation steps in `../README.md` (this experiment needs the team's raw files in `SAM-CREPE/experiments/data/raw/sars_T08_1/`):

```
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\evaluation\make_comparison.py
```

It rebuilds everything in `results/sars/` except its README: it first deletes everything else in that folder, so keep any other files elsewhere. `make_comparison.py` lives in `../evaluation/` because its measures are also the scorer used by experiments 5 and 6.