# Experiment 4: what evidence is left where SAM-Whistle loses the whistle

A longer summary is in `gap_evidence_summary.md`.

**Question:** In the stretches where SAM-Whistle loses a whistle, does its own confidence map, CREPE, or both, still show the whistle? Does CREPE still give a whistle a raised score when the whistle is not its top choice (which would make its full set of 360 pitch scores worth searching)? Which source better shows where a whistle ends?

**Why:** SAM-CREPE (the post-processing method in `../../`, run after SAM-Whistle) joins the pieces of a broken whistle and extends its missed start and end. To do this it has to decide, moment by moment, whether the whistle is still there. Before building it, I needed to know which evidence it can rely on, and whether the whistle is lost in the neural network or afterwards in the rule-based graph search. The plan was also to use all of CREPE's output: CREPE scores 360 pitch bins in every frame, but the team's CREPE output keeps only the top one. Searching the bins near the whistle's expected frequency could find the whistle even where a louder sound is CREPE's top choice. All 360 scores were saved for this test (`--save_activations` in CREPE's `predict.py`).

**Method:** Every 2 ms frame was put in one group:

| Group | Definition | Frames |
|---|---|---|
| Covered | An analyst traced the whistle and a SAM-Whistle point lies within 1 ms and 350 Hz | 5,890 |
| Gap | Traced, but no SAM-Whistle point for at least 10 ms, at 5 kHz or above | 1,734 |
| Below 5 kHz | Same as gap but below SAM-Whistle's range | 14 (CREPE grid) |
| Hole | Same as gap but for less than 10 ms | 416 |
| Past an end | Up to 30 ms beyond the trace's start or end, at the frequency extrapolated from its last 20 ms | 926 |

The two tools' scores mean different things: the map's score is how likely a point is part of a whistle, and CREPE's score is how likely a frequency is the main pitch of the sound at that moment. A map score of 0.5 and a CREPE score of 0.5 are therefore not comparable. Instead, each tool's score for the whistle was compared only with that same tool's scores for other frequencies at the same moment, and with that tool's own usual cut-off:

- **On-whistle score:** the highest score within 150 Hz of the analysts' trace (500 Hz past an end).
- **Separation (AUC):** the share of the same frame's background bins scoring below the on-whistle score. Background bins are within 3 kHz, excluding the whistle and its 0.5, 2 and 3 times harmonics.
- **Detection rate:** the share of frames whose on-whistle score passes the tool's usual threshold (map 0.5, as used by the graph search; CREPE 0.1, the team's threshold). Past an end this is a false-signal rate.
- **Top choice elsewhere:** the same measures, only for frames where the frequency the tool scores highest is more than 350 Hz from the analysts' whistle. In those frames the tool is mainly responding to another sound (a louder whistle, a harmonic or a background tone), and the question is whether it still gives the whistle a high score as well.

**Result:**

| Frames | Map AUC | Map at least 0.5 | CREPE AUC | CREPE at least 0.1 |
|---|---|---|---|---|
| Covered | 1.00 | 100% | 0.95 | 70% |
| Gap | 0.95 | 67% | 0.93 | 57% |
| Gap, top choice elsewhere | 0.90 | 44% | 0.83 | 14% |
| Covered, top choice elsewhere | 1.00 | 100% | 0.81 | 3% |
| Below 5 kHz | outside range | 0 of 6 | 1.00 | 6 of 14 |
| Past an end (false signals) | | 21% | | 11% |
| First 10 ms past the end | | 33% | | 20% |

- In two thirds of gap frames the map still marks the whistle: most gaps are not created by the network but by the graph search afterwards.
- Where the map is below 0.5 in a gap (578 of 1,734 frames), CREPE passes 0.1 in 26% of them.
- Searching all 360 CREPE pitch scores adds nothing. In frames where CREPE's top choice is another sound, its score in the whistle's own bins is as low as for empty frequencies (median 0.003 to 0.008), and it detects the whistle in only 14% of gap frames, against 57% across all gap frames. CREPE gives a whistle that is not its top choice no score at all; only its top choice is usable.
- CREPE is the better end-of-whistle cue (11% false signals against 21% for the map). Part of the map's excess is expected physically, because its 8 ms frames still contain the whistle just after it stops.
- The map's scores are nearly binary (99% of background cells below 0.14, whistle cells near 1.0): lowering its threshold from 0.5 to 0.01 raises gap detection only from 67% to 75%.

**Decision:**

- Post-process rather than retrain: the whistle survives the network and is lost in the rule-based graph search.
- Use the confidence map as the main evidence for joining fragments.
- Use only CREPE's top choice, not its 360 pitch scores (the original plan), accepted when it lies near the expected frequency (`../../evidence.py`). This gives CREPE a narrower role than first proposed: mainly deciding how far each whistle's start and end are extended, plus the third of gap frames where the map is blank. The 360 scores are still saved, because the top choice is read from them.
- CREPE cannot be the base of the method: it cannot represent a second whistle.
- Each source votes at its own threshold; raw scores are never mixed.

**How to reproduce:** From the repository root:

```
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\4-gap-evidence\check_evidence.py --all
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\4-gap-evidence\plot_evidence_example.py
```

`check_evidence.py --all` writes `results/g2_evidence_check.csv`; without `--all` it only prints the table for selection 26 and writes nothing. `plot_evidence_example.py` writes the example figure `results/g2_example_sel026.png`. Rerunning replaces both. The rates at other CREPE thresholds and the true-gap restriction come from additional checks with the same code and are not in the CSV.