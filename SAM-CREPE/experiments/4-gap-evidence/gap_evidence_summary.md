# Can a pitch tracker help an automatic whistle tracer trace whole whistles?

## Summary

**The problem.** SAM-Whistle is an automatic tool that traces dolphin whistles on a spectrogram. It often breaks one whistle into several pieces, or misses its start or end. SAM-CREPE is a repair step, run after SAM-Whistle, that joins the pieces of a broken whistle and extends its missed start and end (the method in `SAM-CREPE/`).

**What SAM-CREPE needs.** At each point it has to answer: "is the whistle still here, near the frequency we expect?" We tested two sources that could answer this:
- **SAM-Whistle's confidence map:** the tool's own internal score of where whistles are.
- **CREPE:** a separate pitch tracker, using a model trained on bottlenose dolphins.

We compared both against whistles traced by hand by the team's analysts.

| Question | Answer |
|---|---|
| Where SAM-Whistle loses the whistle, does its confidence map still show it? | **Mostly yes:** in 67% of the missing stretches |
| Can CREPE fill in where the confidence map is blank? | **Partly:** about a quarter of those places |
| If CREPE is locked onto another sound, does it still notice the whistle? | **No** |
| Which source is better at showing where a whistle ends? | **CREPE:** half as many false signals as the map |
| Can CREPE trace whistles below 5 kHz, which SAM-Whistle cannot see? | **Not yet known:** too few low whistles in this data |

**Main conclusion.** Most of SAM-Whistle's gaps are not caused by its neural network failing to detect the whistle. They come from the post-processing rules to convert its confidence map into lines. So SAM-CREPE should:
1. recover what those rules throw away, using the confidence map;
2. use CREPE as a backup to bridge places where the map is blank, and as a sign that a whistle has ended.

## 1. Background

### How SAM-Whistle works
It works in two stages.

1. **A neural network marks likely whistle.** It looks at a spectrogram of the sound between 5 and 50 kHz and gives every small patch a score from 0 to 1 for how likely it is to be part of a whistle. We call this the **confidence map**.
2. **Fixed rules draw the lines.** In each moment of time, places scoring at least 0.5 are joined into lines, following these rules:
   - a line may not jump more than 1 kHz in a millisecond;
   - it may bridge a silence of up to 50 ms;
   - where two lines cross, they are cut into separate pieces;
   - any piece shorter than 150 ms is thrown away.

Because the spectrogram starts at 5 kHz, SAM-Whistle cannot see anything lower.

### How CREPE works
CREPE is a pitch tracker originally built for human voices and music. The version used here was retrained on bottlenose dolphin whistles by Best et al. In each moment (every 2 ms) it scores 360 possible pitches, from 0.6 to 40 kHz, for how likely each one is to be the main pitch. It was trained on recordings with one pitch at a time, so it may give all its attention to a single sound even when several are present.

### Why the two scores cannot simply be compared
Both tools give scores from 0 to 1, but the scores mean different things:
- SAM-Whistle asks "is this part of a whistle?";
- CREPE asks "is this the main pitch?".

A score of 0.5 from one is not equal to 0.5 from the other. So every test below compares each tool **only with itself**: whether its score for the whistle stands out from its own scores for other sounds at the same moment.

## 2. Data

- **Recording:** T08_1.WAV (sars).
- **Whistles:** 33 selected by the team, covering the kinds of whistle that cause tracing problems: clicks
  overlapping the whistle, harmonics, faint starts and ends, broken traces.
- **Reference:** each whistle traced by hand by two analysts (31 whistles) or one (2), following the team's
  tracing protocol.
- **Tool output:** for a 3 second window around each whistle, SAM-Whistle's confidence map and traced lines,
  and CREPE's scores. All times were lined up to the same clock (seconds into the recording).

## 3. Checks before the main test

**The saved confidence maps are genuine.** The maps were produced on Google Colab. We reran SAM-Whistle's own line-drawing rules on them on a laptop, and got exactly the same lines SAM-Whistle produced originally for all 33 whistles.

**The analysts' traces were turned into a usable reference.**
- **Joining the analysts' points.** Their points are about 5 ms apart. We joined them with straight lines, which predicted the frequency between points better than smooth curves did (typical error 26 Hz). Curves did worse because the analysts' frequencies all fall on fixed 94 Hz steps, the steps of the spectrogram they traced on, and curves follow those steps too closely.
- **No lines across gaps.** Lines were not drawn across gaps longer than 20 ms, matching the protocol's rule that a silence of 20 ms or more ends a whistle.
- **Two analysts become a band.** The two analysts usually differ by about 94 Hz (one step). Where both traced a whistle, the reference is the band between their two lines.
- **Uncertain points marked.** Places where the analysts differ by more than 500 Hz, or where straight lines fit poorly, were marked so they could be left out.
- **Kept out of the method.** The analysts' traces are used only to score the tools. They are kept in separate code that SAM-CREPE will never use, so it cannot be tuned to the answers by accident.

## 4. What was tested

### The situations SAM-CREPE faces
Each 2 ms moment was sorted into a group:

| Group | Situation | Moments |
|---|---|---|
| **Covered** | SAM-Whistle traced the whistle here | 5,890 |
| **Gap** | Analysts traced the whistle, SAM-Whistle missed it for at least 10 ms. **This is what SAM-CREPE must fill.** | 1,734 |
| **Below 5 kHz** | As a gap, but below SAM-Whistle's range | 14 |
| **Hole** | As a gap, but for less than 10 ms: a tiny skip inside a SAM-Whistle line. Kept apart so these skips are not counted as gaps; not reported in the results. | 416 |
| **Just after the end** | Up to 30 ms beyond where the analysts say the whistle starts or ends, at the frequency it was heading towards. **A strong score here is a false signal.** | 926 |

Short dropouts under 10 ms were counted separately; they behave like covered moments.

### The measures
For each moment and each tool:
- **Whistle score:** the tool's highest score within 150 Hz of the analysts' line.
- **Background:** the tool's scores for other frequencies at the same moment, leaving out the whistle's harmonics.
- **How often the whistle stands out:** the share of background frequencies the whistle beats, averaged over moments. 50% means no better than chance, 100% means the whistle always stands out.
- **Detection rate:** how often the whistle score passes the tool's usual cut-off (0.5 for SAM-Whistle, 0.1 for CREPE). Just after the end, the same figure is a **false signal rate**, so lower is better there.
- **When the tool's top choice is elsewhere:** the same figures, but only for moments when the frequency the tool scores highest is more than 350 Hz from the analysts' whistle, meaning the tool is mainly responding to some other sound, such as a steady 19.4 kHz tone. This shows whether a tool still notices a whistle that is not its first choice.

## 5. Results

### Main results (all 33 whistles)

| Situation | Map: whistle stands out | Map: detected | CREPE: whistle stands out | CREPE: detected |
|---|---|---|---|---|
| Covered | 100% | 100% | 95% | 70% |
| **Gap** | **95%** | **67%** | 93% | 57% |
| Gap, tool's top choice elsewhere | 90% | 44% | 83% | **14%** |
| Below 5 kHz | cannot see | 0 | 100% | 6 of 14 |
| **Just after the end** (lower is better) | | **21%** | | **11%** |
| first 10 ms after the end | | 33% | | 20% |
| 20 to 30 ms after the end | | 8% | | 5% |

Leaving out the uncertain moments changed these figures by only a few percentage points.

**Check on the gaps.** About 20% of "gap" moments (355 of 1,734) are not true gaps: SAM-Whistle did trace the whistle there, but between 350 Hz and 1 kHz away from the analysts' line, which is outside the matching tolerance. Counting only true gaps (no SAM-Whistle line within 1 kHz) gives the same picture:
- the map still shows the whistle in 66% of moments;
- where it doesn't, CREPE covers 25%.

**Example.** `results/g2_example_sel026.png` shows selection 26:
- both tools' scores over the whole whistle, with the analysts' traces and SAM-Whistle's lines on top;
- what each tool outputs at two single moments.

### Does CREPE cover what the map misses?
In the gaps, the confidence map is below its cut-off in a third of moments (578 of 1,734). CREPE's coverage of those moments depends on its cut-off:

| CREPE cut-off | Map's missed moments CREPE covers | False signals after whistle ends |
|---|---|---|
| 0.01 | 57% | 19% |
| 0.05 | 38% | 13% |
| **0.1 (usual)** | **26%** | **11%** |
| 0.3 | 11% | 6% |

### How the two tools score
- **The confidence map is close to all or nothing.** Almost everything is either near 0 or near 1. Lowering its cut-off from 0.5 to 0.01 only raises gap coverage from 67% to 75%, and its false signals after whistle ends are also at full strength. Changing the cut-off therefore cannot fix them.
- **CREPE's scores are graded,** so its cut-off trades coverage against false signals smoothly (table above).

## 6. What this means

1. **The confidence map should be the main evidence.** It picks out the whistle better than CREPE in every situation.
2. **Most gaps come from SAM-Whistle's line-drawing rules, not its network.** In two thirds of the gaps the network still marked the whistle. The likely causes are the rules that:
   - throw away pieces shorter than 150 ms;
   - cut lines where whistles or harmonics cross.

   SAM-CREPE's biggest job is to recover these pieces and join them.
3. **CREPE only "hears" one sound at a time.** When it is locked onto another sound, its score for the whistle is no higher than background noise. Only its top choice is useful, and only when it falls near where the whistle is expected.
4. **CREPE is a useful backup in gaps.** Where the map is blank, CREPE covers about a quarter of the moments. That is about 150 moments, or 9% of all gap moments.
5. **CREPE is better at showing where a whistle ends.** After the analysts' end points, the map still signals a whistle twice as often as CREPE. Part of this is real: the map looks at 8 ms of sound at a time, so it still contains the whistle for a few milliseconds after it stops. CREPE looks at 3.2 ms. Part may be analysts stopping their trace before the sound fully fades. Either way, SAM-CREPE should not rely on the map alone to decide when to stop extending a whistle.
6. **Whistles below 5 kHz remain untested.** Only one whistle in this set dips below 5 kHz, for a few moments. Testing this needs more low whistles.

### Plan for SAM-CREPE

| Task | Evidence to use |
|---|---|
| Recover missing pieces | Rerun SAM-Whistle's line drawing on the confidence map, keeping short pieces |
| Join pieces across a gap | The confidence map; where it is blank, CREPE's top choice if it is near the expected path |
| Extend starts and ends | Follow the map; stop when CREPE's top choice moves away, after 20 ms with no support, or at a set maximum length |
| Below 5 kHz | CREPE's top choice only, marked as unchecked |

## 7. Limitations

- **The same 33 whistles will be used to judge SAM-CREPE.** These results should guide its design. Exact cut-off values should be set on other whistles before reporting how well it works.
- **The reference is human.** Analysts differ by about one spectrogram step (94 Hz), more on some whistles.
- **Only the target whistle was traced.** Another dolphin whistling at the same moment counts as background, which can only make the tools look slightly worse than they are.
- **"Just after the end" is an estimate.** The frequency the whistle was heading towards is a straight-line guess, so it is only used for 30 ms.
- **Small sample.** 33 whistles from one recording, with almost nothing below 5 kHz.
- **CREPE's usual cut-off of 0.1 is a convention,** not a tested best value.

## 8. Files and how to rerun

From the repository folder: `SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\4-gap-evidence\check_evidence.py --all`

| File | Contains |
|---|---|
| `SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/T08_1_sel_NNN/` | Each whistle's audio, tool outputs and analyst traces |
| `check_evidence.py` | This analysis |
| `plot_evidence_example.py` | The example figure |
| `SAM-CREPE/experiments/common/model_outputs.py` | Reads the tools' outputs (no analyst data) |
| `SAM-CREPE/experiments/common/analyst_reference.py` | Reads the analysts' traces (used only for scoring) |
| `results/g2_evidence_check.csv` | All figures in the main results table |
| `SAM-CREPE/experiments/3-graph-search-rerun/check_graph_search.py` | The check that the saved confidence maps are genuine |

The CREPE coverage figures at cut-offs other than 0.1, and the map cut-off comparison, come from an extra check using the same code and are not in the CSV.

**Versions:** SAM-Whistle (github.com/xixinzhang/sam_whistle, version 8b48829); CREPE through torchcrepe 0.0.22 with the bottlenose model of Best et al. (github.com/tamrachan/bioacoustic_F0_estimation).

## References

- Best, P. et al. Bottlenose dolphin pitch tracking model (bioacoustic_F0_estimation). Full reference to be
  added.
- Kim, J. W., Salamon, J., Li, P. and Bello, J. P. (2018). CREPE: A Convolutional Representation for Pitch
  Estimation. ICASSP.
- Roch, M. A. et al. (2011). Automated extraction of odontocete whistle contours. Journal of the Acoustical
  Society of America 130(4), 2212 to 2223.
- Zhang, X. et al. (2025). SAM-Whistle. Full reference to be added.
