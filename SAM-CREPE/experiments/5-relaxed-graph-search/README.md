# Experiment 5: relaxing the graph search settings

**Question:** Can fragmentation be fixed simply by changing the graph search's minimum contour length (`minlen`) and maximum bridged gap (`maxgap`), without any new evidence?

**Why:** This is the cheapest possible alternative to a new post-processing step and so, it is the baseline any new step must beat. If relaxing two settings fixed the problem, a new method would add nothing.

**Method:**

- The graph search (experiment 3) was run on all 33 saved maps for every combination of minlen 150, 100 and 50 ms and maxgap 50, 100 and 150 ms. The published setting is 150/50.
- Before any results were seen, 100/150 was declared the primary baseline: 100 ms is the tracing protocol's minimum whistle length, and 150 ms is longer than every gap seen in experiment 2 (46 to 138 ms).
- Each setting was scored with the measures in `../evaluation/README.md` and compared with the published setting per whistle: better, same or worse by a coverage change of more than 0.02, and a Wilcoxon signed-rank test on the coverage change.

**Result:**

| minlen / maxgap (ms) | Coverage | One piece | Mean pieces | Coverage vs published (better/same/worse, p) | Contours per window |
|---|---|---|---|---|---|
| 150 / 50 (published) | 0.85 | 76% | 1.26 | | 9.4 |
| 150 / 100 | 0.83 | 58% | 1.45 | 2 / 28 / 3 (0.67) | 10.3 |
| 150 / 150 | 0.83 | 52% | 1.44 | 5 / 15 / 13 (0.04) | 10.4 |
| 100 / 50 | 0.88 | 58% | 1.53 | 11 / 22 / 0 (0.003) | 15.3 |
| 100 / 100 | 0.87 | 39% | 1.68 | 11 / 21 / 1 (0.011) | 16.0 |
| 100 / 150 (declared baseline) | 0.83 | 42% | 1.59 | 8 / 16 / 9 (0.59) | 15.0 |
| 50 / 50 | 0.88 | 55% | 1.65 | 13 / 20 / 0 (0.001) | 26.6 |
| 50 / 100 | 0.88 | 36% | 1.86 | 13 / 19 / 1 (0.009) | 25.5 |
| 50 / 150 | 0.85 | 42% | 1.76 | 8 / 17 / 8 (0.67) | 23.3 |

Coverage is the median over whistles; the median coverage of the second analyst reaches 0.94.

- A shorter minimum length (maxgap 50) raises coverage from 0.85 to 0.88 with no whistle worse, the only gains that stay significant after correcting for eight comparisons (p = 0.003 and 0.001). But whistles in one piece fall from 76% to 55 to 58%, and contours per window rise from 9.4 to between 15 and 27: more of the whistle is found, as extra separate pieces, with more clutter elsewhere.
- A longer maximum gap lowers coverage at every minimum length (to 0.83 to 0.85), adds pieces, and makes contours run past the whistle's end by more than 20 ms in 12 whistles at 150 ms.
- Diagnosis: at the published settings about 30% of all graph points (13,619 of 45,660) lie on pieces shorter than 150 ms, produced by splitting where contours cross, and are thrown away. Lowering minlen keeps these pieces but does not reconnect them.

**Decision:** Fragmentation cannot be fixed by tuning the graph search. What is missing is a decision, based on evidence, about which fragments belong to the same whistle. The strongest settings-only alternative, 100/50 (run R1 in the ablation), is the bar SAM-CREPE must beat. SAM-CREPE starts from fragments at minlen 50 so short pieces can still be joined, and applies the protocol's 100 ms minimum only to finished whistles.

**How to reproduce:** From the repository root (needs a JDK for Java). Each run writes `results/baselines/sars/minlen<M>_maxgap<G>/`:

```powershell
# For Java environment
$env:JAVA_HOME = 'C:\Program Files\Java\jdk-23'
# Runs each combination
foreach ($m in 150, 100, 50) { foreach ($g in 50, 100, 150) { SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\3-graph-search-rerun\check_graph_search.py --minlen-ms $m --maxgap-ms $g } }
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\evaluation\evaluate_contours.py
```

The last command scores every setting against the published one and writes `results/baselines/sars/evaluation.csv`. The folder `minlen150_maxgap50/` is also experiment 3's output. Rerunning replaces the stored results.
