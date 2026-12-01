# Experiment 3: rerunning SAM-Whistle's graph search from saved confidence maps

Run ~5-11 November 2026 with experiments 4 and 5 on the 33 sars development whistles. This experiment verifies that applying SAM-Whistle's graph-search code locally to confidence maps exported from Google Colab reproduced SAM-Whistle's output exactly across all 33 whistles (310 contours, with every point matching).

**Question:** Can SAM-Whistle's contour-building stage (graph search) be run separately from its neural network, on locally saved confidence maps, with identical output?

**Why:** Although SAM-Whistle's neural network requires an NVIDIA GPU, its graph search can run locally. Reproducing the original output exactly from saved confidence maps verifies their equivalence to those used by SAM-Whistle, enabling subsequent experiments with modified settings and additional processing steps on a standard laptop.

**Method:**

- For each whistle, SAM-Whistle's own, unmodified graph search was run on the saved confidence map with the published settings (read by SAM-Whistle's own configuration code).
- Its contours were compared point by point with those SAM-Whistle wrote on Colab.
- A copy of SAM-Whistle's final contour-filtering loop was also checked against the original. It is identical except that it skips fragments of three points or fewer, on which the original raises an error when settings are relaxed.

**Result:** All 33 whistles matched exactly: the same number of contours (310 in total) and every point identical (maximum difference 0). The copied filtering loop also reproduces 33 of 33.

**Decision:** The saved maps successfully record SAM-Whistle's intermediate output so the graph search can be re-run and varied on a CPU (experiment 5) and SAM-CREPE can start from saved maps (method stage A).

**How to reproduce:** From the repository root, run the following (needs a JDK for Java):

```bash
# Set the Java environment
$env:JAVA_HOME = 'C:\Program Files\Java\jdk-23'
# Run the checking script
SAM-CREPE\.venv\Scripts\python SAM-CREPE\experiments\3-graph-search-rerun\check_graph_search.py
```

It writes `results/g1_graph_search_check.csv` (one row per whistle; `match` is True for all 33) and the contours to `../5-relaxed-graph-search/results/baselines/sars/minlen150_maxgap50/`, the published-settings row of experiment 5. It uses the trimmed copy of SAM-Whistle in `SAM-CREPE/external/SAM-Whistle/` (graph search only; it never loads annotations, so `utils/anno.py` is not needed). Rerunning replaces both outputs without asking.