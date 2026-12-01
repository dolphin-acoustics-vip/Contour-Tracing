# Experiment 1: SAM-Whistle reproduction on DCLDE 2011

This experiment was a baseline check run on Colab ~21 October 2026 to ensure I could reproduce SAM-Whistle's output based on the code in its repository. It shows that SAM-Whistle runs as published before any of it is changed.

**Question:** Does SAM-Whistle (Zhang et al. 2025), run with the authors' published model and settings, reproduce the paper's results on the paper's own test set?

**Why:** Baseline reproduction serves as a validation step for the experimental environment. As all subsequent experiments depend on SAM-Whistle's output, this establishes that the original implementation is operating correctly before any modifications are introduced.

**Method:**

- Data: the DCLDE 2011 test set used by the paper (6 recordings of common and bottlenose dolphins, the 2011 annotations; 862 whistles meet the evaluation criteria in my run).
- SAM-Whistle was run on Google Colab (GPU) with the published weights, threshold 0.5, and scored with SAM-Whistle's own `eval_tonal.py`.
- Why a GPU: SAM-Whistle's network is a large vision transformer (the Segment Anything ViT-B encoder), which needs a graphics processor (GPU) to process spectrograms in reasonable time, and its released code is set to run only on an NVIDIA GPU (`device = 'cuda:0'` in `sam_whistle/config.py`). My laptop has no NVIDIA GPU so the network was run on Google Colab's free T4 GPU. Only this step needs the GPU: the graph search and everything after it can run on an ordinary CPU (experiment 3).
- Notebook: `01_reproduce_sam_whistle_dclde.ipynb`. `common/plot_detections.py` draws detections over the spectrogram for any DCLDE file.

**Result:**

| Metric | My run | Paper (best threshold) |
|---|---|---|
| Precision | 0.925 | 0.920 |
| Recall | 0.855 | 0.876 |
| F1 | 0.889 | 0.897 |
| Coverage of matched whistles | 0.90 | 0.89 |
| Fragmentation (detections per matched whistle) | 1.16 | 1.15 |
| Frequency deviation | 133 Hz | not reported |

The most fragmented recordings were `Qx-Tt-SCI0608-N1-060814-121518` (1.21) and `palmyra092007FS192-070924-205730` (1.19).

**Decision:** SAM-Whistle reproduces its published results, validating its output as a starting point. Sars was selected as the primary development dataset from the outset due to the availability of the team's analyst traces. The limited fragmentation on DCLDE (1.16 detections per whistle on average) further reinforced this choice.

**How to reproduce:** Open `01_reproduce_sam_whistle_dclde.ipynb` in Google Colab with a GPU and run cells 1a to 1f, then *Save results*. Colab cannot write to this folder: the notebook saves the scores and detections to your Google Drive (`MyDrive/vip-da/sam_whistle_dclde/`). The stored copies are in `results/dclde/` (`eval/` holds the scores, `outputs/` the detections), copied there from Drive by hand.
