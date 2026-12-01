# Manual, CREPE and SAM-Whistle Contours of sars Dolphin Whistles: A Comparison on 33 Test Samples

## Abstract

We compare three ways of tracing the frequency contour of bottlenose dolphin whistles in the sars recording T08_1: manual tracing by three analysts in PAMGuard ROCCA, the CREPE pitch tracker trained on bottlenose dolphin calls (Best et al. 2025), and the SAM-Whistle detector (Zhang et al. 2025). The 33 whistles were chosen by the team as examples of CREPE behaviours. On the 31 whistles traced by two analysts, a second analyst reproduces a median of 95% of the first analyst's contour, CREPE 94% and SAM-Whistle 90%. Analysts agree closely on when whistles start (median difference 5 ms) but sometimes disagree about where they end. SAM-Whistle's main losses are the starts of whistles and gaps at fast frequency sweeps; CREPE's main error is drifting onto a constant tone near 19.4 kHz.

## 1. Introduction

A whistle contour is the whistle's frequency over time. Contours are traced by hand in tools such as PAMGuard ROCCA, which is time-consuming. This folder puts the manual contours, CREPE's output and SAM-Whistle's output for the same whistles side by side, so that the variance of automated methods can be judged against how much analysts themselves differ.

## 2. Data

### 2.1 Recording and samples

All audio comes from T08_1.WAV (96 kHz sampling rate, 24-bit, mono, 50.8 minutes). The team biologist selected 35 short clips as examples of different CREPE behaviours and sorted them into 7 categories. Selections 5 and 17 appear in two categories each, so there are 33 different whistles. For this comparison, a 3 second window was cut from T08_1.WAV around each clip.

The category descriptions below are my reading of the category names and images, confirmed by the team biologist.

| Category | Samples | Description |
|---|---|---|
| Complete Trace | 11 | CREPE traces the whole whistle (reference cases) |
| Broadband Click Trace | 7 | CREPE's track is disrupted by broadband echolocation clicks |
| Cut-off Trace | 5 | CREPE's track stops before the whistle ends |
| Contour Fragmentation | 4 | CREPE's track breaks into separate pieces |
| Vague Beginnings and Ends | 4 | CREPE is unclear where the whistle starts and ends |
| Harmonic Pickup | 3 | CREPE follows a harmonic instead of the fundamental |
| Random Point Placement | 1 | CREPE places scattered points off the whistle |

The selection numbers in each category are listed below. Each sample's files are in the folder named after its category, and the file names contain the selection number (for example `cb_sel_19_...` for selection 19).

| Category | Selections |
|---|---|
| Complete Trace | 5, 6, 7, 8, 9, 10, 12, 17, 19, 32, 53 |
| Broadband Click Trace | 11, 25, 26, 42, 44, 68, 82 |
| Cut-off Trace | 15, 17, 51, 56, 63 |
| Contour Fragmentation | 1, 2, 37, 40 |
| Vague Beginnings and Ends | 16, 28, 33, 74 |
| Harmonic Pickup | 5, 23, 65 |
| Random Point Placement | 13 |

### 2.2 Manual contours

Three analysts (Alex, Andrew, Jackie) traced whistles in PAMGuard ROCCA. ROCCA records the peak (loudest) frequency of the whistle in each time slice, in steps of about 5.3 ms in time and 93.75 Hz in frequency. Each analyst traced on their own clip of the whistle. Of the 33 whistles, 31 were traced by two analysts (25 by Alex and Andrew, 6 by Alex and Jackie); selections 33 and 40 were traced by Alex only.

## 3. Methods

### 3.1 Automatic trackers

**CREPE.** CREPE is a neural network that estimates the pitch (fundamental frequency, F0) of a sound. The team ran the bottlenose dolphin model from Best et al. (2025), with the audio slowed down 20 times so that whistles fall within CREPE's frequency range, giving one estimate every 2 ms.

*CREPE confidence.* For each 2 ms frame, CREPE scores a set of candidate pitches, reports the pitch with the highest score (even if the final pitch is a combination of pitches), and reports that score (0 to 1) as its confidence (Kim et al. 2018; Best et al. 2025 use it to decide whether a frame contains a pitched call). A high confidence means the network found a clear pitched sound at that frequency; a value near 0 means it found no clear pitch (silence, noise or clicks). The team keeps frames with confidence above 0.1. Throughout this document, "CREPE points" means frames with confidence above 0.1.

**SAM-Whistle.** SAM-Whistle (Zhang et al. 2025) is an image-segmentation network adapted to spectrograms. It was run with the authors' published weights and settings on Google Colab. Because the model was trained on 192 kHz recordings (DCLDE 2011), the windows were resampled from 96 kHz to 192 kHz; the model analyses 5 to 50 kHz.

*SAM-Whistle confidence.* For every pixel of the spectrogram (one 2 ms time step by one 125 Hz frequency bin), the network outputs a number from 0 to 1, described by its authors as the probability that the pixel contains whistle energy. It is a score learned from annotated whistles; the paper does not test how closely it matches true probabilities, so 0.5 is best read as "more likely whistle than not" according to the model. Pixels with confidence above 0.5 are kept.

*Graph search.* The kept pixels are joined into whistle contours by a rule-based tracker from the silbido software (Roch et al. 2011), called graph search. It links points from one time step to the next along a predicted path, can bridge gaps of up to 50 ms, and discards contours shorter than 150 ms.

### 3.2 Placing the manual contours in time

ROCCA stores contour times on PAMGuard's clock (the date the clip was processed), not as times in the recording. Each contour was therefore placed in two steps. First, the analyst's clip was found in T08_1.WAV by matching the audio sample by sample; every clip matched exactly. Second, the contour was slid in 1 ms steps within its clip to the position where it lies on the most sound energy in the spectrogram.

The *alignment margin* is how much more energy (in decibels) the chosen position has than the best position at least 20 ms away. It ranges from 3.4 to 27.3 dB. The three contours below 5 dB (selection 42 for Alex and Andrew, selection 68 for Alex) were checked by eye and lie on the whistle. Because positions are estimated, start and end times may be off by a few milliseconds.

### 3.3 Metrics

All metrics compare a *test track* (another analyst, CREPE or SAM-Whistle) with a *reference contour* (one analyst's contour). The reference is sampled every 5 ms; between ROCCA points its frequency is interpolated linearly.

- **Coverage.** The share of the reference samples at which the test track has a point within 6 ms in time and within 350 Hz in frequency. A coverage of 1.0 means the test track reproduces the whole contour; 0.5 means half of it. The 350 Hz tolerance is the matching tolerance used in SAM-Whistle's evaluation code and in the DeepWhistle paper. The 6 ms time tolerance allows for the different time steps of the trackers (2 to 5.3 ms).
- **Start difference** and **end difference** (two analysts A and B). How much later B's contour starts (or ends) than A's, in milliseconds; negative values mean earlier. Results report the *absolute* difference, which ignores the direction.
- **Mean frequency difference** (two analysts). For the time both contours run, the average absolute difference between their frequencies, in hertz.
- **Share within 350 Hz** (two analysts). For the time both contours run, the share of that time during which they are within 350 Hz of each other.
- **SAM-Whistle pieces.** The number of separate SAM-Whistle contours that follow the reference whistle (a SAM-Whistle contour counts if at least half of its points within the whistle's time span are within 350 Hz of the reference). One piece means the whistle was traced in one go.
- **Gap.** The time between the end of one SAM-Whistle piece and the start of the next on the same whistle.
- **Missed start** and **missed end.** The time from the start of the reference contour to the start of the first SAM-Whistle piece, and from the end of the last piece to the end of the reference contour.
- **Frequency deviation.** Where SAM-Whistle matches the reference, the average absolute difference between their frequencies, in hertz.
- **Extra detections.** SAM-Whistle contours during the whistle that do not follow it. These are labelled *harmonic* if their frequency is within 8% of 2, 3 or 0.5 times the reference frequency; *near-constant tone* if their frequency changes by less than 1 kHz over more than 100 ms; and *other* otherwise.
- **CREPE points on, at a harmonic of, or off the whistle.** Of the CREPE points during the whistle, the share within 350 Hz of the reference; the share at about twice or half its frequency (ratio between 1.9 and 2.1, or between 0.45 and 0.55); and the remaining share.

### 3.4 Summary statistics

- **Median:** the middle value; half of the whistles have a smaller value and half a larger one. It is not affected by a few extreme cases.
- **Mean:** the average. A few very low or very high values can pull it away from the median.
- **90th percentile:** 90% of the whistles have this value or less. For example, a 90th percentile start difference of 11 ms means that for 90% of the whistles, the two analysts' start times are 11 ms apart or less.
- **Maximum:** the largest value in the set.

## 4. Results

### 4.1 Agreement between analysts

Computed on the 31 whistles traced by two analysts.

| Measure | Median | 90th percentile | Maximum |
|---|---|---|---|
| Absolute start difference | 5 ms | 11 ms | 26 ms |
| Absolute end difference | 6 ms | 192 ms | 630 ms |
| Mean frequency difference | 146 Hz | | 311 Hz (smallest: 67 Hz) |
| Share within 350 Hz | 0.92 | | |

For half of the whistles, the two analysts start within 5 ms of each other, and for 90% of them within 11 ms; the worst case is 26 ms. Ends agree just as closely for most whistles (median 6 ms), but in 4 whistles the end differs by more than 100 ms:

- Selections 23 and 25: one analyst stopped at a sharp turn in the whistle, the other continued.
- Selection 17: one analyst traced two consecutive whistles as one contour.
- Selection 82: one analyst stopped while the whistle visibly continues.

So analysts agree on when a whistle starts and on its frequency, and disagree mainly about where it ends.

### 4.2 Coverage compared with a second analyst

Each method is measured against each analyst's contour: 62 comparisons on the 31 double-traced whistles.

| Test track | Median coverage | Mean coverage |
|---|---|---|
| Second analyst | 0.95 | 0.92 |
| CREPE | 0.94 | 0.87 |
| SAM-Whistle | 0.90 | 0.80 |

The second analyst gives a practical ceiling: an automatic method cannot be expected to agree with one analyst more than another analyst does. The means are lower than the medians because of a few whistles with low coverage: for the second analyst, mainly the four end disagreements above; for SAM-Whistle, also the two whistles it missed entirely (coverage 0, section 4.3). SAM-Whistle's median frequency deviation from the analysts is 126 Hz, within the range of the analysts' mean frequency differences from each other (67 to 311 Hz).

### 4.3 Failure patterns

Measured against Alex's contours, the only analyst who traced all 33 whistles.

**SAM-Whistle** found 31 of the 33 whistles. It missed selection 19 (it traced the harmonic, at about twice the frequency, instead) and selection 74 (91 ms long, shorter than graph search's 150 ms minimum). Of the 31 whistles it found:

- 10 have a missed start of more than 30 ms (31 to 114 ms). 4 of these starts are at 5 to 7 kHz, just above the bottom of SAM-Whistle's 5 to 50 kHz band; the others are at 7 to 11 kHz.
- 4 are split into pieces, with 6 gaps of 46 to 138 ms, all longer than graph search's 50 ms limit. In 5 of the 6 gaps the whistle sweeps faster than its own average.
- During the target whistles SAM-Whistle also produced 61 extra detections: 45 harmonics, 15 near-constant tones (near 20 kHz and 27.5 kHz) and 1 other.

**CREPE** has points on all 33 whistles. In 11 whistles, more than 20% of its points during the whistle are off the whistle, often on a constant tone near 19.4 kHz that is present in parts of the recording.

## 5. Limitations

- The sample is small (33 whistles) and comes from one recording. The whistles were chosen as examples of CREPE behaviours, not at random, so the rates above may not hold for whistles in general.
- The manual contours are ROCCA traces of the loudest frequency (93.75 Hz steps), not free-hand drawings.
- Contour positions in time are estimated (section 3.2).
- SAM-Whistle was trained on different recordings (DCLDE 2011, 192 kHz). This audio is 96 kHz, so after resampling it contains nothing above 48 kHz.
- CREPE was run on the short clips, not on the full recording.

## 6. Files in This Folder

### 6.1 Per-sample files (in each category folder)

| File | Contents |
|---|---|
| `<name>_compare.png` | All tracks on one spectrogram of the 3 s window (legend in 6.2) |
| `<name>_panels.png` | The same tracks in separate panels (layout in 6.3) |
| `<name>_3s.wav` | The 3 s window of audio (96 kHz, mono) |
| `<name>_analyst_<analyst>.csv` | One analyst's contour, in window time: `time_s`, `freq_hz` |
| `<name>_crepe.csv` | The team's CREPE output, in window time: `time`, `f0`, `confidence` |
| `<name>_crepe_original.png` | The team's original CREPE plot of the short clip (clip time, not window time) |
| `<name>_sam.csv` | SAM-Whistle's contours, in window time: `whistle` (contour number), `time_s`, `freq_hz` |
| `<name>_sam_raw.png` | SAM-Whistle's own image: the spectrogram it analysed |
| `<name>_sam_pred_conf.png` | SAM-Whistle's own image: pixels with whistle confidence above 0.5 |
| `<name>_sam_pred_tonal.png` | SAM-Whistle's own image: contours traced by graph search, one colour each |

SAM-Whistle's own images show its 3.006 s analysis window, which starts 3 ms earlier than the 3 s window used everywhere else.

### 6.2 Reading `<name>_compare.png`

The title gives the category in large type, its description, the selection number, the analysts who traced the whistle, and the coverage of the first analyst's contour by SAM-Whistle, CREPE and the second analyst.

| Mark | Meaning |
|---|---|
| Blue long dashes | Alex's contour |
| Purple short dashes | Andrew's contour |
| Pink dash-dot line | Jackie's contour |
| Green dots | CREPE points (confidence above 0.1) |
| Orange lines | SAM-Whistle contours; small vertical ticks mark where each piece starts and ends |
| Shaded band | Time span of the target whistle (first analyst's contour) |
| Dotted line at 5 kHz | Bottom of SAM-Whistle's analysis band |

The window also contains other whistles. SAM-Whistle traces those too; only the shaded whistle is the sample.

### 6.3 Layout of `<name>_panels.png`

- **Row 1, Manual Contours by Analysts:** one panel per analyst, each showing that analyst's contour.
- **Row 2, SAM-Whistle:** the spectrogram it analysed; the pixels with whistle confidence above 0.5; and the whistle contours traced by graph search from those pixels, one colour per contour.
- **Row 3, CREPE Pitch Track:** CREPE points (confidence above 0.1) on the 3 s window. These are the same values as in the team's original CREPE plot, shown on the longer window.

### 6.4 `summary.csv`: one row per sample and reference analyst

| Column | Meaning |
|---|---|
| `category`, `selection` | Sample category and Raven selection number |
| `analyst`, `n_analysts` | The reference analyst for this row, and how many analysts traced the whistle |
| `analyst_clip_start_in_T08_1_s` | Where the analyst's clip starts in T08_1.WAV (seconds) |
| `analyst_clip_match_r` | Match between the clip and T08_1.WAV (1.0 means identical) |
| `align_margin_db` | Alignment margin (section 3.2) |
| `ref_start_s`, `ref_dur_s` | Start (window time) and length of the reference contour |
| `ref_fmin_hz`, `ref_fmax_hz` | Lowest and highest frequency of the reference contour |
| `ref_frac_below_5khz` | Share of the reference contour below 5 kHz |
| `sam_point_coverage` | SAM-Whistle coverage (section 3.3) |
| `sam_pieces` | SAM-Whistle pieces |
| `sam_coverage` | Share of the reference contour's time span inside SAM-Whistle pieces (ignores frequency inside the span) |
| `sam_dev_hz` | SAM-Whistle frequency deviation |
| `sam_gaps_ms` | Gap lengths, in milliseconds |
| `sam_missed_start_ms`, `sam_missed_end_ms` | Missed start and missed end |
| `sam_other_detections` | Number of extra detections |
| `sam_extra_harmonic`, `sam_extra_tone`, `sam_extra_other` | Extra detections labelled harmonic, near-constant tone and other (section 3.3) |
| `crepe_point_coverage` | CREPE coverage |
| `crepe_frames` | Number of CREPE points during the whistle |
| `crepe_on_frac`, `crepe_harmonic_frac`, `crepe_off_frac` | Share of CREPE points on, at a harmonic of, and off the whistle |
| `other_analyst`, `other_analyst_point_coverage` | The second analyst and their coverage of the reference |

### 6.5 `analyst_agreement.csv`: one row per whistle traced by two analysts

| Column | Meaning |
|---|---|
| `analyst_a`, `analyst_b` | The two analysts |
| `start_diff_ms`, `end_diff_ms` | Start and end difference (B minus A) |
| `dur_a_s`, `dur_b_s` | Length of each contour, in seconds |
| `overlap_s` | How long both contours run at the same time |
| `mean_freq_diff_hz` | Mean frequency difference |
| `frac_within_350hz` | Share within 350 Hz |
| `b_covers_a`, `a_covers_b` | Coverage of each contour by the other |

## 7. Reproducing This Folder

The folder was made with three Python scripts in the project repository (numpy, scipy, matplotlib):

1. `SAM-CREPE/experiments/data_prep/make_3s_samples.py` finds each sample clip in T08_1.WAV and cuts a 3s window around it.
2. `SAM-CREPE/experiments/data_prep/make_sam_input.py` prepares the windows for SAM-Whistle (resampled to 192 kHz); SAM-Whistle was then run on Google Colab.
3. `SAM-CREPE/experiments/evaluation/make_comparison.py` places the manual contours, puts all tracks in window time, draws the images and writes `summary.csv` and `analyst_agreement.csv`. Re-running it rebuilds everything in this folder except this README.

## References

- Best, P. et al. (2025). Bioacoustic fundamental frequency estimation: a cross-species dataset and deep learning baseline. *Bioacoustics* 34(4), 419-446.
- Kim, J. W., Salamon, J., Li, P. and Bello, J. P. (2018). CREPE: a convolutional representation for pitch estimation. *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*.
- Li, P. et al. (2020). Learning deep models from synthetic data for extracting dolphin whistle contours (DeepWhistle). *Proceedings of the International Joint Conference on Neural Networks*.
- Roch, M. A. et al. (2011). Automated extraction of odontocete whistle contours. *Journal of the Acoustical Society of America* 130(4), 2212-2223.
- Zhang, X., Liu, X., Alksne, M. N. and Roch, M. A. (2025). Automating time x frequency annotations of delphinid whistles by adapting a foundational transformer neural network. *Scientific Reports* 15, 37809.
