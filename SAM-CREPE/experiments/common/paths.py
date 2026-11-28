"""Every data and results location used by the experiments and data preparation, in one place. Scripts import from here.

    SAM-CREPE/experiments/data/raw/            the team's original files, never modified
    SAM-CREPE/experiments/data/derived/        files our scripts make from data/raw (rebuild with the scripts named below)
    SAM-CREPE/experiments/data/model_outputs/  model runs (Colab, predict.py) that the experiments read
    SAM-CREPE/experiments/<number>-<name>/results/   each experiment's own outputs

The method (the files at the top of SAM-CREPE/) has its own locations in SAM-CREPE/helpers/paths.py and never imports this file.
"""
from pathlib import Path

SAM_CREPE = Path(__file__).resolve().parents[2]        # this file is SAM-CREPE/experiments/common/paths.py
ROOT = SAM_CREPE.parent                                # the repository root
EXPERIMENTS = SAM_CREPE / "experiments"
DATA = EXPERIMENTS / "data"                            # not in git

# --- data/raw: the VIP team's sars recording T08_1 ---
RAW = DATA / "raw" / "sars_T08_1"
RECORDING = RAW / "T08_1.WAV"                          # 96 kHz mono, 50.8 min
SELECTIONS = RAW / "MasterT08_1.selections.txt"        # Raven table, 335 selections
MANUAL_CONTOURS = RAW / "manual_contours"              # <analyst>/<clip>.wav + ROCCA contour .csv
TEST_SAMPLES = RAW / "test_whistle_samples"            # 35 clips by CREPE failure category

# --- data/derived: made by our scripts ---
DERIVED = DATA / "derived" / "sars"
WINDOWS_3S = DERIVED / "windows_3s"                    # make_3s_samples.py: <category>/<name>_3s.wav, index.csv
SAM_INPUT = DERIVED / "sam_input_sars"                 # make_sam_input.py: sars/audio, meta.json, samples.csv
SAM_INPUT_INDEX = SAM_INPUT / "sars" / "samples.csv"
UNSELECTED_CONTOURS = DERIVED / "unselected_manual_contours"  # make_heldout_contours.py: analyst clips outside the 33, by selection
UNSELECTED_CREPE = DERIVED / "unselected_crepe"               # make_heldout_contours.py: the same clips in one flat folder, for predict.py
DCLDE_DATA = DATA / "dclde"                                   # plot_detections.py downloads audio/ and anno/ here

# --- data/model_outputs: model runs the experiments read ---
MODEL_OUTPUTS = DATA / "model_outputs"
SAM_SARS = MODEL_OUTPUTS / "sam_whistle" / "sars"              # Colab: T08_1_sel_NNN_sam_whistle_dt.bin, outputs_sars/
CONF_MAPS_SARS = MODEL_OUTPUTS / "conf_maps" / "sars"          # Colab: T08_1_sel_NNN_conf.npz
CONF_MAPS_DCLDE = MODEL_OUTPUTS / "conf_maps" / "dclde"        # Colab (not run yet)
CREPE_ACT_SARS = MODEL_OUTPUTS / "crepe_activations" / "sars"  # predict.py --save_activations: <category>/<name>_act.npz
TEST_INPUTS_SARS = MODEL_OUTPUTS / "test_inputs" / "sars"      # make_test_inputs.py: one folder per selection, with the analysts

# --- each experiment's results (SAM-CREPE/experiments/<number>-<name>/results/) ---
SAM_DCLDE = EXPERIMENTS / "1-sam-whistle-reproduction" / "results" / "dclde"      # Colab: eval/, outputs/*_dt.bin
COMPARISON_SARS = EXPERIMENTS / "2-sam-vs-crepe" / "results" / "sars"             # make_comparison.py
GRAPH_SEARCH_RERUN = EXPERIMENTS / "3-graph-search-rerun" / "results"             # check_graph_search.py: g1 CSV
GAP_EVIDENCE = EXPERIMENTS / "4-gap-evidence" / "results"                         # check_evidence.py, plot_evidence_example.py
BASELINES_SARS = EXPERIMENTS / "5-relaxed-graph-search" / "results" / "baselines" / "sars"   # check_graph_search.py: minlen<M>_maxgap<G>/
SAM_INPUT_ZIP = EXPERIMENTS / "1-sam-whistle-reproduction" / "sam_input_sars.zip"  # make_sam_input.py: SAM_INPUT zipped (sars/...), for the Colab notebook
SAM_WHISTLE_CODE = SAM_CREPE / "external" / "SAM-Whistle"                             # the unmodified copy of SAM-Whistle

# --- the method's copies of the development set (made by data_prep/make_dev_inputs.py from TEST_INPUTS_SARS) ---
DEV_INPUTS = SAM_CREPE / "inputs"          # model outputs only, never the analysts' traces
DEV_REFERENCES = SAM_CREPE / "references"  # the analysts' traces, read only by SAM-CREPE's figures.py