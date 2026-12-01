"""Gather every model output and analyst trace for each sars test selection into one folder per selection
(test_inputs/sars/), the input of experiments 3 to 6.

Copies (does not move) files from data/derived and data/model_outputs (both in SAM-CREPE/experiments/data/) into
SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/T08_1_sel_NNN/:

    window_3s.wav          3 s window from T08_1.WAV, 96 kHz (the audio CREPE ran on)
    sam_input.wav          SAM-Whistle's 3.006 s window, 192 kHz (the audio SAM-Whistle ran on)
    conf_map.npz           SAM-Whistle confidence map: conf [freq x frame], freq_hz, time_s
    sam_detections.bin     SAM-Whistle's published-settings contours (silbido format)
    sam_detections.csv     the same contours in window_3s time: whistle, time_s, freq_hz
    crepe_act.npz          CREPE scores for all 360 bins: time, freq_hz, activation [frame x 360]
    crepe_f0.csv           CREPE top pick per frame (same run as crepe_act.npz)
    analyst_<who>.csv      each analyst's contour, aligned, in window_3s time: time_s, freq_hz
    sample.json            selection, categories, analysts, and how to put every file on T08_1's clock

and SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/index.csv with one row per selection. Rerun after regenerating any input.
Then rerun make_dev_inputs.py, which copies the result into SAM-CREPE/inputs/ and SAM-CREPE/references/.

Time bases (seconds; add the offset in sample.json["to_T08_1_s"] to get the time in T08_1.WAV of the
centre of the audio a frame describes):
    window_3s.wav, crepe_*, analyst_*      from the start of window_3s.wav; CREPE frames are labelled by
                                           their centre (torchcrepe pads), analyst contours were fitted
                                           to a centred spectrogram
    sam_input.wav, conf_map, sam_detections.bin
                                           from the start of sam_input.wav; SAM-Whistle labels frames by
                                           their START (--spect_cfg.no_center, 8 ms frames), so +0.004 s
    sam_detections.csv                     window_3s time but still start-labelled, so +0.004 s

Requires: only the Python standard library.
Run:  SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/data_prep/make_test_inputs.py
"""
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
from common.paths import (COMPARISON_SARS, CONF_MAPS_SARS, CREPE_ACT_SARS, ROOT, SAM_INPUT, SAM_INPUT_INDEX,  # noqa: E402
                   SAM_SARS, TEST_INPUTS_SARS as OUT, WINDOWS_3S)

SAM_FRAME_CENTRE_S = 0.004   # half of SAM-Whistle's 8 ms frame (frames labelled by their start)

def main():
    # the 3 s windows (make_3s_samples.py), grouped by selection: a selection in two categories has two rows
    by_sel = defaultdict(list)
    for r in csv.DictReader(open(WINDOWS_3S / "index.csv", newline="")):
        by_sel[int(r["selection"])].append(r)
    # SAM-Whistle's windows (make_sam_input.py): one row per selection, with where it starts in T08_1.WAV
    sam_rows = {int(r["selection"]): r for r in csv.DictReader(open(SAM_INPUT_INDEX, newline=""))}

    # clear only what this script makes (the selection folders and index.csv), never anything else in OUT
    for old in OUT.glob("T08_1_sel_*"):
        shutil.rmtree(old)
    (OUT / "index.csv").unlink(missing_ok=True)
    index, missing = [], [] # rows of index.csv; source files that were not found
    for sel in sorted(by_sel):
        rows = by_sel[sel]
        r = rows[0]   # selections 5 and 17 are in two categories; same window, so either copy will do
        assert all(x["window_start_s"] == r["window_start_s"] for x in rows), f"sel {sel}: windows differ"
        # name: the test clip's original name (e.g. cb_sel_01_T08_1_T08_1_Sars), used by the CREPE and comparison files
        cat, name = r["category"], r["file"].replace("_3s.wav", "")
        stem = f"T08_1_sel_{sel:03d}" # the name SAM-Whistle's files and the new folder use
        dest = OUT / stem
        dest.mkdir(parents=True)

        # name in the new folder: where it is copied from
        sources = {
            "window_3s.wav": WINDOWS_3S / cat / r["file"],
            "sam_input.wav": SAM_INPUT / "sars" / "audio" / f"{stem}.wav",
            "conf_map.npz": CONF_MAPS_SARS / f"{stem}_conf.npz",
            "sam_detections.bin": SAM_SARS / f"{stem}_sam_whistle_dt.bin",
            "sam_detections.csv": COMPARISON_SARS / cat / f"{name}_sam.csv",
            "crepe_act.npz": CREPE_ACT_SARS / cat / f"{name}_3s_act.npz",
            "crepe_f0.csv": CREPE_ACT_SARS / cat / f"{name}_3s_f0.csv",
        }
        # the analysts who traced this whistle: experiment 2 wrote one aligned trace per analyst
        analysts = sorted(p.stem.rsplit("_analyst_", 1)[1] for p in (COMPARISON_SARS / cat).glob(f"{name}_analyst_*.csv"))
        for who in analysts:
            sources[f"analyst_{who}.csv"] = COMPARISON_SARS / cat / f"{name}_analyst_{who}.csv"
        for target, src in sources.items():
            if src.exists():
                shutil.copy2(src, dest / target) # copy2 also keeps the file's modified time
            else:
                missing.append(f"{stem}/{target}  (expected {src})") # reported at the end, not an error

        w3 = float(r["window_start_s"]) # where the 3s (CREPE) window starts in T08_1.WAV, s
        ws = float(sam_rows[sel]["window_start_in_T08_1_s"]) # where SAM-Whistle's window starts, s
        # sample.json: everything known about the selection, and each file's offset to T08_1's clock (to_T08_1_s)
        meta = dict(
            selection=sel, stem=stem, categories=[x["category"] for x in rows], analysts=analysts,
            source_name=name,
            window_3s_start_in_T08_1_s=w3, sam_window_start_in_T08_1_s=ws,
            clip_start_in_T08_1_s=float(r["clip_start_s"]), clip_duration_s=float(r["clip_duration_s"]),
            clip_offset_in_window_3s_s=float(r["clip_offset_in_window_s"]),
            raven_begin_s=float(r["raven_begin_s"]), raven_end_s=float(r["raven_end_s"]),
            to_T08_1_s={
                "window_3s.wav": w3, "crepe_act.npz": w3, "crepe_f0.csv": w3, "analyst_*.csv": w3,
                "sam_detections.csv": round(w3 + SAM_FRAME_CENTRE_S, 6),
                "sam_input.wav": ws,
                "conf_map.npz": round(ws + SAM_FRAME_CENTRE_S, 6),
                "sam_detections.bin": round(ws + SAM_FRAME_CENTRE_S, 6),
            },
            # where each file came from, relative to the repository root (a record only; nothing reads it)
            sources={k: v.relative_to(ROOT).as_posix() for k, v in sources.items()},
        )
        (dest / "sample.json").write_text(json.dumps(meta, indent=1))
        # index.csv: a one-line summary of the selection
        index.append(dict(stem=stem, selection=sel, categories="; ".join(meta["categories"]),
                          analysts=" ".join(analysts), window_3s_start_in_T08_1_s=w3,
                          sam_window_start_in_T08_1_s=ws, clip_offset_in_window_3s_s=meta["clip_offset_in_window_3s_s"],
                          clip_duration_s=meta["clip_duration_s"]))

    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    print(f"{len(index)} selections -> {OUT}")
    if missing:
        print(f"{len(missing)} files missing:")
        print("\n".join("  " + m for m in missing))


if __name__ == "__main__":
    main()