"""Copy the development set (the 33 sars selections) into the two folders SAM-CREPE reads it from.

Reads SAM-CREPE/experiments/data/model_outputs/test_inputs/sars/T08_1_sel_NNN/ (made by make_test_inputs.py) and writes:

    SAM-CREPE/inputs/T08_1_sel_NNN/       every file except the analysts' traces, copied byte for byte, except that
                                          sample.json's offsets key "to_T08_1_s" is renamed "offsets_s" (same values),
                                          the name SAM-CREPE's helpers/model_outputs.py reads
    SAM-CREPE/references/T08_1_sel_NNN/   analyst_<who>.csv, copied byte for byte, and reference.json (analysts, and
                                          offset_s: the seconds to add to time_s to put a trace on T08_1.WAV's clock),
                                          the layout SAM-CREPE's helpers/references.py reads (figures.py only)

The analysts' traces never go into inputs/, so the method's inputs never contain the answers.
Both folders are replaced each run (they hold nothing else). Experiment 6 (6-ablation/run_all.ps1) needs inputs/.

Requires: only the Python standard library.
Run:  SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/data_prep/make_dev_inputs.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
from common.paths import DEV_INPUTS, DEV_REFERENCES, SAM_CREPE, TEST_INPUTS_SARS  # noqa: E402


def main():
    stems = sorted(p.name for p in TEST_INPUTS_SARS.glob("T08_1_sel_*") if p.is_dir())
    if not stems:
        sys.exit(f"no T08_1_sel_* folders in {TEST_INPUTS_SARS} (run make_test_inputs.py first)")
    for out in (DEV_INPUTS, DEV_REFERENCES):
        if out.exists():
            shutil.rmtree(out)

    for stem in stems:
        src = TEST_INPUTS_SARS / stem
        meta = json.loads((src / "sample.json").read_text())
        inputs, refs = DEV_INPUTS / stem, DEV_REFERENCES / stem
        inputs.mkdir(parents=True)
        for f in sorted(src.iterdir()):
            if f.name.startswith("analyst_") or f.name == "sample.json":
                continue
            shutil.copy2(f, inputs / f.name)
        # the same sample.json with its offsets key renamed, keeping the key order
        renamed = {("offsets_s" if k == "to_T08_1_s" else k): v for k, v in meta.items()}
        (inputs / "sample.json").write_text(json.dumps(renamed, indent=1))

        refs.mkdir(parents=True)
        for who in meta["analysts"]:
            shutil.copy2(src / f"analyst_{who}.csv", refs / f"analyst_{who}.csv")
        (refs / "reference.json").write_text(json.dumps(dict(
            analysts=meta["analysts"], offset_s=meta["to_T08_1_s"]["analyst_*.csv"],
            note="add offset_s to time_s to put the traces on the recording's clock",
            copied_from=src.relative_to(SAM_CREPE).as_posix() + "/"), indent=1))

    print(f"{len(stems)} selections -> {DEV_INPUTS} and {DEV_REFERENCES}")


if __name__ == "__main__":
    main()
