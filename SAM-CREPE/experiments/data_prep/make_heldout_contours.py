"""Gather the analysts' manual contours for every selection NOT in the development set, as a held-out test set.

The development set is the selections listed in SAM-CREPE/experiments/data/derived/sars/windows_3s/index.csv (the test whistle
samples, 33 selections). It is read from there, not typed in here.

Copies (does not move) files from SAM-CREPE/experiments/data/raw/sars_T08_1/manual_contours/<analyst>/ into
SAM-CREPE/experiments/data/derived/sars/unselected_manual_contours/:

    T08_1_sel_NNN/<analyst>.wav    the analyst's clip, cut from T08_1.WAV (96 kHz), unchanged
    T08_1_sel_NNN/<analyst>.csv    the analyst's ROCCA contour, unchanged (Time [ms] is PAMGuard's clock,
                                   not recording time; position it by spectrogram fit as make_comparison.py does)
    index.csv                      one row per selection: Raven box, which analysts traced it, source file names
    skipped.csv                    raw files not copied, and why (development selection, no partner file, ...)

Selections in the Raven table that no analyst traced are listed in index.csv with analysts empty, so the
folder also records what is missing.

Also writes one clip per traced selection into a flat folder, SAM-CREPE/experiments/data/derived/sars/unselected_crepe/T08_1_sel_NNN.wav,
ready to zip and give to CREPE's predict.py (it reads only the sound files directly inside its input folder
and writes <name>_f0.csv etc. next to each). Audio only: the contours stay out of the model's input.
The analysts' clips of one selection are different cuts of T08_1.WAV, so each is located in T08_1.WAV
(cross-correlation, as make_3s_samples.py) and the CREPE clip is cut from T08_1.WAV to span all of them:
96 kHz, 32-bit PCM holding the recording's 24-bit samples, as in windows_3s. With one analyst it covers
exactly that analyst's clip (the clips themselves are 16-bit, within 1 bit of the recording).
index.csv gets where the CREPE clip sits in T08_1.WAV and where each analyst's clip sits in it.

Requires: numpy, scipy, matplotlib.
Run:  SAM-CREPE/.venv/Scripts/python SAM-CREPE/experiments/data_prep/make_heldout_contours.py
"""
import csv
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets Python find experiments/common/
import numpy as np  # noqa: E402
from scipy.io import wavfile  # noqa: E402

from common.paths import (MANUAL_CONTOURS, RECORDING, SELECTIONS, UNSELECTED_CONTOURS as OUT,  # noqa: E402
                          UNSELECTED_CREPE as FLAT, WINDOWS_3S)
from data_prep.make_3s_samples import SEARCH_S, locate  # noqa: E402

SEL_RE = re.compile(r"sel_(\d+)", re.I)   # selection number in every analyst's file names (see data/README.md)
MIN_CORR = 0.999                          # a located clip must match the recording this well (as make_3s_samples.py)


def find_clip(rec, sr, clip_path, raven_row):
    """(start sample in T08_1, clip length) of an analyst's 16-bit clip, or None if it is not an exact cut."""
    csr, clip = wavfile.read(clip_path)
    assert csr == sr and clip.dtype == np.int16, f"{clip_path}: {csr} Hz {clip.dtype}, expected {sr} Hz int16"
    around = (float(raven_row["Begin Time (s)"]), float(raven_row["End Time (s)"]))
    for search_s in SEARCH_S:
        start, r = locate(rec, sr, clip, around, search_s)
        seg = rec[start:start + len(clip)].astype(np.int64)
        # the clips are 16-bit versions of the recording, within 1 bit (neither plain truncation nor rounding)
        if r > MIN_CORR and len(seg) == len(clip) and np.abs(seg - (clip.astype(np.int64) << 16)).max() < (2 << 16):
            return start, len(clip)
    return None


def write_crepe_clips(traced, raven):
    """One clip per selection spanning every analyst's clip. Returns ({sel: index columns}, [problems])."""
    sr, rec = wavfile.read(RECORDING)          # 24-bit file -> int32 (value << 8)
    if rec.ndim > 1:
        rec = rec[:, 0]
    cols, problems, clips = {}, [], {}
    for sel, by_who in sorted(traced.items()):
        found = {}
        for who, (_, wav) in by_who.items():
            pos = find_clip(rec, sr, wav, raven[sel])
            if pos is None:
                problems.append(f"sel {sel} {who}: clip not found exactly in {RECORDING.name}")
            else:
                found[who] = pos
        if not found:
            continue
        lo = min(s for s, _ in found.values())
        hi = max(s + n for s, n in found.values())
        clips[sel] = rec[lo:hi].copy()        # full 24-bit precision, as in windows_3s (32-bit PCM file)
        cols[sel] = dict(crepe_clip_start_in_T08_1_s=round(lo / sr, 6), crepe_clip_duration_s=round((hi - lo) / sr, 6),
                         **{f"clip_offset_in_crepe_clip_s_{who}": round((s - lo) / sr, 6) for who, (s, _) in found.items()})
    return sr, clips, cols, problems


def development_selections():
    with open(WINDOWS_3S / "index.csv", newline="") as f:
        return {int(r["selection"]) for r in csv.DictReader(f)}


def raven_table():
    with open(SELECTIONS, newline="") as f:
        return {int(r["Selection"]): r for r in csv.DictReader(f, delimiter="\t")}


def main():
    dev = development_selections()
    raven = raven_table()
    analysts = sorted(p.name for p in MANUAL_CONTOURS.iterdir() if p.is_dir())

    # {selection: {analyst: (csv, wav)}}; anything that does not pair up cleanly goes to skipped
    traced, skipped = defaultdict(dict), []
    for who in analysts:
        by_sel = defaultdict(lambda: defaultdict(list))
        for p in sorted((MANUAL_CONTOURS / who).iterdir()):
            m = SEL_RE.search(p.name)
            if not p.is_file() or not m or p.suffix.lower() not in (".csv", ".wav"):
                skipped.append(dict(analyst=who, file=p.name, reason="not a sel_NN .csv/.wav"))
                continue
            by_sel[int(m.group(1))][p.suffix.lower()].append(p)
        for sel, files in sorted(by_sel.items()):
            names = [p.name for ps in files.values() for p in ps]
            if sel in dev:
                skipped += [dict(analyst=who, file=n, reason="development selection") for n in names]
            elif len(files[".csv"]) != 1 or len(files[".wav"]) != 1:
                skipped += [dict(analyst=who, file=n, reason=f"sel {sel}: {len(files['.csv'])} csv, "
                                 f"{len(files['.wav'])} wav (need exactly one of each)") for n in names]
            elif sel not in raven:
                skipped += [dict(analyst=who, file=n, reason=f"sel {sel} not in the Raven table") for n in names]
            else:
                traced[sel][who] = (files[".csv"][0], files[".wav"][0])

    # cut the CREPE clips first, so a failure here leaves the existing outputs alone
    sr, clips, crepe_cols, problems = write_crepe_clips(traced, raven)

    # clear only what this script makes, never anything else in OUT
    for old in OUT.glob("T08_1_sel_*"):
        shutil.rmtree(old)
    for old in FLAT.glob("T08_1_sel_*.wav"):
        old.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    FLAT.mkdir(parents=True, exist_ok=True)
    for sel, x in clips.items():
        wavfile.write(FLAT / f"T08_1_sel_{sel:03d}.wav", sr, x)

    index = []
    for sel in sorted(set(raven) - dev):
        stem = f"T08_1_sel_{sel:03d}"
        who_traced = sorted(traced.get(sel, {}))
        sources = {}
        if who_traced:
            (OUT / stem).mkdir()
        for who in who_traced:
            src_csv, src_wav = traced[sel][who]
            shutil.copy2(src_csv, OUT / stem / f"{who}.csv")
            shutil.copy2(src_wav, OUT / stem / f"{who}.wav")
            sources[who] = src_csv.stem
        r = raven[sel]
        index.append(dict(
            stem=stem, selection=sel, n_analysts=len(who_traced), analysts=" ".join(who_traced),
            raven_begin_s=r["Begin Time (s)"], raven_end_s=r["End Time (s)"],
            raven_low_hz=r["Low Freq (Hz)"], raven_high_hz=r["High Freq (Hz)"], annotation=r.get("annotation", ""),
            **{f"source_{who}": sources.get(who, "") for who in analysts},
            crepe_clip=f"{stem}.wav" if sel in crepe_cols else "",
            crepe_clip_start_in_T08_1_s=crepe_cols.get(sel, {}).get("crepe_clip_start_in_T08_1_s", ""),
            crepe_clip_duration_s=crepe_cols.get(sel, {}).get("crepe_clip_duration_s", ""),
            **{f"clip_offset_in_crepe_clip_s_{who}": crepe_cols.get(sel, {}).get(f"clip_offset_in_crepe_clip_s_{who}", "")
               for who in analysts},
        ))

    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    with open(OUT / "skipped.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["analyst", "file", "reason"])
        w.writeheader()
        w.writerows(skipped)

    n_traced = sum(1 for r in index if r["n_analysts"])
    n_two = sum(1 for r in index if r["n_analysts"] >= 2)
    print(f"development selections excluded: {len(dev)}")
    print(f"held-out selections in the Raven table: {len(index)}; traced: {n_traced} ({n_two} by 2+ analysts); "
          f"untraced: {len(index) - n_traced}")
    reasons = defaultdict(int)
    for s in skipped:
        reasons[s["reason"].split(":")[0] if s["reason"].startswith("sel ") else s["reason"]] += 1
    print("raw files not copied:", dict(reasons) or "none")
    print(f"-> {OUT}")
    print(f"-> {FLAT} ({len(list(FLAT.glob('T08_1_sel_*.wav')))} wav, one per selection)")
    if problems:
        print(f"{len(problems)} clips not located (left out of the CREPE clip):")
        print("\n".join("  " + p for p in problems))

if __name__ == "__main__":
    main()