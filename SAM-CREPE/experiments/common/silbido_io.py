"""Read silbido contour files (.bin / .ann): the format SAM-Whistle writes its detections in and the DCLDE annotations use. 
Checked against SAM-Whistle's own writer (write_binary.py) and reader (anno.py).

Writing is left to SAM-Whistle's own writeTimeFrequencyBinary (sam_whistle/utils/write_binary.py).
"""
import struct
from pathlib import Path

import numpy as np


def read_silbido(path):
    """Whistles in a silbido .bin/.ann file: list of arrays with columns (time s, freq Hz).

    Handles files with a 'silbido!' header (version 4, time + frequency only) and the
    older header-less format.
    """
    b = Path(path).read_bytes() # the whole file; contour files are small (kB to a few MB)
    # whistles: the result; cur: byte position of the next whistle; version: 0 means header-less (oldest format)
    whistles, cur, version = [], 0, 0
    # Every number in the file is big-endian (">" below), as silbido is written in Java
    if b.startswith(b"silbido!"):
        # Header layout: 8-byte magic "silbido!", then version (short) and bitmask (short) at bytes 8-11
        version, mask = struct.unpack(">hh", b[8:12])
        # bitmask 3 = each point holds time and frequency only; other bits add fields (e.g. SNR, phase)
        if mask != 3:
            raise ValueError(f"{path}: extra per-point fields (bitmask {mask}) not supported")
        # bytes 14-17: the header's length, i.e. where the first whistle starts
        cur = struct.unpack(">i", b[14:18])[0]
    # Each whistle: [graph id, versions 3+ only] number of points N (int), then N (time, freq) pairs of doubles
    while cur < len(b):
        if version > 2:
            cur += 8  # graph id
        n = struct.unpack(">i", b[cur:cur + 4])[0] # N, the number of points in this whistle
        # 16 bytes per point: time (s, double) then frequency (Hz, double)
        values = struct.unpack(">" + "dd" * n, b[cur + 4:cur + 4 + 16 * n])
        whistles.append(np.array(values).reshape(-1, 2)) # one row per point: (time s, freq Hz)
        cur += 4 + 16 * n # move past N and its points to the next whistle
    return whistles
