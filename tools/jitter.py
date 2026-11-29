"""Jitter of the joint targets in so101_client --log-jsonl files.

within: mean |second difference| of the targets inside a chunk (deg per row^2),
        the row-to-row shake.
junction: mean |first row of a chunk - last row of the previous chunk| (deg),
        the jump at chunk boundaries.
Only the 5 arm joints count (not the gripper).
"""

import json
import sys

import numpy as np

for path in sys.argv[1:]:
    recs = [json.loads(line) for line in open(path)]
    chunks = [np.asarray(r["targets"], float)[:, :5] for r in recs if r.get("targets")]
    chunks = chunks[1:]  # the first chunk starts from rest
    within = np.mean([np.abs(np.diff(c, 2, axis=0)).mean() for c in chunks if len(c) > 2])
    junction = np.mean([np.abs(b[0] - a[-1]).mean() for a, b in zip(chunks, chunks[1:])])
    print(f"{path}: chunks {len(chunks)}, within {within:.3f} deg, junction {junction:.2f} deg")
