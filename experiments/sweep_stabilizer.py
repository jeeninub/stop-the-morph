"""Experiment: how strict should the trust weight be, and how many passes?

Reproduces the table in the README and docs/figures/ghosting.jpg.
Needs the upscale-only baseline first:
    python fix.py <clip1> outputs/clip1_upscale_only.mp4 --no-stabilize --no-eye
    python experiments/sweep_stabilizer.py <clip1>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
import stabilize  # noqa: E402
from measure import pair_residuals  # noqa: E402
from video_io import read_video  # noqa: E402

root = config.ROOT
big, _ = read_video(root / "outputs" / "clip1_upscale_only.mp4")
track = json.load(open(root / "outputs" / "clip1_upscale_only_track.json"))
labels = track["labels"]
boxes = np.array([[np.nan if v is None else v for v in b] for b in track["boxes"]])
small_size = (big[0].shape[1] // config.SCALE, big[0].shape[0] // config.SCALE)


def score(vid):
    vid = [cv2.resize(f, small_size, interpolation=cv2.INTER_AREA) for f in vid]
    m, p = [], []
    for t in range(len(vid) - 1):
        if labels[t] == "face" and labels[t + 1] == "face":
            a, b = pair_residuals(vid[t], boxes[t], vid[t + 1], boxes[t + 1])
            m.append(a), p.append(b)
    return np.mean(m), np.max(m), np.mean(p)


print("setting                      morph mean  morph worst  flicker")
print("upscale only (no fix)        %10.3f %12.3f %8.3f" % score(big))
tiles = []
for sigma, passes in [(18, 1), (35, 1), (35, 2), (70, 1), (1e9, 1)]:
    config.COLOR_SIGMA = sigma
    out = big
    for _ in range(passes):
        out = stabilize.stabilize_faces(out, boxes * config.SCALE, labels)
    name = f"sigma={'none' if sigma > 1e6 else int(sigma)}, passes={passes}"
    print(f"{name:28s} %10.3f %12.3f %8.3f" % score(out), flush=True)
    row = []
    for t in (40, 52):           # laughing mouth, and a glove passing the face
        x, y, w, h = (boxes[t] * config.SCALE).astype(int)
        c = cv2.resize(out[t][y - 20:y + h + 20, x - 20:x + w + 20], (240, 240))
        cv2.putText(c, name, (4, 16), 0, 0.42, (0, 0, 255), 1)
        row.append(c)
    tiles.append(np.vstack(row))
(root / "docs" / "figures").mkdir(parents=True, exist_ok=True)   # not committed: clip frames
cv2.imwrite(str(root / "docs" / "figures" / "ghosting.jpg"), np.hstack(tiles))
