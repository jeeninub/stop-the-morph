"""How much "morph" does the metric report when there is NONE? (its noise floor)

Takes every visible-face frame of clip 1, applies a KNOWN rigid motion (shift / rotate / scale of
the size seen in the clip) and measures morph between the frame and its moved copy. A perfect
metric gives 0; whatever comes out is measurement noise.

    python fix.py <clip1> outputs/clip1_fixed.mp4      (for the face track)
    python experiments/metric_noise_floor.py <clip1>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from video_io import read_video
from measure import pair_residuals
fr, _ = read_video(sys.argv[1])
tr = json.load(open(Path(__file__).resolve().parents[1] / "outputs" / "clip1_fixed_track.json"))
labels = tr["labels"]; boxes = [np.array(b) if b[0] is not None else None for b in tr["boxes"]]
# typical real per-frame motion of the face box
face_t = [t for t in range(96) if labels[t] == "face" and labels[t+1] == "face"]
d = [np.linalg.norm((boxes[t+1][:2] + boxes[t+1][2:]/2) - (boxes[t][:2] + boxes[t][2:]/2)) for t in face_t]
print("real face centre motion per frame: median %.2f px, max %.2f" % (np.median(d), np.max(d)))
for name, (dx, dy, ang, sc) in {"shift 2px": (2, -1, 0, 1), "rot 1.5deg": (0, 0, 1.5, 1), "rot 4deg": (0, 0, 4, 1),
                                "scale 1.03": (0, 0, 0, 1.03), "mix": (2, -1, 1.5, 1.03)}.items():
    vals = []
    for t in face_t:
        x, y, w, h = boxes[t]
        M = cv2.getRotationMatrix2D((x + w/2, y + h/2), ang, sc); M[:, 2] += (dx, dy)
        moved = cv2.warpAffine(fr[t], M, (fr[t].shape[1], fr[t].shape[0]), borderMode=cv2.BORDER_REFLECT)
        vals.append(pair_residuals(fr[t], boxes[t], moved, boxes[t])[0])
    print(f"{name:12s} morph floor mean {np.mean(vals):.3f}  worst {np.max(vals):.3f}")
