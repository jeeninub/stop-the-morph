"""Bonus experiment: can we find Kiro's hands in clip 2 well enough to stabilise them?

Three attempts, each saved as a figure in docs/figures/:
  1. hands_colour.jpg      glove colour alone (from the sheet: dark brown leather)
  2. hands_colour_sharp.jpg  glove colour AND inside the sharp (in-focus) region, small blobs only
  3. hands_mediapipe.jpg   MediaPipe Hand Landmarker (trained on real hands)

    python experiments/hands_attempts.py <clip2.mp4>

Needs:  pip install mediapipe   and models/hand_landmarker.task (see setup_models.py --hands)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from video_io import read_video  # noqa: E402

FIG = config.ROOT / "docs" / "figures"   # not committed: frames of the private clips
FIG.mkdir(parents=True, exist_ok=True)
GLOVE_LO, GLOVE_HI = (0, 70, 30), (20, 200, 120)    # HSV range of the sheet's glove leather
SHOW = [8, 24, 40, 56, 72, 88]


def grid(tiles):
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])


def sharp_region(frame):
    """Kiro is drawn with crisp ink lines; the background is soft-focus. Keep the sharpest 10%."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    energy = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (0, 0), 6)
    fg = (energy > np.percentile(energy, 90)).astype(np.uint8)
    return cv2.dilate(fg, np.ones((9, 9), np.uint8)) > 0


frames, _ = read_video(sys.argv[1])

# 1 + 2: colour, then colour + sharpness + blob filtering
t1, t2 = [], []
for t in SHOW:
    f = frames[t]
    colour = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), GLOVE_LO, GLOVE_HI) > 0
    v1 = f.copy()
    v1[colour] = (0, 255, 0)
    t1.append(cv2.resize(v1, (427, 240)))
    m = (colour & sharp_region(f)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    v2 = f.copy()
    for x, y, w, h, area in stats[1:]:
        if 40 <= area <= 2500:
            cv2.rectangle(v2, (x, y), (x + w, y + h), (0, 255, 0), 2)
    t2.append(cv2.resize(v2, (427, 240)))
cv2.imwrite(str(FIG / "hands_colour.jpg"), grid(t1))
cv2.imwrite(str(FIG / "hands_colour_sharp.jpg"), grid(t2))

# 3: MediaPipe
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

opts = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(config.MODELS / "hand_landmarker.task")),
    num_hands=2, min_hand_detection_confidence=0.2, min_hand_presence_confidence=0.2)
det = vision.HandLandmarker.create_from_options(opts)
found, tiles = [], []
for t, f in enumerate(frames):
    H, W = f.shape[:2]
    big = cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(big, cv2.COLOR_BGR2RGB)))
    found.append(len(res.hand_landmarks))
    if t in (9, 29, 43, 55, 77, 84):
        v = f.copy()
        for lm in res.hand_landmarks:
            xs, ys = [p.x * W for p in lm], [p.y * H for p in lm]
            cv2.rectangle(v, (int(min(xs)), int(min(ys))), (int(max(xs)), int(max(ys))), (0, 255, 0), 2)
        cv2.putText(v, f"frame {t}", (10, 30), 0, 1, (0, 0, 255), 2)
        tiles.append(cv2.resize(v, (427, 240)))
cv2.imwrite(str(FIG / "hands_mediapipe.jpg"), grid(tiles))
print("MediaPipe hands per frame:", found)
print(f"frames with at least one detection: {sum(n > 0 for n in found)} / {len(found)}")
