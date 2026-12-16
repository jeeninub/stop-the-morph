"""Identity lock: snap drifted eye colour back to the character sheet's purple.

In clip 1, frames 36-40 give Kiro blue-grey eyes; from frame 42 on (and on the sheet) they are
purple. Eye colour is one of the strongest identity cues in anime, so this is the drift a viewer
notices first. Averaging over time cannot fix it (the neighbours are also blue), so it is a
separate, explicit rule: inside the eye band of the face, any blue pixel becomes sheet purple.
Only hue and saturation change; brightness (the shading and highlights) is kept, so the cel
shading of the iris survives.
"""
import cv2
import numpy as np

import config
from video_io import clip_box


def fix_eye_color(frame, box, target_hue):
    """Recolour blue iris pixels inside the face's eye band. Returns (frame, pixels_changed)."""
    x, y, w, h = box
    top, bottom = config.EYE_BAND
    x0, y0, x1, y1 = clip_box((x + 0.1 * w, y + top * h, 0.8 * w, (bottom - top) * h), frame.shape)
    band = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hue, sat = hsv[..., 0], hsv[..., 1]
    val = hsv[..., 2]
    lo, hi = config.EYE_HUE_RANGE
    seeds = (hue >= lo) & (hue <= hi) & (sat >= config.EYE_MIN_SAT)
    if seeds.sum() == 0:
        return frame, 0
    # The irises are only 3-5 px wide and video compression stores colour at half resolution,
    # so the iris edge comes out pink-violet instead of blue. Grow the blue seeds by one pixel
    # into neighbours that are not skin (hue < 25), not white (sclera, highlights) and not grey.
    grown = cv2.dilate(seeds.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    not_skin = (hue >= 90) & (sat >= 10) & (val < 200)
    blue = seeds | (grown & not_skin)
    new = hsv.copy()
    new[..., 0][blue] = target_hue
    new[..., 1][blue] = np.clip(sat[blue] * config.EYE_SAT_GAIN, 0, 255).astype(np.uint8)
    recoloured = cv2.cvtColor(new, cv2.COLOR_HSV2BGR)
    # soften the edge of the change by one pixel so the recoloured iris has no halo
    m = cv2.GaussianBlur(blue.astype(np.float32), (3, 3), 0)[..., None]
    out = frame.copy()
    out[y0:y1, x0:x1] = (recoloured * m + band * (1 - m) + 0.5).astype(np.uint8)
    return out, int(blue.sum())
