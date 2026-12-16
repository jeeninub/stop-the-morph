"""What Kiro is supposed to look like, read from the character sheet.

We take two things from the sheet:
  * a colour fingerprint of his face (hue/saturation histogram), used to tell his face apart
    from background carvings the detector sometimes fires on, and to measure identity drift;
  * the hue of his eyes (purple), used to lock eye colour when the video drifts to blue.
"""
from pathlib import Path

import cv2
import numpy as np

import config


def face_histogram(bgr_crop):
    """2D hue-saturation histogram, normalised. Brightness is ignored so scene lighting matters less."""
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)


def similarity(hist_a, hist_b):
    """Histogram intersection: 1.0 = identical colour make-up, 0.0 = nothing in common."""
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_INTERSECT))


def find_sheet(sheet_arg, clip_path):
    """Use --sheet if it exists; otherwise look where the assignment zip puts it:
    <folder>/clips/morph_test_1.mp4  ->  <folder>/character_sheet/kiro_character_sheet.png"""
    candidates = [Path(sheet_arg),
                  Path(clip_path).resolve().parent.parent / "character_sheet" / "kiro_character_sheet.png"]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("character sheet not found; pass it with --sheet path/to/kiro_character_sheet.png")


class Reference:
    def __init__(self, sheet_path=config.SHEET):
        sheet = cv2.imread(str(sheet_path))
        if sheet is None:
            raise FileNotFoundError(f"cannot read character sheet: {sheet_path}")
        self.sheet = sheet
        x, y, w, h = config.SHEET_FACE_BOX
        self.face_crop = sheet[y:y + h, x:x + w].copy()
        self.face_hist = face_histogram(self.face_crop)
        self.eye_hue = config.TARGET_EYE_HUE or self._eye_hue(sheet)

    @staticmethod
    def _eye_hue(sheet):
        """Kiro's eyes are the only saturated purple on the sheet, so take the median purple hue."""
        hsv = cv2.cvtColor(sheet, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        purple = (h >= 125) & (h <= 165) & (s > 60) & (v > 60)
        if purple.sum() < 20:
            return 140  # fallback: a mid violet
        return int(np.median(h[purple]))
