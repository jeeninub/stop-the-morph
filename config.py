"""Every tunable number in one place.

If you are asked to change behaviour in the live round, it is probably a one-line edit here.
"""
import os
from pathlib import Path

ROOT = Path(__file__).parent
MODELS = ROOT / "models"

# Character sheet (identity + palette reference). Override with --sheet on the command line.
SHEET = ROOT.parent / "Khayaal_Stop_the_Morph" / "character_sheet" / "kiro_character_sheet.png"
# The anime face detector does not fire on the sheet, so the front-view face is cropped by hand:
# (x, y, width, height) in sheet pixels, brows to chin, eyes open (like the faces in the clip).
SHEET_FACE_BOX = (197, 102, 74, 70)

# ---------- 1. Face detection ----------
CASCADE = MODELS / "lbpcascade_animeface.xml"   # anime face detector (MIT licence)
DETECT_UPSCALE = 2          # run the detector on a 2x bicubic frame so tiny faces are found
DETECT_MIN_SIZE = 12        # smallest face we try to find, in original pixels
DETECT_NEIGHBORS = 3        # higher = fewer false positives, more misses
MAX_JUMP = 0.6              # a face may move at most 0.6 x its own size between frames
MIN_KIRO_SCORE = 0.35       # how much a candidate box must look like the sheet's face (0..1)
MIN_TRACK_LEN = 5           # ignore tracks shorter than this many frames
BOX_SMOOTH = 2              # moving-average radius (frames) for the face box, kills box jitter
MIN_SHARPNESS = 40.0        # Laplacian variance; below this the face is motion-blurred, skip it

# ---------- 2. Temporal stabilisation (the morph fix) ----------
WINDOW = 3                  # use frames t-3 .. t+3 to rebuild frame t
TIME_SIGMA = 2.0            # gaussian weight over time: nearer frames count more
COLOR_SIGMA = 35.0          # pixel difference (0-255) where a neighbour stops being trusted.
                            # Sweep on clip 1: 18 = too strict (little gain), 70 = soft mouth,
                            # no limit = best morph score but visible ghosts (glove, double mouth).
PASSES = 2                  # run the stabiliser twice: like a wider window, but every pass is
                            # still guarded by the trust weight. Sweep at 2x vs upscale-only: 1 pass
                            # -16% morph, 2 passes -24%, no visible ghosting at COLOR_SIGMA 35.
CROP_MARGIN = 0.35         # crop the face box plus 35% on each side before aligning
FEATHER = 0.18              # soft edge of the paste-back mask, as a fraction of box size

# ---------- 3. Identity: eye colour lock ----------
FIX_EYE_COLOR = True
EYE_HUE_RANGE = (100, 130)  # OpenCV hue (0-180) counted as "wrong blue" inside the eye band
EYE_MIN_SAT = 15            # the drifted irises are a dull blue-grey (sat 15-50), so keep this low
EYE_BAND = (0.25, 0.65)     # eyes sit between 25% and 65% of the face box height
TARGET_EYE_HUE = None       # None = read purple from the character sheet automatically
EYE_SAT_GAIN = 1.8          # purple on the sheet is ~2x more saturated than the drifted blue

# ---------- 4. Upscale ----------
SCALE = 2                   # output is 2x input (brief minimum)
UPSCALER = MODELS / "realesrgan" / ("realesrgan-ncnn-vulkan.exe" if os.name == "nt" else "realesrgan-ncnn-vulkan")
UPSCALER_MODEL = "realesr-animevideov3"   # anime-trained, keeps flat fills and crisp lines

# ---------- Output ----------
TMP_DIR = ROOT / ".tmp"     # scratch PNGs for the upscaler; kept next to the code, not in %TEMP%
CRF = 16                    # x264 quality (lower = better)
