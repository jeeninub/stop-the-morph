"""The morph fix: rebuild each face from its neighbouring frames.

Idea in one paragraph:
  Between two frames a face changes for two reasons. (1) The head really moved: it slid,
  turned a little, got bigger as Kiro ran closer. That is a *rigid* motion (shift + rotate +
  scale). (2) The AI model redrew the face slightly differently: the jaw bends, an eye
  drifts. That is the *non-rigid* leftover, i.e. the morph.
  So we line up the neighbouring faces with a rigid transform only. After that the real motion
  is gone and what still differs between them is mostly the morph. A weighted average across
  a few frames cancels that random wobble, while a per-pixel trust weight stops real changes
  (mouth opening, a hand coming in) from being smeared: if a neighbour's pixel is very
  different, it gets almost no weight and frame t keeps its own pixel.

  Pasting the result back uses a soft-edged ellipse, so there is no visible box or seam,
  and because every output pixel is an average of the *same* face from nearby frames, the
  colours already match the surroundings.
"""
import cv2
import numpy as np

import config

_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def crop_rect(box, frame_shape):
    """Face box grown by CROP_MARGIN on every side, clipped to the frame. Returns ints x0,y0,x1,y1."""
    x, y, w, h = box
    m = config.CROP_MARGIN
    H, W = frame_shape[:2]
    x0, y0 = int(max(0, x - m * w)), int(max(0, y - m * h))
    x1, y1 = int(min(W, x + w + m * w)), int(min(H, y + h + m * h))
    return x0, y0, x1, y1


def box_to_box(src_box, dst_box):
    """2x3 matrix that maps points of dst_box onto src_box (scale + shift from the tracker)."""
    sx, sy, sw, sh = src_box
    dx, dy, dw, dh = dst_box
    k = sw / dw
    scx, scy, dcx, dcy = sx + sw / 2, sy + sh / 2, dx + dw / 2, dy + dh / 2
    return np.array([[k, 0, scx - k * dcx], [0, k, scy - k * dcy]], dtype=np.float64)


def to3(m):
    return np.vstack([m, [0, 0, 1]])


def align_neighbour(frame_t, box_t, frame_s, box_s, rect):
    """Bring frame s's face onto frame t's crop using a rigid (similarity) transform only.

    1. Rough alignment from the two tracked boxes.
    2. Refinement: dense optical flow between the crops, then fit ONE rotation+scale+shift
       to all flow vectors with RANSAC. Fitting one rigid motion is what stops us from
       copying the morph itself.
    """
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    shift = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)   # crop -> frame t
    rough = to3(box_to_box(box_s, box_t)) @ shift                              # crop -> frame s
    warped = cv2.warpAffine(frame_s, rough[:2], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT)

    crop_t = frame_t[y0:y1, x0:x1]
    g_t = cv2.cvtColor(crop_t, cv2.COLOR_BGR2GRAY)
    g_s = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    flow = _flow.calc(g_t, g_s, None)               # where each pixel of t is found in s

    ys, xs = np.mgrid[4:h - 4:4, 4:w - 4:4]
    pts_t = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    pts_s = pts_t + flow[ys.ravel(), xs.ravel()]
    rigid, _ = cv2.estimateAffinePartial2D(pts_t, pts_s, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if rigid is None:
        return warped
    full = rough @ to3(rigid)                       # crop -> refined crop -> frame s
    return cv2.warpAffine(frame_s, full[:2], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def temporal_average(crop_t, aligned):
    """Per-pixel weighted average. weight = closeness in time x agreement with frame t."""
    ref = crop_t.astype(np.float32)
    acc = ref.copy()                                   # frame t itself, weight 1
    wsum = np.ones(crop_t.shape[:2], np.float32)
    for dt, img in aligned:
        img = img.astype(np.float32)
        diff = np.linalg.norm(img - ref, axis=2)       # colour distance per pixel
        diff = cv2.GaussianBlur(diff, (5, 5), 0)       # judge agreement on small patches, not single pixels
        w = np.exp(-dt * dt / (2 * config.TIME_SIGMA ** 2)) * np.exp(-diff ** 2 / (2 * config.COLOR_SIGMA ** 2))
        acc += img * w[..., None]
        wsum += w
    return acc / wsum[..., None]


def face_mask(rect, box):
    """Soft ellipse covering the face box, 1 in the middle fading to 0 at the edge."""
    x0, y0, x1, y1 = rect
    x, y, w, h = box
    mask = np.zeros((y1 - y0, x1 - x0), np.float32)
    centre = (int(x + w / 2 - x0), int(y + h / 2 - y0))
    axes = (int(w * 0.55), int(h * 0.62))
    cv2.ellipse(mask, centre, axes, 0, 0, 360, 1.0, -1)
    k = int(max(w, h) * config.FEATHER) | 1          # odd kernel size
    return cv2.GaussianBlur(mask, (k, k), 0)


def stabilize_faces(frames, boxes, labels):
    """Return new frames where every 'face' frame has its face rebuilt from its neighbours."""
    out = [f.copy() for f in frames]
    n = len(frames)
    for t in range(n):
        if labels[t] != "face":
            continue
        rect = crop_rect(boxes[t], frames[t].shape)
        x0, y0, x1, y1 = rect
        aligned = []
        for s in range(max(0, t - config.WINDOW), min(n, t + config.WINDOW + 1)):
            if s == t or labels[s] != "face":
                continue
            aligned.append((s - t, align_neighbour(frames[t], boxes[t], frames[s], boxes[s], rect)))
        crop_t = frames[t][y0:y1, x0:x1]
        fixed = temporal_average(crop_t, aligned)
        m = face_mask(rect, boxes[t])[..., None]
        blend = fixed * m + crop_t.astype(np.float32) * (1 - m)
        out[t][y0:y1, x0:x1] = np.clip(blend + 0.5, 0, 255).astype(np.uint8)
    return out
