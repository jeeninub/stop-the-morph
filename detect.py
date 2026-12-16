"""Find Kiro's face in every frame and decide which frames are safe to fix.

Steps:
  1. Run an anime face detector on each frame (it also fires on carvings and torsos).
  2. Keep candidates whose colours look like the sheet's face.
  3. Link candidates frame to frame into tracks (a face cannot teleport), pick the best tracks.
  4. Fill 1-2 frame gaps and smooth the box so it does not jitter.
  5. Label each frame: "face" (fix it), "blurred" (motion blur, leave it), or "none".
"""
import cv2
import numpy as np

import config
from reference import face_histogram, similarity
from video_io import clip_box


def detect_candidates(frame, cascade, ref):
    """All face-like boxes in one frame, each with a 0..1 'looks like Kiro' score."""
    s = config.DETECT_UPSCALE
    big = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    gray = cv2.equalizeHist(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY))
    min_px = config.DETECT_MIN_SIZE * s
    boxes = cascade.detectMultiScale(gray, 1.05, config.DETECT_NEIGHBORS, minSize=(min_px, min_px))
    out = []
    for bx, by, bw, bh in boxes:
        x, y, w, h = bx / s, by / s, bw / s, bh / s
        x0, y0, x1, y1 = clip_box((x, y, w, h), frame.shape)
        crop = frame[y0:y1, x0:x1]
        score = similarity(face_histogram(crop), ref.face_hist)
        out.append((x, y, w, h, score))
    return out


def link_tracks(cands):
    """Greedy tracking: extend a track with the nearest candidate in the next frame,
    as long as it moved less than MAX_JUMP x face size and kept a similar size."""
    tracks = []                      # each track: dict(frame index -> box)
    for t, boxes in enumerate(cands):
        used = set()
        for tr in tracks:
            last_t = max(tr)
            if t - last_t > 3:       # allow up to 2 missing frames inside a track
                continue
            lx, ly, lw, lh, _ = tr[last_t]
            best, best_d = None, None
            for i, (x, y, w, h, sc) in enumerate(boxes):
                if i in used or not (0.7 < w / lw < 1.43):
                    continue
                d = np.hypot((x + w / 2) - (lx + lw / 2), (y + h / 2) - (ly + lh / 2))
                if d < config.MAX_JUMP * lw * (t - last_t) and (best_d is None or d < best_d):
                    best, best_d = i, d
            if best is not None:
                tr[t] = boxes[best]
                used.add(best)
        for i, b in enumerate(boxes):
            if i not in used:
                tracks.append({t: b})
    return tracks


def choose_tracks(tracks):
    """Kiro is the only character, so keep the most Kiro-like tracks that never overlap in time."""
    good = [tr for tr in tracks if len(tr) >= config.MIN_TRACK_LEN
            and np.mean([b[4] for b in tr.values()]) >= config.MIN_KIRO_SCORE]
    good.sort(key=lambda tr: -sum(b[4] for b in tr.values()))
    chosen, taken = [], set()
    for tr in good:
        span = set(range(min(tr), max(tr) + 1))
        if span & taken:
            continue
        chosen.append(tr)
        taken |= span
    return chosen


def fill_and_smooth(track, n_frames):
    """Linear interpolation over small gaps, then a moving average of the box (removes jitter)."""
    ts = sorted(track)
    boxes = np.full((n_frames, 4), np.nan)
    for t in ts:
        boxes[t] = track[t][:4]
    for k in range(4):
        col = boxes[ts[0]:ts[-1] + 1, k]
        idx = np.arange(len(col))
        ok = ~np.isnan(col)
        col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
    r = config.BOX_SMOOTH
    out = boxes.copy()
    for t in range(ts[0], ts[-1] + 1):
        lo, hi = max(ts[0], t - r), min(ts[-1], t + r)
        out[t] = boxes[lo:hi + 1].mean(axis=0)
    return out


def sharpness(frame, box):
    """Laplacian variance on the face resized to 64x64, so big and small faces compare fairly."""
    x0, y0, x1, y1 = clip_box(box, frame.shape)
    crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def track_faces(frames, ref):
    """Returns (boxes, labels): boxes[t] is (x, y, w, h) or NaNs; labels[t] in face/blurred/none."""
    cascade = cv2.CascadeClassifier(str(config.CASCADE))
    cands = [[c for c in detect_candidates(f, cascade, ref) if c[4] >= config.MIN_KIRO_SCORE]
             for f in frames]
    n = len(frames)
    boxes = np.full((n, 4), np.nan)
    for tr in choose_tracks(link_tracks(cands)):
        sm = fill_and_smooth(tr, n)
        ok = ~np.isnan(sm[:, 0])
        boxes[ok] = sm[ok]
    labels = []
    for t in range(n):
        if np.isnan(boxes[t, 0]):
            labels.append("none")
        elif sharpness(frames[t], boxes[t]) < config.MIN_SHARPNESS:
            labels.append("blurred")
        else:
            labels.append("face")
    return boxes, labels
