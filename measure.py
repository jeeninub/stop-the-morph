"""Measure the morph before and after the fix.

    python measure.py original.mp4 fixed.mp4 [--track fixed_track.json] [--json out.json]

All numbers are computed only on frames where the face is visible and sharp (label "face"), with
the SAME face boxes for both videos, and the fixed video is first shrunk back to the original
resolution. So the only thing that differs between "before" and "after" is the pixels.

1. MORPH (main metric) - non-rigid motion of the face between consecutive frames.
   Optical flow between frame t and t+1, minus the best single rigid motion (shift+rotate+scale)
   fitted to it. What is left is the face changing shape, i.e. the morph. Reported as % of
   face width so a small far-away face and a big close face count the same. Lower = steadier.
   Honest caveat: a real expression change (mouth opening) is also non-rigid, so the score
   can never reach 0 and a fix that froze the face would score unfairly well. That is why
   metric 3 checks we did not freeze or blur the face.

2. FLICKER - mean colour difference of the face between consecutive frames after rigid
   alignment (0-255 scale). Lower = less flicker.

3. IDENTITY - (a) eye hue error: how far iris colour is from the sheet's purple, in degrees of
   hue; (b) colour fingerprint similarity of each face to the sheet face (0..1, higher = closer).

4. STYLE (run on the 2x output vs a plain bicubic 2x of the original):
   flat-fill ratio = share of face pixels in a near-uniform 5x5 patch (cel fills are flat,
   realistic texture is not), and edge sharpness = mean gradient on detected ink lines.
"""
import argparse
import json

import cv2
import numpy as np

import config
from reference import Reference, face_histogram, find_sheet, similarity
from stabilize import box_to_box, crop_rect, face_mask, to3
from video_io import clip_box, read_video

_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def pair_residuals(f_t, box_t, f_s, box_s):
    """(non-rigid flow residual as % of face width, photometric residual) for one frame pair."""
    rect = crop_rect(box_t, f_t.shape)
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    shift = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
    rough = to3(box_to_box(box_s, box_t)) @ shift
    warped = cv2.warpAffine(f_s, rough[:2], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT)
    crop = f_t[y0:y1, x0:x1]
    g_t, g_s = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    flow = _flow.calc(g_t, g_s, None)

    ys, xs = np.mgrid[0:h, 0:w]
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    src = np.ascontiguousarray(pts[::16])                       # every 16th pixel is plenty for a fit
    dst = np.ascontiguousarray((pts + flow.reshape(-1, 2))[::16])
    rigid, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    rigid_flow = (pts @ rigid[:, :2].T + rigid[:, 2]) - pts
    resid = np.linalg.norm(flow.reshape(-1, 2) - rigid_flow, axis=1).reshape(h, w)

    m = face_mask(rect, box_t) > 0.5
    morph = 100.0 * resid[m].mean() / box_t[2]

    aligned = cv2.warpAffine(warped, rigid, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT)
    photo = np.abs(aligned.astype(np.float32) - crop.astype(np.float32)).mean(axis=2)[m].mean()
    return morph, photo


def eye_hue_error(frame, box, target_hue):
    """Median hue distance (degrees, 0-180) of iris-coloured pixels from the sheet's eye hue."""
    x, y, w, h = box
    top, bottom = config.EYE_BAND
    x0, y0, x1, y1 = clip_box((x + 0.1 * w, y + top * h, 0.8 * w, (bottom - top) * h), frame.shape)
    band = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    iris = hsv[(hsv[:, 0] >= 95) & (hsv[:, 0] <= 175) & (hsv[:, 1] >= 25)]
    if len(iris) < 5:
        return None
    d = np.abs(iris[:, 0] - target_hue)
    d = np.minimum(d, 180 - d)                      # hue is a circle
    return float(np.median(d)) * 2                  # OpenCV hue is degrees/2


def style_stats(big_frame, box, scale):
    x0, y0, x1, y1 = clip_box([v * scale for v in box], big_frame.shape)
    crop = cv2.cvtColor(big_frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(crop, (5, 5))
    std = np.sqrt(np.maximum(cv2.blur(crop * crop, (5, 5)) - mean * mean, 0))
    flat = float((std < 4).mean())
    edges = cv2.Canny(crop.astype(np.uint8), 60, 140) > 0
    gx, gy = cv2.Sobel(crop, cv2.CV_32F, 1, 0), cv2.Sobel(crop, cv2.CV_32F, 0, 1)
    sharp = float(np.hypot(gx, gy)[edges].mean()) if edges.any() else 0.0
    return flat, sharp


def summarise(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return {"mean": None, "worst": None, "n": 0}
    return {"mean": round(float(np.mean(v)), 3), "worst": round(float(np.max(v)), 3), "n": len(v)}


def measure(orig_path, fixed_path, track_path, sheet=config.SHEET):
    orig, _ = read_video(orig_path)
    fixed_big, _ = read_video(fixed_path)
    H, W = orig[0].shape[:2]
    scale = fixed_big[0].shape[1] / W
    fixed = [cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in fixed_big]
    track = json.load(open(track_path))
    labels = track["labels"]
    boxes = [np.array(b, dtype=float) if b[0] is not None else None for b in track["boxes"]]
    ref = Reference(sheet)
    if "face" not in labels:
        return None

    res = {}
    for name, vid in (("before", orig), ("after", fixed)):
        morph, photo, eye, ident = [], [], [], []
        for t in range(len(vid) - 1):
            if labels[t] == "face" and labels[t + 1] == "face":
                m, p = pair_residuals(vid[t], boxes[t], vid[t + 1], boxes[t + 1])
                morph.append(m)
                photo.append(p)
        for t, lab in enumerate(labels):
            if lab == "face":
                x0, y0, x1, y1 = clip_box(boxes[t], vid[t].shape)
                eye.append(eye_hue_error(vid[t], boxes[t], ref.eye_hue))
                ident.append(similarity(face_histogram(vid[t][y0:y1, x0:x1]), ref.face_hist))
        res[name] = {"morph_pct_face_width": summarise(morph), "flicker": summarise(photo),
                     "eye_hue_error_deg": summarise(eye),
                     "sheet_similarity": {"mean": round(float(np.mean(ident)), 3),
                                          "worst": round(float(np.min(ident)), 3)}}

    flat_b, sharp_b, flat_a, sharp_a = [], [], [], []
    for t, lab in enumerate(labels):
        if lab == "face":
            bic = cv2.resize(orig[t], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            f, s = style_stats(bic, boxes[t], scale)
            flat_b.append(f), sharp_b.append(s)
            f, s = style_stats(fixed_big[t], boxes[t], scale)
            flat_a.append(f), sharp_a.append(s)
    res["style_2x"] = {"bicubic_flat_fill": round(np.mean(flat_b), 3), "fixed_flat_fill": round(np.mean(flat_a), 3),
                       "bicubic_edge_sharpness": round(np.mean(sharp_b), 1),
                       "fixed_edge_sharpness": round(np.mean(sharp_a), 1)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("fixed")
    ap.add_argument("--track", help="defaults to <fixed>_track.json written by fix.py")
    ap.add_argument("--json", help="also save results here")
    ap.add_argument("--sheet", default=str(config.SHEET), help="character sheet PNG")
    a = ap.parse_args()
    track = a.track or a.fixed.rsplit(".", 1)[0] + "_track.json"
    res = measure(a.original, a.fixed, track, find_sheet(a.sheet, a.original))
    if res is None:
        print("no visible face frames in this clip: nothing to measure")
        return
    b, f = res["before"], res["after"]
    print(f"{'metric':32s}{'before':>10s}{'after':>10s}")
    for key, label, stat in [("morph_pct_face_width", "morph, mean (% face width)", "mean"),
                             ("morph_pct_face_width", "morph, worst pair", "worst"),
                             ("flicker", "flicker, mean (0-255)", "mean"),
                             ("eye_hue_error_deg", "eye hue error, mean (deg)", "mean"),
                             ("eye_hue_error_deg", "eye hue error, worst (deg)", "worst"),
                             ("sheet_similarity", "sheet similarity, mean", "mean"),
                             ("sheet_similarity", "sheet similarity, worst", "worst")]:
        print(f"{label:32s}{b[key][stat]:>10}{f[key][stat]:>10}")
    s = res["style_2x"]
    print(f"{'flat-fill ratio (2x)':32s}{s['bicubic_flat_fill']:>10}{s['fixed_flat_fill']:>10}   (bicubic vs fixed)")
    print(f"{'edge sharpness (2x)':32s}{s['bicubic_edge_sharpness']:>10}{s['fixed_edge_sharpness']:>10}   (bicubic vs fixed)")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
