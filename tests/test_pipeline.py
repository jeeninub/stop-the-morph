"""Known-answer tests on synthetic cel-style faces (no clips needed).

    python tests/test_pipeline.py        (or: pytest tests/)

The point: before trusting the metric and the fix on the real clip, check them where we KNOW the
answer. A face that only moves rigidly must score ~0 morph; the same face with a wobble added
must score clearly higher; the stabiliser must reduce a wobble and must not damage a still face.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from detect import link_tracks  # noqa: E402
from identity import fix_eye_color  # noqa: E402
from measure import pair_residuals  # noqa: E402
from stabilize import stabilize_faces  # noqa: E402

H, W = 240, 320
BOX = np.array([130.0, 80.0, 60.0, 60.0])      # x, y, w, h of the synthetic face


def draw_face(eye_bgr=(200, 60, 140)):
    """A flat-colour 'anime' face with ink outlines on a busy background (flow needs texture)."""
    rng = np.random.default_rng(0)
    img = np.full((H, W, 3), (150, 190, 215), np.uint8)
    for _ in range(60):                             # background blocks
        x, y = rng.integers(0, W), rng.integers(0, H)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 12, int(y) + 8), tuple(int(c) for c in rng.integers(60, 200, 3)), -1)
    c = (160, 110)
    cv2.ellipse(img, c, (32, 38), 0, 0, 360, (150, 185, 235), -1)   # skin
    cv2.ellipse(img, c, (32, 38), 0, 0, 360, (30, 30, 40), 2)       # outline
    for ex in (147, 173):
        cv2.circle(img, (ex, 103), 6, (255, 255, 255), -1)
        cv2.circle(img, (ex, 103), 4, eye_bgr, -1)
        cv2.circle(img, (ex, 103), 6, (30, 30, 40), 1)
    cv2.line(img, (150, 128), (170, 128), (40, 40, 120), 2)          # mouth
    cv2.line(img, (160, 110), (158, 118), (40, 60, 120), 1)          # nose
    return img


def rigid(img, dx=0.0, dy=0.0, angle=0.0, scale=1.0):
    m = cv2.getRotationMatrix2D((160, 110), angle, scale)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def wobble(img, amp, seed):
    """Smooth random non-rigid warp inside the face only: a stand-in for AI morphing."""
    rng = np.random.default_rng(seed)
    field = rng.normal(0, 1, (2, 6, 6)).astype(np.float32)
    fx = cv2.resize(field[0], (W, H), interpolation=cv2.INTER_CUBIC) * amp
    fy = cv2.resize(field[1], (W, H), interpolation=cv2.INTER_CUBIC) * amp
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    inside = ((xx - 160) / 40) ** 2 + ((yy - 110) / 46) ** 2 < 1
    fx, fy = fx * inside, fy * inside
    return cv2.remap(img, xx + fx, yy + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_metric_ignores_rigid_motion():
    """Per-frame-sized rigid motion must score near 0. (Big rotations on this very flat synthetic
    face leave ~0.6 because optical flow under-reads rotation inside flat fills; on real clip
    frames the same check gives a floor of ~0.17, see experiments/metric_noise_floor.py.)"""
    face = draw_face()
    for kw in (dict(dx=3, dy=-2), dict(angle=1.5), dict(scale=1.03), dict(dx=2, dy=-1, angle=1.5, scale=1.02)):
        morph, _ = pair_residuals(face, BOX, rigid(face, **kw), BOX)
        assert morph < 0.4, f"rigid motion {kw} should score ~0 morph, got {morph:.3f}"


def test_metric_sees_wobble():
    face = draw_face()
    rigid_only, _ = pair_residuals(face, BOX, rigid(face, dx=3, angle=4), BOX)
    wobbled, _ = pair_residuals(face, BOX, wobble(rigid(face, dx=3, angle=4), 2.0, 1), BOX)
    assert wobbled > 2 * rigid_only + 0.5, f"wobble {wobbled:.3f} should be well above rigid {rigid_only:.3f}"


def test_stabilizer_keeps_still_face():
    face = draw_face()
    frames = [face.copy() for _ in range(7)]
    out = stabilize_faces(frames, np.tile(BOX, (7, 1)), ["face"] * 7)
    err = np.abs(out[3].astype(int) - face.astype(int)).max()
    assert err <= 2, f"a perfectly still face must come back unchanged, max error {err}"


def test_stabilizer_reduces_wobble_on_moving_face():
    face = draw_face()
    n = 9
    frames = [wobble(rigid(face, dx=1.5 * t, dy=-1.0 * t), 1.5, seed=t) for t in range(n)]
    boxes = np.array([BOX + [1.5 * t, -1.0 * t, 0, 0] for t in range(n)])
    labels = ["face"] * n
    out = frames
    for _ in range(config.PASSES):
        out = stabilize_faces(out, boxes, labels)

    def mean_morph(v):
        return np.mean([pair_residuals(v[t], boxes[t], v[t + 1], boxes[t + 1])[0] for t in range(2, n - 3)])

    before, after = mean_morph(frames), mean_morph(out)
    assert after < 0.8 * before, f"stabiliser should cut morph by 20%+: {before:.3f} -> {after:.3f}"


def test_eye_fix_turns_blue_purple_and_leaves_skin():
    face = draw_face(eye_bgr=(170, 120, 90))        # dull blue-grey iris, like frames 36-40
    out, n = fix_eye_color(face, BOX, 140)
    assert n > 0, "blue irises should be found"
    hue = cv2.cvtColor(out[103:104, 147:148], cv2.COLOR_BGR2HSV)[0, 0, 0]
    assert abs(int(hue) - 140) <= 3, f"iris hue should become 140, got {hue}"
    assert np.array_equal(out[120, 145], face[120, 145]), "skin pixel must not change"


def test_tracker_keeps_face_and_static_decoy_apart():
    cands = []
    for t in range(10):
        cands.append([(100 + 4 * t, 50.0, 30.0, 30.0, 0.6),   # moving face
                      (300.0, 200.0, 30.0, 30.0, 0.6)])     # static decoy far away
    tracks = link_tracks(cands)
    long_tracks = [tr for tr in tracks if len(tr) == 10]
    assert len(long_tracks) == 2, "should give exactly two full-length tracks"
    xs = sorted(tr[9][0] for tr in long_tracks)
    assert xs == [136, 300.0], f"tracks got mixed up: {xs}"


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                failed += 1
                print("FAIL", name, "-", e)
    sys.exit(1 if failed else 0)
