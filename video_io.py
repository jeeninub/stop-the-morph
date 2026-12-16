"""Read a video into a list of frames, and write frames back out as H.264 MP4."""
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg

import config


def read_video(path):
    """Return (frames, fps). Each frame is a BGR uint8 numpy array (OpenCV's channel order)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def clip_box(box, shape):
    """Integer (x0, y0, x1, y1) of a float (x, y, w, h) box, clipped to the frame.
    Without this, a box poking past the left/top edge gives negative indices, and numpy
    slicing would silently wrap around to the other side of the image."""
    H, W = shape[:2]
    x, y, w, h = box
    x0, y0 = int(min(max(round(x), 0), W - 1)), int(min(max(round(y), 0), H - 1))
    x1, y1 = int(min(max(round(x + w), x0 + 1), W)), int(min(max(round(y + h), y0 + 1), H))
    return x0, y0, x1, y1


def write_video(frames, path, fps):
    """Pipe raw frames into ffmpeg so the MP4 plays everywhere (H.264, yuv420p)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        # yuv420p needs even width and height: pad odd sizes by one pixel
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-crf", str(config.CRF), "-preset", "slow", "-pix_fmt", "yuv420p",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed while writing " + str(path))
