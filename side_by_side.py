"""Original on the left (resized to the output size so both halves match), fixed on the right.

    python side_by_side.py original.mp4 fixed.mp4 out.mp4
"""
import sys

import cv2
import numpy as np

from video_io import read_video, write_video


def label(img, text):
    cv2.putText(img, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main(orig_path, fixed_path, out_path):
    orig, fps = read_video(orig_path)
    fixed, _ = read_video(fixed_path)
    h, w = fixed[0].shape[:2]
    out = []
    for a, b in zip(orig, fixed):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)
        out.append(np.hstack([label(a, "original (bicubic to same size)"), label(b.copy(), "fixed")]))
    write_video(out, out_path, fps)


if __name__ == "__main__":
    main(*sys.argv[1:4])
