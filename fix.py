"""Stop the Morph: one command from a morphing clip to a stable, 2x, still-cel-shaded clip.

    python fix.py input.mp4 output.mp4

Pipeline:
  1. read the video
  2. find and track Kiro's face; label each frame face / blurred / none   (detect.py)
  3. lock eye colour to the character sheet                                (identity.py)
  4. 2x upscale with an anime-trained model                                (upscale.py)
  5. rebuild each face from rigidly aligned neighbours, on the 2x frames   (stabilize.py)
  6. write MP4, plus a JSON with the track so measure.py can reuse it

Why stabilise AFTER upscaling: the upscaler redraws every frame on its own, which adds back
small frame-to-frame differences. Stabilising last means nothing re-adds wobble afterwards.
(Measured: stabilise-then-upscale lost most of the gain.)
"""
import argparse
import json
import time
from collections import Counter

import config
from detect import track_faces
from identity import fix_eye_color
from reference import Reference, find_sheet
from stabilize import stabilize_faces
from upscale import upscale_frames
from video_io import read_video, write_video


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--sheet", default=str(config.SHEET), help="character sheet PNG")
    ap.add_argument("--no-upscale", action="store_true", help="skip the upscale (quick experiments)")
    ap.add_argument("--no-stabilize", action="store_true", help="skip the morph fix (for the baseline)")
    ap.add_argument("--no-eye", action="store_true", help="skip the eye colour lock (for ablation)")
    args = ap.parse_args()
    t0 = time.time()

    frames, fps = read_video(args.input)
    print(f"[1/5] read {len(frames)} frames, {frames[0].shape[1]}x{frames[0].shape[0]} @ {fps:g} fps")

    ref = Reference(find_sheet(args.sheet, args.input))
    boxes, labels = track_faces(frames, ref)
    print(f"[2/5] face labels: {dict(Counter(labels))}")

    changed = 0
    if config.FIX_EYE_COLOR and not args.no_eye:
        for t, lab in enumerate(labels):
            if lab == "face":
                frames[t], n = fix_eye_color(frames[t], boxes[t], ref.eye_hue)
                changed += n
    print(f"[3/5] eye colour lock: {changed} pixels moved to sheet purple (hue {ref.eye_hue})")

    scale = 1 if args.no_upscale else config.SCALE
    if scale > 1:
        frames = upscale_frames(frames, scale)
    print(f"[4/5] upscaled to {frames[0].shape[1]}x{frames[0].shape[0]}")

    if not args.no_stabilize:
        for _ in range(config.PASSES):
            frames = stabilize_faces(frames, boxes * scale, labels)   # boxes were found at 1x
    print(f"[5/5] stabilised {0 if args.no_stabilize else labels.count('face')} face frames "
          f"(window +-{config.WINDOW}, {config.PASSES} passes)")

    write_video(frames, args.output, fps)
    track = {"labels": labels, "boxes": [[None if v != v else float(v) for v in b] for b in boxes]}
    with open(args.output.rsplit(".", 1)[0] + "_track.json", "w") as f:
        json.dump(track, f)
    print(f"done in {time.time() - t0:.1f}s -> {args.output}")


if __name__ == "__main__":
    main()
