# Stop the Morph

Stops Kiro's face from morphing in a low-res AI anime clip, keeps the 2D cel-shaded look, and
outputs 2x resolution. One command:

```
python fix.py morph_test_1.mp4 clip1_fixed.mp4
```

No PyTorch, no paid tools. Runs in about 55 seconds for the 4 s clip on a laptop GTX 1650 (4 GB).

## Results (clip 1, face)

All numbers are measured only on frames where the face is visible and sharp (51 frame pairs),
with the same face boxes for every video, after shrinking the 2x output back to 854x480.

| metric | original | upscale only | **this pipeline** |
|---|---|---|---|
| morph, mean (% of face width) | 1.26 | 1.30 | **1.04** |
| morph, worst frame pair | 6.27 | 6.19 | **5.49** |
| flicker, mean colour change (0-255) | 11.8 | 13.6 | **9.7** |
| eye hue error vs sheet purple (degrees) | 35.5 | 34.8 | **21.9** |
| similarity to sheet face (0-1) | 0.42 | 0.50 | 0.49 |
| flat-fill ratio at 2x (cel look, higher = flatter) | 0.21 (bicubic) | 0.29 | 0.29 |
| ink edge sharpness at 2x | 207 (bicubic) | 329 | 289 |

The metric's noise floor (what it reports for a face that only moves rigidly, no morph at all)
is about **0.17** on real frames of this clip, so the 1.26 to 1.04 change is well above noise.

What this says:

* **Upscaling alone makes the morph worse** (flicker 11.8 to 13.6), because the upscaler redraws
  every frame on its own. That matches the brief.
* Against the upscale-only baseline the pipeline cuts mean morph by **20%**, flicker by **28%**,
  and eye colour error by **37%**.
* The eye lock is a trade-off: without it, morph would be 1.01 instead of 1.04, because it
  recolours some frames and not their neighbours. I keep it, since blue eyes are the most
  visible identity break in the clip.
* The cel look survives: fills are much flatter and lines much sharper than a bicubic upscale.
  The stabiliser costs about 12% of the upscaler's edge sharpness (329 to 289). That is the
  price of averaging; see "what did not work".
* The similarity-to-sheet gain comes from the upscaler cleaning colours, not from my fix.

Clip 2 (bonus, face only, 12 visible pairs): mean morph 4.24 to 3.42 (-19%), flicker 17.9 to 16.9.
The worst pair barely moves (19.4 to 19.2), because that pair is a hard head turn.

`docs/figures/face_before_after.jpg` shows frames 38, 40, 46 and 52, original (bicubic) on the
left and fixed on the right.

## How the metric works and why it is fair

**Morph = non-rigid motion of the face between consecutive frames.** For each pair of frames,
dense optical flow says where every face pixel moved. A real head movement (slide, small turn,
getting closer) is a *rigid* motion: one shift + rotation + scale explains all of it. So I fit
that one rigid motion to the flow (RANSAC) and subtract it. What is left over is the face changing
shape: the morph. It is reported as a % of face width so a small far face and a big close face
count the same.

Why it is fair:
1. Same frames, same face boxes, same resolution for every video. Only the pixels differ.
2. Occluded, back-of-head and motion-blurred frames are excluded from both sides, so the fix
   gets no credit for frames it does not touch.
3. It is compared against the "upscale only" baseline as well as the original.

**Checking the metric itself** (`tests/test_pipeline.py`, `experiments/metric_noise_floor.py`):
* on a synthetic face, a pure shift, rotation or scale scores near 0, and an added wobble scores
  clearly higher;
* on real clip frames moved by a known rigid motion of the size seen in the clip, it reports
  0.01 (shift) to 0.24 (4 degree rotation), about 0.17 for a typical mix. That is the noise floor.
  It comes from optical flow under-reading rotation, which I found while testing;
* the eye hue error is partly circular (the eye lock sets the same hue the metric checks), so
  treat it as "the fix did what it says", not as an independent score.

Known weakness: a real expression change (mouth opening) is also non-rigid, so the score can never
reach 0, and a fix that just blurred or froze the face would score *better*. That is exactly what
I saw: plain averaging scored 0.75 but left ghosts (see below). So the morph number is always
read next to the style numbers and a visual check.

The other metrics: **flicker** is the mean colour difference of the face between frames after the
rigid alignment; **eye hue error** is how far iris pixels are from the purple on the sheet;
**sheet similarity** is a hue-saturation histogram match against the sheet's face; **flat-fill
ratio** is the share of face pixels in a near-uniform 5x5 patch (flat cel fills score high,
realistic texture scores low).

## Approach, step by step

1. **Read** the clip (`video_io.py`).
2. **Find Kiro's face** (`detect.py`). An anime face detector (LBP cascade) runs on a 2x copy of
   each frame so 12 px faces are found. It also fires on soft-focus carvings and the torso, so:
   * each candidate gets a "looks like Kiro" score (colour histogram vs the sheet's face);
   * candidates are linked frame to frame into tracks (a face cannot jump more than 0.6x its size);
   * the box is gap-filled and smoothed with a moving average so it does not jitter;
   * every frame is labelled `face`, `blurred` (Laplacian sharpness too low) or `none`.

   On clip 1 that gives face = frames 2-53. That matches what is on screen: after that he covers
   his face, spins (back of head) and whip-pans (motion blur). Those frames are left alone on
   purpose. Pasting a face over his fists would be worse than the morph.
3. **Lock eye colour** (`identity.py`). Frames 36-40 give Kiro blue-grey eyes; the sheet and the
   rest of the clip say purple (`docs/figures/eye_drift_frames_30_to_53.jpg`). Inside the eye band
   of the face box, blue pixels get the sheet's purple hue, then the change grows by one pixel into
   neighbouring non-skin, non-white pixels (the irises are only 3-5 px wide and video compression
   smears their colour into the edge). Brightness is kept, so the iris shading stays.
4. **Upscale 2x** (`upscale.py`) with Real-ESRGAN `realesr-animevideov3`, which is trained on anime
   and keeps flat fills and clean lines.
5. **Stabilise the face** (`stabilize.py`), on the 2x frames. For each face frame t:
   * take the neighbours t-3..t+3 and line each one up with frame t using a **rigid** transform
     only (box-to-box first, then optical flow + RANSAC fit of one similarity transform). Rigid
     alignment removes the real head motion but *not* the morph. (Aligning with the full optical
     flow would copy the morph too and fix nothing.);
   * average them per pixel, weighted by distance in time and by how much each neighbour agrees
     with frame t. A pixel that differs a lot (mouth opening, glove coming in) gets almost no
     weight, so real changes are kept and only the small random wobble averages out;
   * paste it back with a soft-edged ellipse. Since the result is made of the same face from
     nearby frames, colours already match; there is no box or seam.
   * run this twice (each pass is still protected by the trust weight).
6. **Write** the MP4 (H.264 via ffmpeg) and a `_track.json` that `measure.py` reuses.

Why upscale *before* stabilising: I first did it the other way round and the upscaler gave back
most of the wobble, because it redraws each frame independently. Stabilising last means nothing
re-adds wobble afterwards.

## Install and run

Tested on Windows 11, Python 3.11, NVIDIA GTX 1650 4 GB. Real-ESRGAN uses Vulkan, so any recent
GPU works; with no Vulkan driver it falls back to bicubic and prints a warning.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py            # downloads the face detector and Real-ESRGAN (~52 MB)

set CLIP=path\to\Khayaal_Stop_the_Morph\clips\morph_test_1.mp4
python fix.py %CLIP% outputs/clip1_fixed.mp4
python measure.py %CLIP% outputs/clip1_fixed.mp4
python side_by_side.py %CLIP% outputs/clip1_fixed.mp4 outputs/clip1_side_by_side.mp4
python tests/test_pipeline.py     # known-answer tests, no clips needed
```

The character sheet is found automatically if the clips are in the folder layout from the zip
(`clips/` next to `character_sheet/`); otherwise add `--sheet path/to/kiro_character_sheet.png`.
This exact sequence was checked from a clean copy of the repo.

The upscale-only baseline: `python fix.py morph_test_1.mp4 outputs/clip1_upscale_only.mp4 --no-stabilize --no-eye`.
Other switches: `--no-upscale`, `--no-eye`, `--sheet path.png`. Every tunable number is in
`config.py` with a comment.

The clips are not in this repo (they are private); put them anywhere and pass the path.

**Figures:** the `docs/figures/*.jpg` files named below contain frames from the private clips, so
they are not published here. The experiment scripts regenerate them locally from the clips, and
I can share them directly on request.

## Files

| file | what it does |
|---|---|
| `fix.py` | the one command; runs steps 1-6 |
| `config.py` | every tunable number, with the reason for its value |
| `detect.py` | face detection, tracking, frame labels |
| `reference.py` | reads the character sheet: face colour fingerprint, eye hue |
| `identity.py` | eye colour lock |
| `upscale.py` | Real-ESRGAN anime 2x |
| `stabilize.py` | the morph fix |
| `measure.py` | before/after metrics |
| `side_by_side.py` | original left, fixed right |
| `tests/test_pipeline.py` | known-answer tests on synthetic faces: metric, stabiliser, eye lock, tracker |
| `experiments/` | the sweeps, the metric noise floor, and the failed hand attempts |

## Models and libraries

| name | used for | licence |
|---|---|---|
| [lbpcascade_animeface](https://github.com/nagadomi/lbpcascade_animeface) (nagadomi) | anime face detection | MIT |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), model `realesr-animevideov3`, ncnn-vulkan build | 2x upscale | BSD-3-Clause |
| [ncnn](https://github.com/Tencent/ncnn) (inside the Real-ESRGAN build) | GPU inference | BSD-3-Clause |
| [OpenCV](https://opencv.org) | video, cascade, DIS optical flow, RANSAC, image ops | Apache 2.0 |
| [NumPy](https://numpy.org) | arrays | BSD-3-Clause |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | bundled ffmpeg binary for H.264 output | BSD-2-Clause (ffmpeg binary itself: GPL, run as a separate program) |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) Hand Landmarker | bonus experiment only | Apache 2.0 |

## What did not work, and why

* **Stabilising before upscaling.** In my first version (COLOR_SIGMA 18) the stabiliser alone took
  morph from 1.27 to 1.07, but after the upscaler ran on top it was back to 1.17. The upscaler adds
  its own per-frame differences. Fixed by stabilising last.
* **A strict trust weight (COLOR_SIGMA 18).** Almost every neighbour pixel was rejected, so
  frame t kept its own pixels: only -8% morph.
* **A loose or no trust weight.** Best numbers (morph 0.75) but visible ghosts: a see-through glove
  over the face in frame 52 and a doubled mouth in 38-40 (`docs/figures/ghosting.jpg`). This is
  why I do not trust the morph metric alone. 35 with 2 passes was the best setting with no
  visible ghost.
* **A narrow eye-colour rule.** My first rule only recoloured 4-36 pixels per frame and left
  half-blue irises: the iris edges come out pink-violet after video compression, not blue.
  Fixed by growing the recolour from the clearly blue pixels.
* **Detecting the face on the character sheet.** The anime cascade finds a trouser pocket instead.
  The reference face is cropped with a fixed box (`SHEET_FACE_BOX` in config).
* **Colour score alone to reject false detections.** The courtyard sandstone is close to skin
  colour, so a background carving passes. It is caught by the sharpness check instead (score ~20
  vs 400+ for the real face, because the background is soft-focus).
* **Hands (bonus), three attempts on clip 2:**
  1. Glove colour from the sheet: the whole courtyard is warm brown, the mask covers half the
     frame (`docs/figures/hands_colour.jpg`).
  2. Glove colour AND in-focus region AND blob size: most background is gone, but the goggles,
     belt, rope and boots are the same leather (`hands_colour_sharp.jpg`).
  3. MediaPipe Hand Landmarker: finds a hand in only 15 of 97 frames, and about half of those
     are on the face or shoulder (`hands_mediapipe.jpg`). It was trained on real hands and does
     not generalise to gloved cartoon hands.

  Without a reliable hand track, the stabiliser has nothing to work on, so I did not ship a
  hand fix. The stabiliser itself is region-agnostic: given hand boxes it runs unchanged.
* **Feet**: not attempted, same blocker as hands (no detector), plus fast motion blur.

## What I would do with two more weeks

1. **A real anime hand and foot detector.** Label ~300 hand and boot boxes from frames like these
   and fine-tune a small YOLO model. Then the same tracker + stabiliser covers hands and feet.
2. **Keyframe redraw for the worst frames.** The stabiliser only damps wobble; it cannot redraw a
   badly broken frame (frame 54's smeared eye). Redraw 3-4 keyframes with Stable Diffusion
   (anime checkpoint) + ControlNet lineart (keeps pose and expression) + IP-Adapter on the
   character sheet (keeps identity), then carry them to neighbouring frames with optical flow.
3. **Landmark-level identity.** An anime facial landmark model would let me measure and fix
   eye size and jaw shape directly, instead of colour and texture.
4. **Palette lock.** Snap face colours to Kiro's palette from the sheet (lit for the scene).
   It would fix colour drift and make fills flatter at the same time.
5. **A temporally aware upscaler**, or stabilising the upscaler's input and output jointly, to win
   back the 12% edge sharpness the averaging costs.
