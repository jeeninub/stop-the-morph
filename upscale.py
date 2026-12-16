"""2x upscale with Real-ESRGAN's anime video model (realesr-animevideov3, BSD-3-Clause).

Why this model: it was trained on anime frames, so it sharpens ink lines and keeps colour fills
flat. Photo upscalers and face restorers (GFPGAN, CodeFormer) add skin pores and realistic eyes,
which the brief counts as a failure.

Why the ncnn-vulkan build: it is a single .exe that runs on any GPU through Vulkan (here a
4 GB GTX 1650), needs no PyTorch install, and falls back to CPU (-g -1) if there is no GPU.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2

import config


def upscale_frames(frames, scale=config.SCALE):
    exe = Path(config.UPSCALER)
    if not exe.exists():
        print(f"  upscaler not found at {exe}; falling back to bicubic (NOT anime-aware)")
        return [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) for f in frames]
    config.TMP_DIR.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="upscale_", dir=config.TMP_DIR))
    src, dst = tmp / "in", tmp / "out"
    src.mkdir(), dst.mkdir()
    try:
        for i, f in enumerate(frames):
            cv2.imwrite(str(src / f"{i:05d}.png"), f)
        cmd = [str(exe), "-i", str(src), "-o", str(dst), "-n", config.UPSCALER_MODEL,
               "-s", str(scale), "-f", "png", "-m", str(exe.parent / "models")]
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:   # e.g. no Vulkan driver on the machine
            print("  WARNING: Real-ESRGAN failed, falling back to bicubic (NOT anime-aware):")
            print("  " + result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "")
            return [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) for f in frames]
        return [cv2.imread(str(dst / f"{i:05d}.png")) for i in range(len(frames))]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
