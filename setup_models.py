"""Download the two model files the pipeline needs into ./models (run once).

    python setup_models.py            # face detector + Real-ESRGAN for this OS
    python setup_models.py --hands    # also the MediaPipe hand model (bonus experiment only)
"""
import io
import os
import platform
import stat
import sys
import urllib.request
import zipfile

import config

CASCADE_URL = "https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml"
ESRGAN_URL = ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
              "realesrgan-ncnn-vulkan-20220424-{os}.zip")
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
            "float16/latest/hand_landmarker.task")


def fetch(url):
    print("downloading", url)
    with urllib.request.urlopen(url) as r:
        return r.read()


def main():
    config.MODELS.mkdir(exist_ok=True)
    if not config.CASCADE.exists():
        config.CASCADE.write_bytes(fetch(CASCADE_URL))

    target = config.MODELS / "realesrgan"
    system = {"Windows": "windows", "Linux": "ubuntu", "Darwin": "macos"}[platform.system()]
    exe = target / ("realesrgan-ncnn-vulkan" + (".exe" if system == "windows" else ""))
    if not exe.exists():
        zipfile.ZipFile(io.BytesIO(fetch(ESRGAN_URL.format(os=system)))).extractall(target)
        if system != "windows":
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IEXEC)

    if "--hands" in sys.argv:
        hand = config.MODELS / "hand_landmarker.task"
        if not hand.exists():
            hand.write_bytes(fetch(HAND_URL))
    print("models ready in", config.MODELS)


if __name__ == "__main__":
    main()
