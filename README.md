# Posture Corrector

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/posture-corrector.git
cd posture-corrector
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py pose_landmarker_lite.task
python p04_posture/posture_detector.py
```

Tests: `pip install pytest && pytest -q`

## About

Watches how you sit and tells you when you have drifted, front view or side
view. Sitting sideways to the camera gives the better signal, because forward
head position is invisible head-on.

    python p04_posture/posture_detector.py
    python p04_posture/posture_detector.py --sound

Sit the way you want to sit and press `c` to calibrate — absolute angles
depend on camera height and body shape, so the slouch check is measured against
your own good posture rather than a number from a textbook.

Keys:  q / ESC quit  |  c calibrate  |  r reset session  |  s sound  |  d debug

## The interface

<img src="p04_posture/output/ui.png" width="640" alt="Project 4 — Posture Detector on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## Run

```
python p04_posture/posture_detector.py
```

<details><summary>Options</summary>

```
usage: posture_detector.py [-h] [--camera CAMERA] [--width WIDTH]
                           [--height HEIGHT]
                           [--model {pose_landmarker_lite.task,pose_landmarker_full.task,pose_landmarker_heavy.task}]
                           [--hold HOLD] [--neck NECK] [--torso TORSO]
                           [--sound] [--debug] [--selftest N] [--shot PATH]

Desk posture detector

options:
  -h, --help            show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --model {pose_landmarker_lite.task,pose_landmarker_full.task,pose_landmarker_heavy.task}
  --hold HOLD           seconds of bad posture before an alert
  --neck NECK
  --torso TORSO
  --sound               beep on alert
  --debug
  --selftest N
  --shot PATH           save one composed frame, overlay included, to PATH and
                        exit
```

</details>

## Files

| File | Role |
| --- | --- |
| `posture.py` | Posture measurement and scoring |
| `posture_detector.py` | Project 4 — Posture Detector |

---

Part of [cv-lab](../README.md), which covers setup,
the shared `common/` toolkit and the test suite.

## License

MIT — see [LICENSE](LICENSE).
