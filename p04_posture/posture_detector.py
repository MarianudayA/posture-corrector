"""Project 4 -- Posture Detector.

Watches how you sit and tells you when you have drifted, front view or side
view. Sitting sideways to the camera gives the better signal, because forward
head position is invisible head-on.

    python p04_posture/posture_detector.py
    python p04_posture/posture_detector.py --sound

Sit the way you want to sit and press `c` to calibrate -- absolute angles
depend on camera height and body shape, so the slouch check is measured against
your own good posture rather than a number from a textbook.

Keys:  q / ESC quit  |  c calibrate  |  r reset session  |  s sound  |  d debug
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from posture import (FRONT, SIDE, Baseline, PostureMonitor,  # noqa: E402
                     Thresholds, analyze, issues)

from common.camera import CameraStream  # noqa: E402
from common.hud import (AMBER, FONT, FpsMeter, GREEN, GREY, RED, WHITE, bar, lines, panel,  # noqa: E402
                        save_shot, status_bar, text)
from common.pose import (LEFT_EAR, LEFT_SHOULDER, RIGHT_EAR,  # noqa: E402
                         RIGHT_SHOULDER, PoseTracker)


def beep() -> None:
    """Short alert tone; silently does nothing off Windows."""
    try:
        import winsound

        winsound.Beep(880, 180)
    except Exception:
        pass


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Desk posture detector")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--model", default="pose_landmarker_lite.task",
                    choices=["pose_landmarker_lite.task", "pose_landmarker_full.task",
                             "pose_landmarker_heavy.task"])
    ap.add_argument("--hold", type=float, default=3.0,
                    help="seconds of bad posture before an alert")
    ap.add_argument("--neck", type=float, default=Thresholds.neck)
    ap.add_argument("--torso", type=float, default=Thresholds.torso)
    ap.add_argument("--sound", action="store_true", help="beep on alert")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def draw_posture_guides(frame, pose, metrics) -> None:
    """Draw the lines the verdict is actually based on."""
    shoulder = pose.shoulder_mid
    if metrics.has_torso:
        hip = pose.hip_mid
        cv2.line(frame, (int(hip[0]), int(hip[1])), (int(shoulder[0]), int(shoulder[1])),
                 AMBER, 2, cv2.LINE_AA)
        # Vertical reference from the hip, so the lean is visible, not just numeric.
        cv2.line(frame, (int(hip[0]), int(hip[1])),
                 (int(hip[0]), int(hip[1] - pose.torso_height)), (90, 90, 90), 1, cv2.LINE_AA)

    reach = pose.shoulder_width * 0.6
    if metrics.view == SIDE:
        left, right = pose.vis[LEFT_EAR], pose.vis[RIGHT_EAR]
        ear = pose.pts[LEFT_EAR] if left >= right else pose.pts[RIGHT_EAR]
        sh = pose.pts[LEFT_SHOULDER] if left >= right else pose.pts[RIGHT_SHOULDER]
    else:
        ear = pose.mid(LEFT_EAR, RIGHT_EAR)
        sh = shoulder
    cv2.line(frame, (int(sh[0]), int(sh[1])), (int(ear[0]), int(ear[1])),
             AMBER, 2, cv2.LINE_AA)
    cv2.line(frame, (int(sh[0]), int(sh[1])),
             (int(sh[0]), int(sh[1] - reach)), (90, 90, 90), 1, cv2.LINE_AA)


def main(argv=None) -> int:
    args = parse_args(argv)
    thresholds = Thresholds(neck=args.neck, torso=args.torso)
    monitor = PostureMonitor(bad_hold=args.hold, good_hold=1.0)
    baseline: Baseline | None = None
    debug = args.debug
    sound = args.sound
    fps_meter = FpsMeter()
    flash = ("", 0.0)

    with CameraStream(args.camera, args.width, args.height) as cam, \
            PoseTracker(model=args.model) as tracker:
        window = "Posture Detector"
        if not args.selftest:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        rendered = 0
        while True:
            frame = cam.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]
            now = time.time()
            fps = fps_meter.tick()

            pose = tracker.process(frame)
            metrics = analyze(pose) if pose is not None else None
            problems = issues(metrics, baseline, thresholds) if metrics else []
            alerted = monitor.update(None if metrics is None else not problems, now)
            if alerted and sound:
                beep()

            if pose is not None:
                good = monitor.state != PostureMonitor.BAD
                tracker.draw(frame, pose, GREEN if good else RED, upper_body_only=True)
                if metrics is not None:
                    draw_posture_guides(frame, pose, metrics)

            # -- verdict banner -------------------------------------------
            panel(frame, 0, 0, w, 62, alpha=0.5)
            if metrics is None:
                text(frame, "no body in frame", (16, 40), 0.8, GREY, 2)
            elif problems:
                text(frame, ", ".join(problems).upper(), (16, 40), 0.9, RED, 2)
            else:
                text(frame, "POSTURE OK", (16, 40), 0.9, GREEN, 2)
            if metrics is not None:
                view_note = f"{metrics.view} view"
                tw = cv2.getTextSize(view_note, FONT, 0.6, 1)[0][0]
                text(frame, view_note, (w - tw - 16, 40), 0.6, GREY)
                if metrics.view == FRONT and baseline is None:
                    # First-run prompt: big and centred, so nobody has to know the key already.
                    prompt = "Sit the way you want to sit, then press C"
                    pw = cv2.getTextSize(prompt, FONT, 0.9, 2)[0][0]
                    panel(frame, (w - pw) // 2 - 16, h - 150, pw + 32, 48, alpha=0.65)
                    text(frame, prompt, ((w - pw) // 2, h - 116), 0.9, AMBER, 2)

            # -- measurements ---------------------------------------------
            if metrics is not None:
                rows = [f"neck        {metrics.neck:5.1f} deg  (max {thresholds.neck:.0f})"]
                if metrics.has_torso:
                    rows.append(f"torso lean  {metrics.torso:5.1f} deg"
                                f"  (max {thresholds.torso:.0f})")
                else:
                    rows.append("torso lean  --      (hips out of frame)")
                if metrics.view == FRONT:
                    rows += [
                        f"shoulders   {metrics.shoulder_tilt:5.1f} deg"
                        f"  (max {thresholds.shoulder_tilt:.0f})",
                        f"head tilt   {metrics.head_tilt:5.1f} deg"
                        f"  (max {thresholds.head_tilt:.0f})",
                    ]
                    if baseline is not None:
                        drop = baseline.head_ratio - metrics.head_ratio
                        rows.append(f"head drop   {drop:+5.2f}    (max {thresholds.head_drop:.2f})")
                if debug:
                    rows.append(f"width/head  {metrics.ratio:5.2f}  ({metrics.view})")
                lines(frame, rows, x=16, y=92, scale=0.55, line_h=24, color=WHITE)

            # -- session tally --------------------------------------------
            if monitor.total_seconds > 1:
                bar(frame, 16, h - 78, 260, 12, monitor.good_fraction,
                    color=GREEN if monitor.good_fraction > 0.7 else AMBER)
                text(frame, monitor.summary(), (16, h - 88), 0.5, GREY)

            note, when = flash
            if note and now - when < 1.5:
                text(frame, note, (w // 2 - 100, h // 2), 0.8, GREEN, 2)

            status_bar(frame, fps, f"{monitor.state}   c calibrate   r reset   "
                                   f"s sound[{'on' if sound else 'off'}]")

            rendered += 1
            if args.selftest:
                if rendered >= args.selftest:
                    view = metrics.view if metrics else "none"
                    detail = ""
                    if metrics is not None:
                        detail = (f", neck={metrics.neck:.1f}, tilt={metrics.shoulder_tilt:.1f}"
                                  f", ratio={metrics.ratio:.2f}, hips={metrics.has_torso}")
                    print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                          f"view={view}, state={monitor.state}{detail}")
                    if args.shot:
                        save_shot(args.shot, frame)
                    break
                continue

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c") and metrics is not None:
                baseline = metrics.as_baseline()
                flash = ("calibrated", now)
            if key == ord("r"):
                monitor = PostureMonitor(bad_hold=args.hold, good_hold=1.0)
                flash = ("session reset", now)
            if key == ord("s"):
                sound = not sound
            if key == ord("d"):
                debug = not debug
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    print(monitor.summary())
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
