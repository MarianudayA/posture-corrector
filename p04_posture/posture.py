"""Posture measurement and scoring.

Three things make desk-posture detection awkward, and all three are handled
here rather than in the camera loop.

The camera might see you from the front or from the side, and the useful
measurements differ: from the side you can see forward head and torso lean;
from the front you can only see shoulder and head tilt, plus how far your head
has sunk relative to a baseline. So the view is detected and the checks follow.

Your hips are usually under the desk, out of frame. Everything therefore
degrades to what is actually visible: torso lean is reported only when the hips
are, and the scale reference is your shoulder width, which is always in view
and barely changes when you slump.

And posture is not a per-frame fact. Leaning forward for a second to read
something is fine; doing it for a minute is not. `PostureMonitor` turns a
stream of per-frame verdicts into a state that only changes when a posture
persists.
"""

from __future__ import annotations

from dataclasses import dataclass

from common.geometry import distance, inclination, signed_tilt_magnitude
from common.pose import (LEFT_EAR, LEFT_HIP, LEFT_SHOULDER, NOSE, RIGHT_EAR,
                         RIGHT_HIP, RIGHT_SHOULDER, Pose)

FRONT, SIDE, UNKNOWN = "front", "side", "unknown"

# Shoulders seen edge-on project to a narrow line, while the nose-to-shoulder
# span barely changes with rotation -- so their ratio separates the two views
# without needing the hips.
SIDE_VIEW_RATIO = 0.95
HIP_VISIBILITY = 0.5
UPPER_VISIBILITY = 0.5


@dataclass
class Thresholds:
    """Where acceptable posture ends. Degrees, except `head_drop`."""

    neck: float = 40.0          # side view: head in front of the shoulder
    torso: float = 12.0         # torso leaning off vertical (needs hips in frame)
    shoulder_tilt: float = 7.0  # front view: one shoulder higher than the other
    head_tilt: float = 9.0      # front view: head cocked to one side
    head_drop: float = 0.10     # front view: head sunk, in shoulder-widths


@dataclass
class Baseline:
    """A snapshot of your own good posture, captured on demand.

    Absolute angles vary with camera height and body shape, so the front-view
    slouch check only means anything relative to a posture you called good.
    """

    view: str
    neck: float
    torso: float
    head_ratio: float


@dataclass
class Metrics:
    """Everything measurable about one frame of posture."""

    view: str
    neck: float = 0.0
    torso: float = 0.0
    shoulder_tilt: float = 0.0
    head_tilt: float = 0.0
    head_ratio: float = 0.0
    ratio: float = 0.0            # shoulder width over head span, for the view call
    has_torso: bool = False       # False when the hips are out of frame

    def as_baseline(self) -> Baseline:
        return Baseline(view=self.view, neck=self.neck, torso=self.torso,
                        head_ratio=self.head_ratio)


def head_span(pose: Pose) -> float:
    """Nose-to-shoulders distance: a scale that survives turning sideways."""
    return distance(pose.pts[NOSE], pose.shoulder_mid) or 1.0


def detect_view(pose: Pose) -> str:
    """Front or side, from how wide the shoulders project."""
    if not pose.visible(NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, threshold=UPPER_VISIBILITY):
        return UNKNOWN
    return SIDE if pose.shoulder_width / head_span(pose) < SIDE_VIEW_RATIO else FRONT


def has_hips(pose: Pose) -> bool:
    return pose.visible(LEFT_HIP, RIGHT_HIP, threshold=HIP_VISIBILITY)


def analyze(pose: Pose) -> Metrics | None:
    """Measure one frame, or None if too little of the upper body is visible."""
    view = detect_view(pose)
    if view == UNKNOWN:
        return None

    shoulder = pose.shoulder_mid
    scale = pose.shoulder_width or head_span(pose)
    metrics = Metrics(view=view, ratio=pose.shoulder_width / head_span(pose),
                      has_torso=has_hips(pose))
    if metrics.has_torso:
        metrics.torso = inclination(pose.hip_mid, shoulder)

    if view == SIDE:
        # Use whichever profile the camera can actually see.
        left, right = pose.vis[LEFT_EAR], pose.vis[RIGHT_EAR]
        ear = pose.pts[LEFT_EAR] if left >= right else pose.pts[RIGHT_EAR]
        sh = pose.pts[LEFT_SHOULDER] if left >= right else pose.pts[RIGHT_SHOULDER]
        metrics.neck = inclination(sh, ear)
        metrics.head_ratio = float(sh[1] - ear[1]) / head_span(pose)
        return metrics

    ear_mid = pose.mid(LEFT_EAR, RIGHT_EAR)
    metrics.neck = inclination(shoulder, ear_mid)
    metrics.shoulder_tilt = signed_tilt_magnitude(pose.pts[LEFT_SHOULDER],
                                                  pose.pts[RIGHT_SHOULDER])
    metrics.head_tilt = signed_tilt_magnitude(pose.pts[LEFT_EAR], pose.pts[RIGHT_EAR])
    # How high the head rides above the shoulders, in shoulder-widths. Slumping
    # pulls the head down and shrinks this, while shoulder width itself hardly
    # moves -- which is what makes it a usable yardstick.
    metrics.head_ratio = float(shoulder[1] - ear_mid[1]) / scale
    return metrics


def issues(metrics: Metrics, baseline: Baseline | None = None,
           thresholds: Thresholds | None = None) -> list[str]:
    """Everything wrong with this frame's posture, in plain words."""
    t = thresholds or Thresholds()
    found: list[str] = []

    if metrics.view == SIDE:
        if metrics.neck > t.neck:
            found.append("head forward")
        if metrics.has_torso and metrics.torso > t.torso:
            found.append("leaning")
        return found

    if metrics.shoulder_tilt > t.shoulder_tilt:
        found.append("shoulders uneven")
    if metrics.head_tilt > t.head_tilt:
        found.append("head tilted")
    if metrics.has_torso and metrics.torso > t.torso:
        found.append("leaning")
    if (baseline is not None and baseline.view == FRONT
            and metrics.head_ratio < baseline.head_ratio - t.head_drop):
        found.append("slouching")
    return found


class PostureMonitor:
    """Turns per-frame verdicts into a stable state, and keeps the tally.

    Both directions need holding: a moment of bad posture should not raise an
    alarm, and straightening up for one frame should not clear one.
    """

    GOOD, BAD, WAITING = "good", "bad", "waiting"

    def __init__(self, bad_hold: float = 3.0, good_hold: float = 1.0):
        self.bad_hold = bad_hold
        self.good_hold = good_hold
        self.state = self.WAITING
        self.good_seconds = 0.0
        self.bad_seconds = 0.0
        self.alerts = 0
        self._candidate: str | None = None
        self._since = 0.0
        self._last_update: float | None = None

    def update(self, ok: bool | None, now: float) -> bool:
        """Feed one frame. Returns True on the frame an alert starts.

        `ok` is None when no body is visible, which pauses the tally rather
        than counting the empty chair as good posture.
        """
        elapsed = 0.0 if self._last_update is None else max(0.0, now - self._last_update)
        self._last_update = now

        if ok is None:
            self._candidate = None
            return False

        if self.state == self.GOOD:
            self.good_seconds += elapsed
        elif self.state == self.BAD:
            self.bad_seconds += elapsed

        target = self.GOOD if ok else self.BAD
        if target != self._candidate:
            self._candidate = target
            self._since = now
            return False

        if target == self.state:
            return False

        hold = self.good_hold if target == self.GOOD else self.bad_hold
        if now - self._since < hold:
            return False

        self.state = target
        if target == self.BAD:
            self.alerts += 1
            return True
        return False

    @property
    def total_seconds(self) -> float:
        return self.good_seconds + self.bad_seconds

    @property
    def good_fraction(self) -> float:
        total = self.total_seconds
        return self.good_seconds / total if total > 0 else 0.0

    def summary(self) -> str:
        if self.total_seconds < 1:
            return "not enough data"
        return (f"{self.good_fraction * 100:.0f}% good posture over "
                f"{self.total_seconds / 60:.1f} min, {self.alerts} alerts")
