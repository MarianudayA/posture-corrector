"""Tests for posture measurement and the alert state machine.

Poses are synthesised rather than captured, so each test states exactly which
body geometry it is claiming something about.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "p04_posture"))

from posture import (FRONT, SIDE, UNKNOWN, PostureMonitor, Thresholds,  # noqa: E402
                     analyze, detect_view, issues)

from common.pose import (LEFT_EAR, LEFT_HIP, LEFT_SHOULDER, NOSE,  # noqa: E402
                         RIGHT_EAR, RIGHT_HIP, RIGHT_SHOULDER, Pose)

N_LANDMARKS = 33


def make_pose(points: dict[int, tuple[float, float]], hidden=(), visibility=1.0) -> Pose:
    pts = np.zeros((N_LANDMARKS, 2), dtype=np.float32)
    vis = np.zeros(N_LANDMARKS, dtype=np.float32)
    for idx, xy in points.items():
        pts[idx] = xy
        vis[idx] = 0.0 if idx in hidden else visibility
    return Pose(pts=pts, vis=vis, norm=np.zeros((N_LANDMARKS, 3), dtype=np.float32))


def front_pose(shoulder_dy=0.0, ear_dy=0.0, head_drop=0.0, hips=True, **kw) -> Pose:
    """Someone facing the camera; nudge the arguments to spoil their posture."""
    points = {
        NOSE: (300, 100 + head_drop),
        LEFT_EAR: (340, 110 + head_drop + ear_dy),
        RIGHT_EAR: (260, 110 + head_drop),
        LEFT_SHOULDER: (400, 250 + shoulder_dy),
        RIGHT_SHOULDER: (200, 250),
    }
    if hips:
        points[LEFT_HIP] = (380, 600)
        points[RIGHT_HIP] = (220, 600)
    return make_pose(points, **kw)


def side_pose(ear_forward=0.0, shoulder_forward=0.0, hips=True, **kw) -> Pose:
    """Someone side-on: the shoulders stack up and barely separate."""
    points = {
        NOSE: (350, 100),
        LEFT_EAR: (300 + ear_forward, 120),
        RIGHT_EAR: (295 + ear_forward, 122),
        LEFT_SHOULDER: (300, 250),
        RIGHT_SHOULDER: (282, 252),
    }
    if hips:
        points[LEFT_HIP] = (300 - shoulder_forward, 600)
        points[RIGHT_HIP] = (285 - shoulder_forward, 600)
    return make_pose(points, **kw)


# -- view detection ------------------------------------------------------
def test_facing_the_camera_reads_as_front():
    assert detect_view(front_pose()) == FRONT


def test_sitting_sideways_reads_as_side():
    assert detect_view(side_pose()) == SIDE


def test_missing_upper_body_is_unknown():
    pose = front_pose(hidden=(NOSE, LEFT_SHOULDER, RIGHT_SHOULDER))
    assert detect_view(pose) == UNKNOWN
    assert analyze(pose) is None


def test_view_survives_distance_from_the_camera():
    """Sitting further away scales every coordinate; the view must not change."""
    near = front_pose()
    far = Pose(pts=near.pts * 0.4, vis=near.vis, norm=near.norm)
    assert detect_view(far) == FRONT


# -- hips out of frame ---------------------------------------------------
def test_hips_under_the_desk_still_gives_a_reading():
    """The common desk case: only head and shoulders are ever visible."""
    metrics = analyze(front_pose(hips=False))
    assert metrics is not None
    assert metrics.has_torso is False
    assert metrics.view == FRONT


def test_torso_lean_is_not_judged_without_hips():
    metrics = analyze(front_pose(hips=False))
    metrics.torso = 45.0    # nonsense value, since the hips were never seen
    assert "leaning" not in issues(metrics)


def test_torso_lean_is_judged_when_hips_are_visible():
    pose = front_pose()
    pose.pts[LEFT_HIP] = (200, 600)     # hips well off to one side of the shoulders
    pose.pts[RIGHT_HIP] = (40, 600)
    metrics = analyze(pose)
    assert metrics.has_torso
    assert "leaning" in issues(metrics)


# -- front view ----------------------------------------------------------
def test_upright_front_posture_has_no_issues():
    assert issues(analyze(front_pose())) == []


def test_uneven_shoulders_are_flagged():
    metrics = analyze(front_pose(shoulder_dy=60))
    assert "shoulders uneven" in issues(metrics)


def test_tilted_head_is_flagged():
    metrics = analyze(front_pose(ear_dy=40))
    assert "head tilted" in issues(metrics)


def test_slouching_needs_a_baseline():
    """Head height alone means nothing until you say what good looks like."""
    upright = analyze(front_pose())
    slumped = analyze(front_pose(head_drop=60))
    assert "slouching" not in issues(slumped)
    assert "slouching" in issues(slumped, baseline=upright.as_baseline())


def test_small_head_movement_is_not_slouching():
    upright = analyze(front_pose())
    fidget = analyze(front_pose(head_drop=8))
    assert "slouching" not in issues(fidget, baseline=upright.as_baseline())


def test_head_ratio_is_scale_invariant():
    """Leaning closer to the camera must not read as sitting up straighter."""
    near = analyze(front_pose())
    far_pose = front_pose()
    far_pose.pts *= 0.5
    far = analyze(far_pose)
    assert far.head_ratio == pytest.approx(near.head_ratio, abs=0.02)


# -- side view -----------------------------------------------------------
def test_upright_side_posture_has_no_issues():
    assert issues(analyze(side_pose())) == []


def test_forward_head_is_flagged_from_the_side():
    metrics = analyze(side_pose(ear_forward=140))
    assert metrics.view == SIDE
    assert metrics.neck > Thresholds().neck
    assert "head forward" in issues(metrics)


def test_side_view_ignores_shoulder_tilt():
    """Edge-on shoulders are nearly coincident, so their tilt is meaningless."""
    metrics = analyze(side_pose())
    assert issues(metrics) == []


# -- monitor -------------------------------------------------------------
def test_brief_slump_does_not_alert():
    m = PostureMonitor(bad_hold=3.0, good_hold=1.0)
    m.update(True, now=0.0)
    assert m.update(False, now=1.0) is False
    assert m.update(False, now=2.5) is False
    assert m.state != PostureMonitor.BAD


def test_sustained_slump_alerts_once():
    m = PostureMonitor(bad_hold=3.0, good_hold=1.0)
    m.update(False, now=0.0)
    assert m.update(False, now=3.1) is True
    assert m.state == PostureMonitor.BAD
    for t in (4.0, 5.0, 10.0):
        assert m.update(False, now=t) is False
    assert m.alerts == 1


def test_straightening_up_clears_the_alert_then_can_alert_again():
    m = PostureMonitor(bad_hold=2.0, good_hold=1.0)
    m.update(False, now=0.0)
    m.update(False, now=2.1)
    assert m.state == PostureMonitor.BAD

    m.update(True, now=3.0)
    m.update(True, now=4.1)
    assert m.state == PostureMonitor.GOOD

    m.update(False, now=5.0)
    assert m.update(False, now=7.1) is True
    assert m.alerts == 2


def test_one_bad_frame_does_not_break_a_good_streak():
    m = PostureMonitor(bad_hold=3.0, good_hold=1.0)
    m.update(True, now=0.0)
    m.update(True, now=1.1)
    assert m.state == PostureMonitor.GOOD
    m.update(False, now=1.2)     # a flicker
    m.update(True, now=1.3)
    assert m.state == PostureMonitor.GOOD


def test_empty_chair_pauses_the_tally():
    """Walking away must not accrue hours of imaginary good posture."""
    m = PostureMonitor(bad_hold=1.0, good_hold=1.0)
    m.update(True, now=0.0)
    m.update(True, now=1.1)
    m.update(True, now=2.0)
    banked = m.good_seconds
    assert banked > 0

    m.update(None, now=60.0)
    m.update(None, now=120.0)
    assert m.good_seconds == pytest.approx(banked)


def test_summary_reports_the_split():
    m = PostureMonitor(bad_hold=0.5, good_hold=0.5)
    m.update(True, now=0.0)
    m.update(True, now=1.0)      # -> GOOD
    m.update(True, now=4.0)      # +3s good
    assert m.good_seconds == pytest.approx(3.0)
    assert "good posture" in m.summary()
