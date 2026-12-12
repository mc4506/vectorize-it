"""Carved ornament as splines: freeform detail is smoothed, architecture keeps its geometry."""

import math

import cv2
import numpy as np
import pytest

from sample import make_plan
from vectorize_it import curves as cv
from vectorize_it.pipeline import Settings, vectorize


def scroll(cx, cy, a, b, turns, phase=0.0, n=200):
    """Points of a spiral r = a + b*theta: a scroll."""
    th = np.linspace(0, 2 * math.pi * turns, n)
    r = a + b * th
    return np.stack([cx + r * np.cos(th + phase), cy + r * np.sin(th + phase)], axis=1)


def wave(x0, y0, x1, amp, periods, n=200):
    x = np.linspace(x0, x1, n)
    return np.stack([x, y0 + amp * np.sin((x - x0) / (x1 - x0) * periods * 2 * math.pi)], axis=1)


def make_sheet():
    """A carved panel (scrolls and a wavy vine) inside a rectangular frame, beside a
    railing of plain bars."""
    img = np.full((420, 760), 255, np.uint8)
    curves = [
        scroll(150, 160, 6, 6, 1.6),
        scroll(290, 160, 6, 6, 1.6, phase=math.pi),
        wave(90, 244, 350, 14, 2),  # a vine winding under the scrolls
    ]
    for c in curves:
        cv2.polylines(img, [c.round().astype(np.int32).reshape(-1, 1, 2)], False, 0, 2, cv2.LINE_AA)
    cv2.rectangle(img, (60, 90), (380, 300), 0, 2)  # the panel's frame
    for x in range(470, 700, 14):  # a railing: dense, but on the grid
        cv2.line(img, (x, 120), (x, 300), 0, 2)
    cv2.line(img, (460, 120), (710, 120), 0, 2)
    cv2.line(img, (460, 300), (710, 300), 0, 2)
    return img, curves


def sampled(paths, only=None):
    pts = []
    for p in paths:
        for a, b, k in cv.segments(p.points, p.closed, p.curves):
            if only is not None and not isinstance(k, only):
                continue
            bz = cv.path_beziers(a, b, k) if k is not None else None
            pts.append(cv._sample(bz, 48) if bz else np.linspace(a, b, max(2, int(np.hypot(*(b - a))))))
    return np.vstack(pts) if pts else np.zeros((0, 2))


@pytest.fixture(scope="module")
def sheet():
    return make_sheet()


def run(img, **kw):
    kw.setdefault("ocr_enabled", False)
    kw.setdefault("deskew", False)
    kw.setdefault("enlarge", "1")
    return vectorize(img, Settings(**kw))


def test_off_by_default(sheet):
    img, _ = sheet
    r = run(img)
    assert r.stats["splines"] == 0 and r.stats["ornament_regions"] == 0


@pytest.mark.parametrize("enlarge", ["1", "2"])
def test_ornament_becomes_smooth_splines(sheet, enlarge):
    img, drawn = sheet
    r = run(img, ornament_splines=True, enlarge=enlarge)
    assert r.stats["ornament_regions"] >= 1
    spl = sampled(r.paths, cv.Spline)
    assert len(spl), "no splines"
    # the splines lie on the drawn curves...
    ref = np.vstack(drawn)
    d = np.array([np.hypot(*(ref - q).T).min() for q in spl[::3]])
    assert np.percentile(d, 95) < 2.0, np.percentile(d, 95)
    # ...and cover most of them
    cov = np.array([np.hypot(*(spl - q).T).min() for q in ref[::4]])
    assert (cov < 2.5).mean() > 0.7, (cov < 2.5).mean()


def test_frame_and_railing_stay_straight(sheet):
    img, _ = sheet
    r = run(img, ornament_splines=True)
    for p in r.paths:
        for a, b, k in cv.segments(p.points, p.closed, p.curves):
            if not isinstance(k, cv.Spline):
                continue
            for q in cv._sample(cv.spline_beziers(k.fit), 16):
                on_frame = (abs(q[0] - 60) < 3 or abs(q[0] - 380) < 3 or abs(q[1] - 90) < 3 or abs(q[1] - 300) < 3) \
                    and 57 <= q[0] <= 383 and 87 <= q[1] <= 303
                assert not on_frame, f"spline on the frame at {q.round(1)}"
                assert q[0] < 450, f"spline on the railing at {q.round(1)}"
    # the frame's corners are still exact corners
    P = np.vstack([p.points for p in r.paths])
    for c in ([60, 90], [380, 90], [60, 300], [380, 300]):
        assert np.hypot(*(P - c).T).min() < 2.0, c


def test_plain_architecture_is_untouched():
    # (OCR is off here, so the plan's "LIVING" label is traced as linework: lettering is
    # freeform and may be smoothed. Everything else must come out exactly as before.)
    plan = make_plan()
    off = vectorize(plan, Settings(ocr_enabled=False))
    on = vectorize(plan, Settings(ocr_enabled=False, ornament_splines=True))

    def outside_label(r):
        return [p for p in r.paths if not ((p.points[:, 0] > 370).all() and (p.points[:, 0] < 560).all()
                                           and (p.points[:, 1] > 400).all() and (p.points[:, 1] < 490).all())]

    a, b = outside_label(off), outside_label(on)
    assert len(a) == len(b)
    for p, q in zip(a, b):
        assert np.allclose(p.points, q.points) and p.curves.keys() == q.curves.keys()
