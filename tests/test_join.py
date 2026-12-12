"""Joining pieces of one straight line across junctions and scan gaps."""

import cv2
import numpy as np
import pytest

from sample import make_plan
from vectorize_it.pipeline import Settings, vectorize


def canvas(h=400, w=600):
    return np.full((h, w), 255, np.uint8)


def run(img, **kw):
    kw.setdefault("ocr_enabled", False)
    kw.setdefault("deskew", False)
    return vectorize(img, Settings(**kw))


def long_paths(r, min_len=100):
    out = []
    for p in r.paths:
        P = np.vstack([p.points, p.points[:1]]) if p.closed else p.points
        if np.hypot(*np.diff(P, axis=0).T).sum() >= min_len:
            out.append(p)
    return out


def test_crossing_lines_become_two_lines():
    img = canvas()
    cv2.line(img, (50, 200), (550, 200), 0, 2)
    cv2.line(img, (300, 30), (300, 370), 0, 2)
    on = run(img)
    off = run(img, join_junctions=False)
    assert len(on.paths) == 2, [p.points.tolist() for p in on.paths]
    assert len(off.paths) == 4
    assert on.stats["joined"] == 2


def test_t_junction_keeps_stem_separate():
    img = canvas()
    cv2.line(img, (50, 100), (550, 100), 0, 2)
    cv2.line(img, (300, 100), (300, 370), 0, 2)
    r = run(img)
    assert len(r.paths) == 2, [p.points.tolist() for p in r.paths]
    top = max(r.paths, key=lambda p: np.ptp(p.points[:, 0]))
    assert np.ptp(top.points[:, 0]) > 480  # the bar runs straight through


def test_gap_bridging():
    img = canvas()
    cv2.line(img, (50, 200), (290, 200), 0, 2)
    cv2.line(img, (298, 200), (550, 200), 0, 2)  # ~6 px scan gap
    assert len(run(img).paths) == 2
    r = run(img, bridge_gaps_px=10)
    assert len(r.paths) == 1 and r.stats["bridged"] == 1
    assert np.ptp(r.paths[0].points[:, 0]) > 490


def test_gap_too_wide_is_not_bridged():
    img = canvas()
    cv2.line(img, (50, 200), (280, 200), 0, 2)
    cv2.line(img, (300, 200), (550, 200), 0, 2)  # ~18 px
    assert len(run(img, bridge_gaps_px=10).paths) == 2


@pytest.mark.parametrize("second", [
    ((298, 210), (550, 210)),  # parallel but offset sideways
    ((300, 205), (300, 370)),  # perpendicular, end nearby
])
def test_unaligned_ends_are_not_bridged(second):
    img = canvas()
    cv2.line(img, (50, 200), (292, 200), 0, 2)
    cv2.line(img, *second, 0, 2)
    assert len(run(img, bridge_gaps_px=12).paths) == 2


def test_thin_line_not_joined_into_wall():
    img = canvas()
    cv2.line(img, (50, 200), (550, 200), 0, 12)  # wall
    cv2.line(img, (300, 30), (300, 370), 0, 2)  # thin line crossing it
    r = run(img)
    weights = sorted(p.weight for p in long_paths(r))
    assert weights.count("heavy") == 1
    wall = next(p for p in r.paths if p.weight == "heavy")
    assert np.ptp(wall.points[:, 1]) < 2  # the wall stays a straight horizontal line
    thin = [p for p in r.paths if p.weight == "thin"]
    assert len(thin) == 1 and np.ptp(thin[0].points[:, 1]) > 330  # one line straight across


@pytest.fixture(scope="module")
def plan():
    return make_plan()


def test_plan_outer_wall_is_one_closed_loop(plan):
    r = vectorize(plan, Settings(ocr_enabled=False))
    heavy = [p for p in r.paths if p.weight == "heavy"]
    loops = [p for p in heavy if p.closed and len(p.points) == 4]
    assert loops, [p.points.round().tolist() for p in heavy]
    off = vectorize(plan, Settings(ocr_enabled=False, join_junctions=False))
    assert len(r.paths) < len(off.paths) - 8


def test_profile_cut_by_many_lines_keeps_its_shape():
    """A shaped edge (a cornice flare) that many horizontal lines butt into is joined back
    into one line, but its bends must survive: the small cleanups at each junction must not
    add up to a single straight chord."""
    img = canvas(400, 600)
    prof = np.array([[400, 60], [430, 80], [440, 120], [441, 160], [436, 200], [430, 240], [430, 340]])
    cv2.polylines(img, [prof.reshape(-1, 1, 2)], False, 0, 2, cv2.LINE_AA)
    for y in range(70, 340, 18):
        x = float(np.interp(y, prof[:, 1], prof[:, 0]))
        cv2.line(img, (60, y), (int(round(x)), y), 0, 2, cv2.LINE_AA)
    r = run(img)

    from vectorize_it import curves as cv

    pts = []  # the traced linework, curves sampled densely
    for p in r.paths:
        for a, b, k in cv.segments(p.points, p.closed, p.curves):
            bz = cv.path_beziers(a, b, k) if k is not None else None
            pts.append(cv._sample(bz, 64) if bz else np.linspace(a, b, max(2, int(np.hypot(*(b - a))))))
    pts = np.vstack(pts)
    # every bend of the profile is still on the traced linework (curves may round it a little)
    for q in prof[1:-1].astype(float):
        assert np.hypot(*(pts - q).T).min() < 2.5, q
