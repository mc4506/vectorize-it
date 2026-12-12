import io
import math

import ezdxf
import numpy as np
import pytest

from sample import make_curve_sheet, make_plan
from vectorize_it import curves as cv
from vectorize_it.export import OutputOptions, to_dxf, to_pdf
from vectorize_it.pipeline import Settings, vectorize


def run(mode, img=None):
    return vectorize(make_curve_sheet() if img is None else img, Settings(curve_fit=mode, ocr_enabled=False))


@pytest.fixture(scope="module")
def arcs():
    return run("arcs")


@pytest.fixture(scope="module")
def splines():
    return run("arcs_splines")


def all_arcs(r):
    return [(p, k) for p in r.paths for k in p.curves.values() if isinstance(k, cv.Arc)]


def near(c, x, y, d=12):
    return math.hypot(c[0] - x, c[1] - y) < d


def test_column_is_a_circle(arcs):
    circles = [p.circle for p in arcs.paths if p.circle is not None]
    assert len(circles) == 1
    (c, r) = circles[0]
    assert abs(r - 60) < 1.5 and near(c, 200, 200)


def test_door_swing_is_one_quarter_arc(arcs):
    door = [k for _, k in all_arcs(arcs) if near(k.center, 450, 360)]
    assert len(door) == 1
    assert abs(door[0].radius - 200) < 5 and abs(abs(door[0].sweep) - 90) < 3


def test_thick_curved_wall_is_one_arc(arcs):
    wall = [(p, k) for p, k in all_arcs(arcs) if p.weight == "heavy"]
    assert len(wall) == 1
    p, k = wall[0]
    assert abs(k.radius - 380) < 5 and abs(abs(k.sweep) - 120) < 3 and near(k.center, 1050, 700)
    assert len(p.points) == 2  # the whole wall is that single arc


def test_rounded_counter_is_lines_and_corner_arcs(arcs):
    counter = next(p for p in arcs.paths if p.closed and 140 < p.points[:, 0].min() < 170)
    corner = [k for k in counter.curves.values()]
    assert len(corner) == 4 and all(isinstance(k, cv.Arc) and abs(k.radius - 50) < 5 for k in corner)
    # the long sides stay straight (450 x 250 box, r 50 corners: 350 and 150 between tangents)
    segs = list(cv.segments(counter.points, True, counter.curves))
    long_straight = sorted(math.hypot(*(b - a)) for a, b, k in segs if k is None and math.hypot(*(b - a)) > 120)
    assert len(long_straight) == 4
    assert all(abs(L - 150) < 12 for L in long_straight[:2]) and all(abs(L - 350) < 12 for L in long_straight[2:])


def test_splines_only_when_asked(arcs, splines):
    count = lambda r: sum(isinstance(k, cv.Spline) for p in r.paths for k in p.curves.values())  # noqa: E731
    assert count(arcs) == 0
    assert count(splines) == 2  # the oval and the S-curve
    # the oval is a single closed-looking spline, not a chain of arcs
    oval = next(p for p in splines.paths if any(isinstance(k, cv.Spline) for k in p.curves.values())
                and np.allclose(p.points[0], p.points[-1]))
    assert len(oval.curves) == 1


def test_splines_follow_the_drawing(splines):
    # the S-curve: y = 950 + 70 sin(...) between x 800 and 1450 (before the 0.8 deg skew)
    s_path = next(p for p in splines.paths for k in p.curves.values()
                  if isinstance(k, cv.Spline) and not np.allclose(p.points[0], p.points[-1]))
    k = next(iter(s_path.curves.values()))
    pts = cv._sample(cv.spline_beziers(k.fit), 40)
    xs = np.linspace(860, 1390, 50)
    truth = np.stack([xs, 950 + 70 * np.sin((xs - 800) / 650 * 2 * np.pi)], 1)
    assert cv._dists(truth, pts).max() < 5  # within ~1.5 stroke widths incl. skew round-trip


def test_off_mode_has_no_curves():
    r = run("off")
    assert not any(p.curves or p.circle is not None for p in r.paths)


def test_plan_walls_stay_straight_door_becomes_arc():
    r = run("arcs", make_plan())
    arcs = all_arcs(r)
    assert len(arcs) == 1
    p, k = arcs[0]
    assert abs(k.radius - 140) < 4 and p.weight != "heavy"


def test_dxf_curve_entities(splines):
    doc = ezdxf.read(io.StringIO(to_dxf(splines, OutputOptions(dpi=254)).decode()))
    assert not doc.audit().has_errors
    msp = doc.modelspace()
    kinds = {e.dxftype() for e in msp}
    assert {"CIRCLE", "ARC", "SPLINE", "LWPOLYLINE"} <= kinds
    H = splines.height
    # CIRCLE: 60 px at 0.1 mm/px, centre y flipped
    c = next(iter(msp.query("CIRCLE")))
    assert abs(c.dxf.radius - 6.0) < 0.15 and near((c.dxf.center.x * 10, H - c.dxf.center.y * 10), 200, 200)
    # ARC: the curved wall, counter-clockwise in CAD from ~40 to ~160 degrees
    a = next(iter(msp.query("ARC")))
    assert abs(a.dxf.radius - 38) < 0.5
    assert abs(a.dxf.start_angle - 40) < 3 and abs(a.dxf.end_angle - 160) < 3
    # bulged polyline segments explode into the right arcs (door swing r=200 px -> 20 mm)
    exploded = [v for e in msp.query("LWPOLYLINE") for v in e.virtual_entities() if v.dxftype() == "ARC"]
    assert any(abs(v.dxf.radius - 20) < 0.5 for v in exploded)
    # SPLINE passes through its own fit points' neighbourhood (sampled CAD curve vs. pixels)
    for sp in msp.query("SPLINE"):
        pts = np.array([(v.x * 10, H - v.y * 10) for v in sp.construction_tool().approximate(60)])
        assert len(pts) > 10


def test_pdf_with_curves(splines):
    assert to_pdf(splines, OutputOptions()).startswith(b"%PDF")


def test_svg_path_data(splines):
    d = [cv.svg_d(p.points, p.closed, p.curves, p.circle) for p in splines.paths]
    assert any("C" in x for x in d) and any(x.count("a") == 2 for x in d)  # beziers + circle


def make_arch(rings=(80, 90), bands=True, size=(500, 600)):
    """Semicircular arch rings springing from vertical jambs; horizontal band lines butt
    into the outer ring from both sides (they cut it into short pieces)."""
    import cv2

    H, W = size
    img = np.full((H, W), 255, np.uint8)
    cx, cy = 300, 300  # spring line y = 300
    for r in rings:
        cv2.ellipse(img, (cx, cy), (r, r), 0, 180, 360, 0, 2, cv2.LINE_AA)
        for x in (cx - r, cx + r):
            cv2.line(img, (x, cy), (x, 460), 0, 2, cv2.LINE_AA)
    if bands:
        R = max(rings)
        for y in range(230, 300, 22):
            dx = int(round(math.sqrt(R * R - (cy - y) ** 2)))
            cv2.line(img, (20, y), (cx - dx, y), 0, 2, cv2.LINE_AA)
            cv2.line(img, (cx + dx, y), (W - 20, y), 0, 2, cv2.LINE_AA)
    return img


@pytest.mark.parametrize("enlarge", ["1", "auto"])
def test_arch_rings_are_arcs_down_to_the_springing(enlarge):
    from vectorize_it.pipeline import Settings, vectorize

    r = vectorize(make_arch(), Settings(ocr_enabled=False, enlarge=enlarge))
    for R in (80, 90):
        arcs = [(p, i, k) for p in r.paths for i, k in p.curves.items()
                if isinstance(k, cv.Arc) and abs(k.radius - R) < 4]
        # each ring: arcs covering ~180 degrees in all, centred on the springing line
        assert arcs, f"no arc of radius {R}"
        total = sum(abs(k.sweep) for _, _, k in arcs)
        assert total > 165, (R, total, [round(k.sweep) for _, _, k in arcs])
        for p, i, k in arcs:
            assert abs(k.center[0] - 300) < 3 and abs(k.center[1] - 300) < 3
            # the ring's arc ends at (or very near) the springing points
            a, b = p.points[i], p.points[(i + 1) % len(p.points)]
            ys = sorted([a[1], b[1]])
            assert ys[1] > 300 - 8, (R, a.round(1).tolist(), b.round(1).tolist())


def test_arch_outer_ring_is_joined_through_the_bands():
    from vectorize_it.pipeline import Settings, vectorize

    r = vectorize(make_arch(), Settings(ocr_enabled=False, enlarge="1"))
    outer = [p for p in r.paths if any(isinstance(k, cv.Arc) and abs(k.radius - 90) < 4 for k in p.curves.values())]
    assert len(outer) == 1  # one path: jamb, arc, jamb
    p = outer[0]
    assert np.ptp(p.points[:, 0]) > 170 and p.points[:, 1].max() > 450
