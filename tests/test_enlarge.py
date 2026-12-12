"""Enlarge before tracing: small images are traced at a larger size, results map back."""

import cv2
import numpy as np
import pytest

from vectorize_it import curves as cv
from vectorize_it.ocr import TextItem
from vectorize_it.pipeline import Settings, enlarge_factor, vectorize


def run(img, enlarge, **kw):
    return vectorize(img, Settings(ocr_enabled=False, deskew=False, enlarge=enlarge, **kw))


@pytest.mark.parametrize("shape,mode,f", [
    ((704, 1024), "auto", 3),
    ((1300, 1800), "auto", 1),
    ((3300, 2550), "auto", 1),
    ((400, 600), "auto", 4),
    ((704, 1024), "1", 1),
    ((704, 1024), "2", 2),
    ((5000, 4000), "4", 1),  # would exceed the size cap
])
def test_factor(shape, mode, f):
    assert enlarge_factor(shape, Settings(enlarge=mode)) == f


def test_lines_map_back_to_original_coordinates():
    img = np.full((300, 400), 255, np.uint8)
    cv2.rectangle(img, (50, 60), (350, 240), 0, 2)
    cv2.line(img, (50, 150), (350, 150), 0, 1)
    plain, big = run(img, "1"), run(img, "3")
    assert big.stats["enlarge"] == 3 and (big.width, big.height) == (400, 300)

    def corners(r):
        P = np.vstack([p.points for p in r.paths])
        return np.array([P.min(axis=0), P.max(axis=0)])

    assert np.abs(corners(big) - corners(plain)).max() < 1.0
    assert np.abs(corners(big) - [[50, 60], [350, 240]]).max() < 1.5
    # widths are reported in original pixels
    assert abs(big.stats["thin_width_px"] - plain.stats["thin_width_px"]) < 0.6


def test_circle_maps_back():
    img = np.full((300, 300), 255, np.uint8)
    cv2.circle(img, (150, 140), 80, 0, 2, cv2.LINE_AA)
    r = run(img, "3")
    circ = [p.circle for p in r.paths if p.circle is not None]
    if not circ:  # traced as arcs instead
        arcs = [c for p in r.paths for c in p.curves.values() if isinstance(c, cv.Arc)]
        assert arcs
        circ = [(a.center, a.radius) for a in arcs]
    (cx, cy), rad = circ[0]
    assert abs(cx - 150) < 1 and abs(cy - 140) < 1 and abs(rad - 80) < 1.5


def test_close_double_lines_separate_when_enlarged():
    # two 1 px lines with a 1 px gap: at native size they fuse into one stroke
    img = np.full((200, 400), 255, np.uint8)
    for y in (100, 102):
        img[y, 40:360] = 0
    img = cv2.GaussianBlur(img, (0, 0), 0.6)  # a little scanner blur

    def horizontal(r):
        return [p for p in r.paths if np.ptp(p.points[:, 0]) > 250]

    assert len(horizontal(run(img, "1"))) == 1
    two = horizontal(run(img, "3", close_gaps_px=0))
    assert len(two) == 2, [p.points.round(1).tolist() for p in two]
    ys = sorted(float(p.points[:, 1].mean()) for p in two)
    assert abs(ys[0] - 100) < 0.75 and abs(ys[1] - 102) < 0.75


def test_text_boxes_map_back():
    img = np.full((300, 400), 255, np.uint8)
    cv2.putText(img, "LIVING", (100, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    quad = np.array([[98, 128], [235, 128], [235, 166], [98, 166]], float)
    t = [TextItem("LIVING", quad, 0.99)]
    plain = vectorize(img, Settings(enlarge="1", deskew=False), t)
    big = vectorize(img, Settings(enlarge="3", deskew=False), t)
    assert len(big.texts) == 1
    assert np.abs(big.texts[0].quad - plain.texts[0].quad).max() < 1.5
    assert t[0].quad[0, 0] == 98  # the caller's (possibly cached) OCR result is untouched
