import io
import math

import cv2
import ezdxf
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sample import make_plan
from vectorize_it.export import OutputOptions, to_dxf, to_pdf
from vectorize_it.pipeline import Settings, load_image, vectorize
from vectorize_it.server import app


@pytest.fixture(scope="module")
def plan():
    return make_plan(skew_deg=1.2)


@pytest.fixture(scope="module")
def result(plan):
    return vectorize(plan, Settings())


def seg_angles(paths):
    out = []
    for p in paths:
        P = np.vstack([p.points, p.points[:1]]) if p.closed else p.points
        for a, b in zip(P[:-1], P[1:]):
            d = b - a
            L = math.hypot(*d)
            if L > 40:
                out.append((math.degrees(math.atan2(d[1], d[0])) % 180, L))
    return out


def test_detects_skew(result):
    assert abs(abs(result.skew_deg) - 1.2) < 0.3


def test_long_segments_are_square_after_deskew(result):
    angles = seg_angles(result.paths)
    assert angles
    total = sum(L for _, L in angles)
    on_grid = sum(L for a, L in angles if min(abs(a - t) for t in (0, 45, 90, 135, 180)) < 0.01)
    assert on_grid / total > 0.95


def by_weight(result):
    return {k: [p for p in result.paths if p.weight == k] for k in ("thin", "medium", "heavy")}


def test_three_line_weights(result):
    w = by_weight(result)
    assert all(w.values()), {k: len(v) for k, v in w.items()}
    # every heavy line is wider than every medium line, which is wider than every thin line
    assert min(p.width for p in w["heavy"]) > max(p.width for p in w["medium"])
    assert min(p.width for p in w["medium"]) > max(p.width for p in w["thin"])


def test_counter_is_medium_and_walls_heavy(result):
    def near(p, x, y):  # distance from (x, y) to the polyline's segments
        P = np.vstack([p.points, p.points[:1]]) if p.closed else p.points
        q = np.array([x, y], float)
        best = np.inf
        for a, b in zip(P[:-1], P[1:]):
            d = b - a
            t = np.clip(np.dot(q - a, d) / max(np.dot(d, d), 1e-9), 0, 1)
            best = min(best, np.hypot(*(a + t * d - q)))
        return best < 20

    # the counter rectangle, and a long wall (positions are pre-deskew, so allow slack)
    counter = [p for p in result.paths if near(p, 990, 200) or near(p, 990, 270)]
    walls = [p for p in result.paths if near(p, 470, 150)]
    assert counter and all(p.weight == "medium" for p in counter)
    assert len(counter) == 1 and counter[0].closed and len(counter[0].points) == 4
    assert walls and all(p.weight == "heavy" for p in walls)


def test_ratios_control_classes(plan):
    # pushing the medium threshold above the heavy one leaves just thin + heavy
    r = vectorize(plan, Settings(medium_ratio=9, heavy_ratio=2.2))
    assert not by_weight(r)["medium"] and by_weight(r)["heavy"]


def test_noise_is_removed(result):
    # 300 dust specks must not become geometry; real content is ~50 paths incl. text
    assert result.stats["paths"] < 80


def test_dxf_is_valid_and_scaled(result):
    data = to_dxf(result, OutputOptions(dpi=254, units="mm", scale=1))
    doc = ezdxf.read(io.StringIO(data.decode()))
    assert not doc.audit().has_errors
    layers = {e.dxf.layer for e in doc.modelspace()}
    assert {"VECTOR-THIN", "VECTOR-MEDIUM", "VECTOR-HEAVY"} <= layers
    assert doc.layers.get("VECTOR-MEDIUM").dxf.lineweight == 35
    # 254 dpi -> 0.1 mm per px; the 1800 px wide sheet must fit in 180 mm
    xs = [v[0] for e in doc.modelspace().query("LWPOLYLINE") for v in e.get_points()]
    assert 0 <= min(xs) and max(xs) <= 182


def test_pdf(result):
    assert to_pdf(result, OutputOptions()).startswith(b"%PDF")


def test_inverted_scan(plan):
    r = vectorize(255 - plan, Settings())
    assert any(p.weight == "heavy" for p in r.paths) and r.stats["paths"] < 80


def test_load_png_dpi(plan):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(plan).save(buf, format="PNG", dpi=(400, 400))
    gray, dpi = load_image(buf.getvalue())
    assert gray.shape == plan.shape and round(dpi) == 400


def test_api_roundtrip(plan):
    c = TestClient(app)
    ok, png = cv2.imencode(".png", plan)
    up = c.post("/api/upload", files={"file": ("plan.png", png.tobytes(), "image/png")}).json()
    r = c.post(f"/api/image/{up['id']}/vectorize", json={"settings": {"simplify_px": 2}}).json()
    assert r["stats"]["paths"] > 10 and r["cleaned_png"]
    d = c.post(f"/api/image/{up['id']}/export", json={"format": "dxf", "dpi": 300, "units": "mm", "scale": 100})
    assert d.status_code == 200 and b"LWPOLYLINE" in d.content
    assert c.get(f"/api/image/{up['id']}/original.png").status_code == 200
    assert c.post("/api/image/nope/vectorize", json={}).status_code == 404


# ----------------------------------------------------------------------------- sharpening


def soft_double_line():
    """Two thin parallel lines 7 px apart, scanned soft and low-contrast."""
    img = np.full((300, 600), 255, np.uint8)
    cv2.line(img, (50, 140), (550, 140), 0, 2)
    cv2.line(img, (50, 147), (550, 147), 0, 2)
    img = cv2.GaussianBlur(img, (0, 0), 2.2)
    return (img.astype(float) * 0.5 + 110).astype(np.uint8)


def long_lines(r):
    return [p for p in r.paths if np.ptp(p.points[:, 0]) > 300]


def test_sharpen_off_by_default_changes_nothing(plan, result):
    from vectorize_it.pipeline import sharpen
    assert sharpen(plan, Settings()) is plan
    assert result.enhanced is None


def test_sharpen_separates_blurred_parallel_lines():
    img = soft_double_line()
    base = dict(square_up=False, close_gaps_px=0)
    assert len(long_lines(vectorize(img, Settings(**base)))) == 1  # merged into one blob
    r = vectorize(img, Settings(**base, sharpen_amount=2.0, sharpen_radius_px=2.0))
    assert len(long_lines(r)) == 2
    assert r.enhanced is not None and r.enhanced.dtype == np.uint8


def test_api_returns_sharpened_preview(plan):
    c = TestClient(app)
    ok, png = cv2.imencode(".png", plan)
    up = c.post("/api/upload", files={"file": ("plan.png", png.tobytes(), "image/png")}).json()
    off = c.post(f"/api/image/{up['id']}/vectorize", json={"settings": {}}).json()
    on = c.post(f"/api/image/{up['id']}/vectorize", json={"settings": {"sharpen_amount": 1.5}}).json()
    assert off["sharpened_png"] is None and on["sharpened_png"]
