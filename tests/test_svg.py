import math
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sample import make_curve_sheet, make_plan, make_text_sheet
from vectorize_it import curves as cv
from vectorize_it.export import OutputOptions, apply_text_edits, to_svg
from vectorize_it.ocr import available_engines, run_ocr
from vectorize_it.pipeline import Settings, vectorize
from vectorize_it.server import app

NS = {"s": "http://www.w3.org/2000/svg"}
INK = "{http://www.inkscape.org/namespaces/inkscape}"


def parse(data: bytes):
    return ET.fromstring(data)


@pytest.fixture(scope="module")
def curves_result():
    return vectorize(make_curve_sheet(), Settings(curve_fit="arcs_splines", ocr_enabled=False))


def test_paper_size_and_units(curves_result):
    root = parse(to_svg(curves_result, OutputOptions(dpi=254, units="mm")))
    assert root.get("width") == "160.000mm" and root.get("height") == "110.000mm"  # 1600x1100 px
    assert root.get("viewBox") == "0 0 160.000 110.000"
    root_in = parse(to_svg(curves_result, OutputOptions(dpi=200, units="in")))
    assert root_in.get("width") == "8.0000in"


def test_layers_per_weight(curves_result):
    root = parse(to_svg(curves_result, OutputOptions(dpi=254)))
    layers = {g.get("id"): g for g in root.findall("s:g", NS)}
    assert {"VECTOR-THIN", "VECTOR-HEAVY"} <= set(layers)
    assert all(g.get(INK + "groupmode") == "layer" for g in layers.values())
    assert layers["VECTOR-HEAVY"].get("stroke-width") == "0.500"
    n = sum(len(list(g)) for g in layers.values())
    assert n == len(curves_result.paths)


def test_native_curves(curves_result):
    root = parse(to_svg(curves_result, OutputOptions(dpi=254)))
    circles = root.findall(".//s:circle", NS)
    assert len(circles) == 1 and abs(float(circles[0].get("r")) - 6.0) < 0.15  # 60 px at 0.1 mm/px
    ds = [p.get("d") for p in root.findall(".//s:path", NS)]
    arcs = [m for d in ds for m in re.findall(r"A([\d.]+) ([\d.]+) 0 ([01]) ([01])", d)]
    assert any(abs(float(r) - 38) < 0.5 for r, *_ in arcs)  # the r=380 px curved wall
    assert any("C" in d for d in ds)  # splines


def test_arc_direction_matches_geometry(curves_result):
    """Rebuild each SVG arc's centre from its flags and compare with the fitted arc."""
    for p in curves_result.paths:
        for a, b, k in cv.segments(p.points, p.closed, p.curves):
            if not isinstance(k, cv.Arc):
                continue
            # SVG rule: sweep-flag 1 = positive-angle direction (y down); centre is then on
            # the right of a->b for minor arcs when sweep=1
            d = b - a
            right = np.array([-d[1], d[0]])  # points to the right of travel in y-down coords
            side = np.dot(k.center - (a + b) / 2, right)
            minor = abs(k.sweep) <= 180
            assert (side > 0) == ((k.sweep > 0) == minor)


@pytest.mark.skipif(not available_engines(), reason="no OCR engine")
def test_text_layer_and_edits():
    img = make_text_sheet()
    r = vectorize(img, Settings(), texts=run_ocr(img, available_engines()[0]))
    k = next(t for t in r.texts if t.text == "KITCHEN")
    texts = apply_text_edits(r.texts, {k.key: "KITCHEN & <PANTRY>"})
    root = parse(to_svg(r, OutputOptions(dpi=254), texts))
    layer = root.find("s:g[@id='TEXT']", NS)
    words = [t.text for t in layer.findall("s:text", NS)]
    assert "KITCHEN & <PANTRY>" in words  # escaped correctly, parses back
    vertical = next(t for t in layer.findall("s:text", NS) if t.text.replace(" ", "") == "2400TYP")
    assert "rotate(-90.00)" in vertical.get("transform")


def test_api_svg_download():
    import cv2

    c = TestClient(app)
    ok, png = cv2.imencode(".png", make_plan())
    up = c.post("/api/upload", files={"file": ("plan.png", png.tobytes(), "image/png")}).json()
    res = c.post(f"/api/image/{up['id']}/export", json={"format": "svg", "dpi": 300})
    assert res.status_code == 200 and res.headers["content-type"].startswith("image/svg+xml")
    assert 'filename="plan.svg"' in res.headers["content-disposition"]
    root = parse(res.content)
    assert root.find(".//s:g[@id='VECTOR-HEAVY']", NS) is not None
