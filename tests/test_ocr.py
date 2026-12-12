import io

import ezdxf
import numpy as np
import pytest

from sample import TEXT_LABELS, make_plan, make_text_sheet
from vectorize_it.export import OutputOptions, apply_text_edits, to_dxf, to_pdf
from vectorize_it.ocr import available_engines, run_ocr
from vectorize_it.pipeline import Settings, vectorize

ENGINES = available_engines()
pytestmark = pytest.mark.skipif(not ENGINES, reason="no OCR engine installed")


def norm(t):
    return t.replace(" ", "").upper()


@pytest.fixture(scope="module", params=ENGINES)
def sheet(request):
    img = make_text_sheet()
    texts = run_ocr(img, request.param)
    return request.param, img, vectorize(img, Settings(), texts=texts)


def by_text(result, wanted):
    return next((t for t in result.texts if norm(t.text) == norm(wanted)), None)


def test_reads_labels(sheet):
    engine, _, r = sheet
    found = {norm(t.text) for t in r.texts}
    hits = [w for w in TEXT_LABELS + ["2400 TYP"] if norm(w) in found]
    assert len(hits) >= 7, (engine, sorted(found))


def test_vertical_text_reads_bottom_to_top(sheet):
    _, _, r = sheet
    t = by_text(r, "2400 TYP")
    assert t is not None
    assert abs(t.angle_deg + 90) < 0.01  # snapped exactly vertical
    assert 1260 < t.center[0] < 1300 and 600 < t.center[1] < 800


def test_box_fits_glyphs(sheet):
    _, _, r = sheet
    t = by_text(r, "KITCHEN")
    assert t is not None
    # FONT_HERSHEY_SIMPLEX at scale 1.0: caps ~22 px tall, baseline at y=150
    assert 19 < t.height < 27
    assert abs(t.quad[3][1] - 150) < 4


def test_text_removed_but_dimension_line_kept(sheet):
    _, img, r = sheet
    plain = vectorize(img, Settings(ocr_enabled=False))
    assert r.stats["paths"] < plain.stats["paths"] / 3  # lettering no longer traced
    long_lines = [p for p in r.paths if np.ptp(p.points[:, 0]) > 900]
    assert long_lines, "the dimension line under '3600' must survive text removal"


def test_keep_text_in_linework_option(sheet):
    _, img, r = sheet
    texts = run_ocr(img, sheet[0])
    kept = vectorize(img, Settings(ocr_remove_text=False), texts=texts)
    assert kept.texts and kept.stats["paths"] > r.stats["paths"]


def test_dxf_text_entities(sheet):
    _, _, r = sheet
    doc = ezdxf.read(io.StringIO(to_dxf(r, OutputOptions(dpi=254)).decode()))
    assert not doc.audit().has_errors
    texts = {norm(e.dxf.text): e for e in doc.modelspace().query("TEXT")}
    assert norm("KITCHEN") in texts and texts[norm("KITCHEN")].dxf.layer == "TEXT"
    kitchen = texts[norm("KITCHEN")]
    assert abs(kitchen.dxf.rotation) < 0.01
    assert 1.9 < kitchen.dxf.height < 2.7  # ~22 px at 254 dpi = 0.1 mm/px
    vertical = texts[norm("2400 TYP")]
    assert abs(vertical.dxf.rotation - 90) < 0.01  # CCW in CAD = reads bottom-to-top


def test_text_edits(sheet):
    _, _, r = sheet
    k = by_text(r, "KITCHEN")
    d = by_text(r, "D01")
    edits = {k.key: "KITCHEN / DINING"}
    if d is not None:
        edits[d.key] = ""  # delete
    out = apply_text_edits(r.texts, edits)
    new = next(t for t in out if t.text == "KITCHEN / DINING")
    assert new.width > 1.8 * k.width  # longer text -> longer box, same lettering proportions
    assert np.allclose(new.quad[3], k.quad[3]) and abs(new.height - k.height) < 1e-6
    assert not any(norm(t.text) == "D01" for t in out)
    assert to_pdf(r, OutputOptions(), out).startswith(b"%PDF")


def test_floor_plan_label(request):
    img = make_plan()
    r = vectorize(img, Settings(), texts=run_ocr(img, ENGINES[0]))
    assert [t.text for t in r.texts] == ["LIVING"]
    assert abs(r.texts[0].angle_deg) < 0.01  # deskewed + snapped level
