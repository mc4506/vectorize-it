"""DXF and PDF writers. Pixel geometry -> real units (y flipped so the drawing is upright)."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import ezdxf
import numpy as np
from ezdxf import units as dxf_units
from ezdxf.enums import TextEntityAlignment
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

from . import curves as cv
from .ocr import TextItem
from .pipeline import Result

CAP = 0.718  # Helvetica/Arial cap height per unit font size
TEXT_LAYER = "TEXT"


def apply_text_edits(texts: list[TextItem], edits: dict[str, str] | None) -> list[TextItem]:
    """User corrections keyed by TextItem.key; an empty string deletes the item."""
    out = []
    for t in texts:
        new = (edits or {}).get(t.key, t.text).strip()
        if not new:
            continue
        quad = t.quad
        if new != t.text:
            # keep the scanned lettering's proportions: grow/shrink the box along the
            # baseline instead of squeezing the new string into the old width
            size = t.height / CAP
            old_w, new_w = stringWidth(t.text, "Helvetica", size), stringWidth(new, "Helvetica", size)
            if old_w > 0 and new_w > 0:
                grow = t.baseline * t.width * (new_w / old_w - 1)
                quad = quad + np.array([[0, 0], grow, grow, [0, 0]])
        out.append(TextItem(new, quad, t.confidence))
    return out


def _width_factor(t: TextItem) -> float:
    """Horizontal stretch that makes Arial/Helvetica text as long as the scanned lettering."""
    natural = stringWidth(t.text, "Helvetica", t.height / CAP)
    return min(max(t.width / natural, 0.4), 2.5) if natural > 0 else 1.0


@dataclass
class OutputOptions:
    dpi: float = 300.0  # scan resolution, needed to know real size
    units: str = "mm"  # "mm" | "in"
    scale: float = 1.0  # drawing scale denominator: 100 means 1:100 -> real-world size

    def factor(self) -> float:
        """Units per pixel."""
        per_inch = 25.4 if self.units == "mm" else 1.0
        return per_inch / self.dpi * self.scale


LAYERS = {  # weight -> (layer name, lineweight in 1/100 mm, ACI colour)
    "thin": ("VECTOR-THIN", 25, 7),
    "medium": ("VECTOR-MEDIUM", 35, 7),
    "heavy": ("VECTOR-HEAVY", 50, 7),
}


def _deg(v, c) -> float:
    return math.degrees(math.atan2(v[1] - c[1], v[0] - c[0]))


def _dxf_path(msp, p, f: float, H: float, attrs: dict):
    """One traced path -> CIRCLE | ARC | LINE | LWPOLYLINE (with arc bulges) | SPLINE.
    Image y points down, DXF y up: angles and sweep directions flip sign."""
    X = lambda v: (v[0] * f, (H - v[1]) * f)  # noqa: E731
    if p.circle is not None:
        (cx, cy), r = p.circle
        msp.add_circle(X((cx, cy)), r * f, dxfattribs=attrs)
        return
    segs = list(cv.segments(p.points, p.closed, p.curves))
    whole_loop = p.closed and not any(isinstance(k, cv.Spline) for _, _, k in segs)

    def flush(run):  # run: list of (a, b, Arc|None) without splines
        if not run:
            return
        if len(run) == 1 and not whole_loop:
            a, b, arc = run[0]
            if arc is None:
                msp.add_line(X(a), X(b), dxfattribs=attrs)
            else:
                sweep = -arc.sweep  # DXF frame
                s0, s1 = -_deg(a, arc.center), -_deg(b, arc.center)
                start, end = (s0, s0 + sweep) if sweep > 0 else (s1, s1 - sweep)
                msp.add_arc(X(arc.center), arc.radius * f, start % 360, end % 360, dxfattribs=attrs)
            return
        verts = []
        for a, b, arc in run:
            bulge = 0.0 if arc is None else math.tan(math.radians(-arc.sweep) / 4)
            verts.append((*X(a), bulge))
        if not whole_loop:
            verts.append((*X(run[-1][1]), 0.0))
        msp.add_lwpolyline(verts, format="xyb", close=whole_loop, dxfattribs=attrs)

    run = []
    for a, b, k in segs:
        if isinstance(k, cv.Spline):
            flush(run)
            run = []
            msp.add_cad_spline_control_frame([X(v) for v in k.fit], dxfattribs=attrs)
        else:
            run.append((a, b, k))
    flush(run)


def to_dxf(res: Result, opt: OutputOptions, texts: list[TextItem] | None = None) -> bytes:
    doc = ezdxf.new("R2010", setup=True)
    doc.units = dxf_units.MM if opt.units == "mm" else dxf_units.IN
    for name, lw, color in LAYERS.values():
        doc.layers.add(name, color=color, lineweight=lw)
    doc.layers.add(TEXT_LAYER, color=7, lineweight=18)
    doc.styles.add("OCR", font="arial.ttf")
    msp = doc.modelspace()
    f = opt.factor()
    H = res.height
    for p in res.paths:
        _dxf_path(msp, p, f, H, {"layer": LAYERS[p.weight][0]})
    for t in res.texts if texts is None else texts:
        bl = t.quad[3]
        # TEXT height is cap height for TrueType fonts; rotation is CCW in y-up space
        msp.add_text(
            t.text,
            height=t.height * f,
            rotation=-t.angle_deg,
            dxfattribs={"layer": TEXT_LAYER, "style": "OCR", "width": _width_factor(t)},
        ).set_placement((bl[0] * f, (H - bl[1]) * f), align=TextEntityAlignment.LEFT)
    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")


def to_pdf(res: Result, opt: OutputOptions, texts: list[TextItem] | None = None) -> bytes:
    """Vector PDF at the scan's paper size (drawing scale is not applied to paper)."""
    pt = 72.0 / opt.dpi  # points per pixel
    W, H = res.width * pt, res.height * pt
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(W, H))
    c.setTitle("vectorize-it")
    c.setLineCap(1)
    c.setLineJoin(1)
    for p in res.paths:
        c.setLineWidth(max(p.width * pt, 0.25))
        if p.circle is not None:
            (cx, cy), r = p.circle
            c.circle(cx * pt, H - cy * pt, r * pt, stroke=1, fill=0)
            continue
        P = lambda v: (v[0] * pt, H - v[1] * pt)  # noqa: E731
        path = c.beginPath()
        path.moveTo(*P(p.points[0]))
        for a, b, curve in cv.segments(p.points, p.closed, p.curves):
            bz = cv.path_beziers(a, b, curve)
            if bz is None:
                path.lineTo(*P(b))
            else:
                for q in bz:
                    path.curveTo(*P(q[1]), *P(q[2]), *P(q[3]))
        if p.closed:
            path.close()
        c.drawPath(path, stroke=1, fill=0)
    for t in res.texts if texts is None else texts:
        bl = t.quad[3]
        # the standard PDF fonts only cover Latin-1
        txt = t.text.encode("latin-1", "replace").decode("latin-1")
        c.saveState()
        c.translate(bl[0] * pt, H - bl[1] * pt)
        c.rotate(-t.angle_deg)
        obj = c.beginText(0, 0)
        obj.setFont("Helvetica", t.height * pt / CAP)
        obj.setHorizScale(100 * _width_factor(t))
        obj.textOut(txt)
        c.drawText(obj)
        c.restoreState()
    c.showPage()
    c.save()
    return buf.getvalue()
