"""DXF, PDF and SVG writers. Pixel geometry -> real units (DXF/PDF flip y so the drawing is
upright; SVG, like the image, has y pointing down)."""

from __future__ import annotations

import io
import math
from xml.sax.saxutils import escape, quoteattr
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


# ----------------------------------------------------------------------------- SVG

PEN_MM = {"thin": 0.25, "medium": 0.35, "heavy": 0.50}  # same pens as the DXF layers


def _svg_d(p, k: float, nd: int) -> str:
    """Path data in output units: lines (L), true arcs (A), splines as cubic Beziers (C)."""
    f = lambda v: f"{v[0] * k:.{nd}f} {v[1] * k:.{nd}f}"  # noqa: E731
    out = ["M" + f(p.points[0])]
    for a, b, curve in cv.segments(p.points, p.closed, p.curves):
        if isinstance(curve, cv.Arc):
            r = f"{curve.radius * k:.{nd}f}"
            large = 1 if abs(curve.sweep) > 180 else 0
            sweep = 1 if curve.sweep > 0 else 0  # SVG and image share y-down: same sense
            out.append(f"A{r} {r} 0 {large} {sweep} " + f(b))
        elif isinstance(curve, cv.Spline):
            out.extend("C" + f(q[1]) + " " + f(q[2]) + " " + f(q[3]) for q in cv.spline_beziers(curve.fit))
        else:
            out.append("L" + f(b))
    if p.closed:
        out.append("Z")
    return "".join(out)


def to_svg(res: Result, opt: OutputOptions, texts: list[TextItem] | None = None) -> bytes:
    """SVG at the scan's paper size in mm or inches (drawing scale is not applied, as in the
    PDF). Each line weight and the text are separate layers (Inkscape layers; Illustrator
    imports top-level groups as layers)."""
    per_inch = 25.4 if opt.units == "mm" else 1.0
    k = per_inch / opt.dpi  # output units per pixel
    nd = 3 if opt.units == "mm" else 4
    W, H = res.width * k, res.height * k
    u = opt.units
    pen = {w: (mm if u == "mm" else mm / 25.4) for w, mm in PEN_MM.items()}
    num = lambda v: f"{v:.{nd}f}"  # noqa: E731

    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'width="{num(W)}{u}" height="{num(H)}{u}" viewBox="0 0 {num(W)} {num(H)}">',
        "<title>vectorize-it</title>",
    ]
    for weight in ("thin", "medium", "heavy"):
        paths = [p for p in res.paths if p.weight == weight]
        if not paths:
            continue
        name = LAYERS[weight][0]
        out.append(
            f'<g id="{name}" inkscape:groupmode="layer" inkscape:label="{name}" fill="none" '
            f'stroke="#000" stroke-width="{num(pen[weight])}" stroke-linecap="round" stroke-linejoin="round">'
        )
        for p in paths:
            if p.circle is not None:
                (cx, cy), r = p.circle
                out.append(f'<circle cx="{num(cx * k)}" cy="{num(cy * k)}" r="{num(r * k)}"/>')
            else:
                out.append(f'<path d="{_svg_d(p, k, nd)}"/>')
        out.append("</g>")

    items = res.texts if texts is None else texts
    if items:
        out.append(
            f'<g id="{TEXT_LAYER}" inkscape:groupmode="layer" inkscape:label="{TEXT_LAYER}" '
            f'font-family="Arial, Helvetica, sans-serif" fill="#000">'
        )
        for t in items:
            bl = t.quad[3] * k
            size = t.height * k / CAP
            # textLength stretches the string to the scanned lettering's length
            out.append(
                f'<text transform="translate({num(bl[0])} {num(bl[1])}) rotate({t.angle_deg:.2f})" '
                f'font-size="{num(size)}" textLength="{num(t.width * k)}" lengthAdjust="spacingAndGlyphs">'
                f"{escape(t.text)}</text>"
            )
        out.append("</g>")
    out.append("</svg>")
    return ("\n".join(out) + "\n").encode("utf-8")
