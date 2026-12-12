"""Text recognition for scanned drawings.

Engines
-------
vision : Apple Vision framework (macOS only). Most accurate and keeps word spacing; no download.
rapid  : RapidOCR (PP-OCR models on ONNX Runtime). Cross-platform; can merge words ("BED2").

Large sheets are processed in overlapping tiles so small lettering survives. Each engine
returns a quadrilateral per text line in the text's own orientation (TL, TR, BR, BL), so
vertical and angled text keep their reading direction.
"""

from __future__ import annotations

import math
import sys
import threading
from dataclasses import dataclass

import cv2
import numpy as np

TILE = 2048
OVERLAP = 320


@dataclass
class TextItem:
    text: str
    quad: np.ndarray  # (4, 2) float: TL, TR, BR, BL in image px (y down), text-oriented
    confidence: float

    @property
    def baseline(self) -> np.ndarray:  # unit vector along the reading direction
        d = self.quad[2] - self.quad[3]
        return d / max(np.hypot(*d), 1e-9)

    @property
    def angle_deg(self) -> float:
        """Reading direction in image coordinates (y down): 0 = left-to-right,
        -90 = bottom-to-top."""
        d = self.baseline
        return math.degrees(math.atan2(d[1], d[0]))

    @property
    def height(self) -> float:
        return float((np.hypot(*(self.quad[0] - self.quad[3])) + np.hypot(*(self.quad[1] - self.quad[2]))) / 2)

    @property
    def width(self) -> float:
        return float(np.hypot(*(self.quad[2] - self.quad[3])))

    @property
    def center(self) -> np.ndarray:
        return self.quad.mean(axis=0)

    def padded(self, pad: float) -> np.ndarray:
        """Quad grown by `pad` px on every side."""
        u = self.baseline
        v = np.array([u[1], -u[0]])  # "up" relative to the text (image y points down)
        return self.quad + np.array([-u * pad + v * pad, u * pad + v * pad, u * pad - v * pad, -u * pad - v * pad])

    @property
    def key(self) -> str:
        """Stable id (survives re-runs with other settings) for user edits."""
        c = self.center
        return f"{round(c[0] / 4) * 4},{round(c[1] / 4) * 4}"


# ----------------------------------------------------------------------------- engines


class _VisionEngine:
    name = "vision"

    def __init__(self):
        import Vision  # noqa: F401  (pyobjc-framework-Vision)

        self._lock = threading.Lock()

    def recognize(self, gray: np.ndarray):
        import objc
        import Vision
        from Foundation import NSData

        h, w = gray.shape
        ok, png = cv2.imencode(".png", gray)
        out = []
        with self._lock, objc.autorelease_pool():
            data = NSData.dataWithBytes_length_(png.tobytes(), len(png))
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setUsesLanguageCorrection_(False)  # drawing codes ("D01", "4'-6\"") aren't words
            req.setMinimumTextHeight_(min(1.0, 8.0 / h))  # default would skip small lettering
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            handler.performRequests_error_([req], None)
            for obs in req.results() or []:
                cands = obs.topCandidates_(1)
                if not cands:
                    continue
                c = cands[0]

                def px(p):
                    return (p.x * w, (1.0 - p.y) * h)  # Vision: normalized, origin bottom-left

                quad = np.array([px(obs.topLeft()), px(obs.topRight()), px(obs.bottomRight()), px(obs.bottomLeft())])
                out.append((str(c.string()), quad, float(c.confidence())))
        return out


class _RapidEngine:
    name = "rapid"

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        self._ocr = RapidOCR()
        self._lock = threading.Lock()

    def recognize(self, gray: np.ndarray):
        with self._lock:
            res, _ = self._ocr(gray)
        out = []
        for box, text, score in res or []:
            q = np.asarray(box, dtype=np.float64)  # image-aligned TL, TR, BR, BL
            w = np.hypot(*(q[1] - q[0]))
            h = np.hypot(*(q[3] - q[0]))
            if h > 1.5 * w and len(text) > 1:
                # tall box = vertical text; drafting convention reads it from the right
                # (bottom-to-top), so re-order the corners into text orientation
                q = np.array([q[3], q[0], q[1], q[2]])
            out.append((str(text), q, float(score)))
        return out


_engines: dict[str, object] = {}
_engines_lock = threading.Lock()


def available_engines() -> list[str]:
    names = []
    if sys.platform == "darwin":
        try:
            import Vision  # noqa: F401

            names.append("vision")
        except Exception:
            pass
    try:
        import rapidocr_onnxruntime  # noqa: F401

        names.append("rapid")
    except Exception:
        pass
    return names


def get_engine(name: str = "auto"):
    avail = available_engines()
    if not avail:
        raise RuntimeError("No OCR engine available (install rapidocr-onnxruntime).")
    if name == "auto" or name not in avail:
        name = avail[0]
    with _engines_lock:
        if name not in _engines:
            _engines[name] = _VisionEngine() if name == "vision" else _RapidEngine()
        return _engines[name]


def warm_up(name: str = "auto"):
    """Load models ahead of the first real request (Vision's first call takes many seconds)."""
    try:
        img = np.full((64, 256), 255, np.uint8)
        cv2.putText(img, "WARM 1", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
        get_engine(name).recognize(img)
    except Exception:
        pass


# ----------------------------------------------------------------------------- driver


def _tiles(h: int, w: int):
    def starts(n):
        if n <= TILE:
            return [0]
        step = TILE - OVERLAP
        s = list(range(0, n - TILE, step))
        return s + [n - TILE]

    for y in starts(h):
        for x in starts(w):
            yield x, y


def _overlap(a: TextItem, b: TextItem) -> float:
    """Intersection area / smaller box area, using axis-aligned bounds."""
    (ax0, ay0), (ax1, ay1) = a.quad.min(0), a.quad.max(0)
    (bx0, by0), (bx1, by1) = b.quad.min(0), b.quad.max(0)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    small = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
    return iw * ih / max(small, 1e-9)


def run_ocr(gray: np.ndarray, engine: str = "auto") -> list[TextItem]:
    """Recognize all text on the sheet. No confidence filtering here (callers filter)."""
    eng = get_engine(engine)
    h, w = gray.shape
    items: list[TextItem] = []
    for x0, y0 in _tiles(h, w):
        tile = gray[y0 : y0 + TILE, x0 : x0 + TILE]
        for text, quad, conf in eng.recognize(tile):
            text = text.strip()
            if not text or not any(ch.isalnum() for ch in text):
                continue  # lone dashes / bars are usually linework, not text
            items.append(TextItem(text, quad + [x0, y0], conf))

    # tiles overlap: keep one copy of each line (the most complete reading)
    items.sort(key=lambda t: (-len(t.text), -t.confidence))
    kept: list[TextItem] = []
    for t in items:
        if all(_overlap(t, k) < 0.5 for k in kept):
            kept.append(t)
    return kept


def text_ink(ink: np.ndarray, items: list[TextItem], inside: float = 0.85) -> np.ndarray:
    """Mask of the ink blobs that are text: connected components lying (almost) entirely
    inside a text box. A line passing under or through the lettering extends beyond the box,
    so it is not selected."""
    boxes = np.zeros(ink.shape, np.uint8)
    for t in items:
        cv2.fillPoly(boxes, [np.round(t.padded(0.2 * t.height)).astype(np.int32)], 255)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    within = np.bincount(lab[boxes > 0], minlength=n)
    sel = within >= inside * np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    sel[0] = False
    return np.where(sel[lab], 255, 0).astype(np.uint8)


def fit_to_ink(item: TextItem, glyphs: np.ndarray) -> TextItem:
    """Shrink the OCR box to the glyph ink it contains: exact baseline, height and extent.
    `glyphs` should be text_ink(), so nearby linework doesn't count."""
    ink = glyphs
    u = item.baseline
    v = np.array([u[1], -u[0]])
    q = item.padded(0.15 * item.height)
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int)
    H, W = ink.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return item
    poly = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(poly, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    ys, xs = np.nonzero((ink[y0:y1, x0:x1] > 0) & (poly > 0))
    if len(xs) < 8:
        return item
    P = np.stack([xs + x0 + 0.5, ys + y0 + 0.5], axis=1)
    pu, pv = P @ u, P @ v
    # pixel centres -> pixel edges: widen by half a pixel each side
    u0, u1 = np.percentile(pu, [0.5, 99.5]) + [-0.5, 0.5]
    v0, v1 = np.percentile(pv, [0.2, 99.8]) + [-0.5, 0.5]
    if v1 - v0 < 0.3 * item.height:  # implausible (e.g. box over a line): keep OCR's box
        return item
    corner = lambda a, b: a * u + b * v  # noqa: E731
    quad = np.array([corner(u0, v1), corner(u1, v1), corner(u1, v0), corner(u0, v0)])
    return TextItem(item.text, quad, item.confidence)
