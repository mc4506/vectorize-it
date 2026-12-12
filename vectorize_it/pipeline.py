"""Raster -> centerline vector pipeline tuned for architectural line drawings.

Stages
------
1. load       : any raster (PNG/TIFF/JPEG/BMP, 1-bit or 16-bit) or the first page of a PDF
2. sharpen    : optional unsharp mask to restore edge contrast lost to scanner blur
   binarize   : global Otsu / adaptive / manual threshold, auto-invert for negatives
3. clean      : close small gaps, remove specks, fill pinholes inside thick lines
4. skeletonize: thin ink to 1px centerlines; a distance transform gives stroke width
5. trace      : walk the skeleton into a graph (nodes = ends/junctions, edges = pixel paths)
6. prune      : drop short spurs that thinning creates at corners and line ends
7. chain      : merge edges through pass-through nodes into long polylines
8. simplify   : Douglas-Peucker
9. square up  : detect scan skew, snap near-orthogonal (and optionally 45 deg) segments,
                rebuild corners as exact line intersections, reconcile junctions
    text       : OCR results (ocr.py) are fitted to their glyphs and taken out of the linework
10. finish    : extend free ends by half the stroke width, classify thin/medium/heavy lines

All geometry is in image pixel coordinates (x right, y down); export.py converts units.
"""

from __future__ import annotations

import io
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d
from skimage.morphology import skeletonize

from . import curves as cv
from .ocr import TextItem, fit_to_ink, text_ink

Image.MAX_IMAGE_PIXELS = 500_000_000  # large-format scans are legitimately huge


# --------------------------------------------------------------------------- settings


@dataclass
class Settings:
    # trace a smoothly enlarged copy of the image: low-resolution drawings with lines only a
    # pixel or two apart separate cleanly. "auto" enlarges small images (see enlarge_factor).
    # All pixel settings stay in the original image's pixels.
    enlarge: str = "auto"  # "auto" | "1" (off) | "2" | "3" | "4"
    sharpen_amount: float = 0.0  # unsharp-mask strength applied before thresholding; 0 = off
    sharpen_radius_px: float = 2.0  # blur radius (sigma) of the unsharp mask; ~ the scan's blur
    threshold: str = "auto"  # "auto" (Otsu) | "adaptive" | "manual"
    manual_threshold: int = 128  # used when threshold == "manual"; pixels darker = ink
    invert: str = "auto"  # "auto" | "yes" | "no"  (yes = white lines on dark scan)
    despeckle_px: int = 20  # remove ink blobs (and fill holes) smaller than this area
    close_gaps_px: int = 1  # morphological closing radius, bridges tiny breaks
    prune_px: float = 8.0  # spurs shorter than this (or than the stroke width) are removed
    simplify_px: float = 1.2  # Douglas-Peucker tolerance
    min_length_px: float = 6.0  # isolated fragments shorter than this are dropped
    square_up: bool = True  # snap near-orthogonal segments
    snap_tolerance_deg: float = 5.0
    snap_45: bool = True  # also snap near-45 degree segments
    deskew: bool = True  # rotate output to cancel detected scan skew
    extend_ends: bool = True  # restore the half stroke lost at free line ends
    join_junctions: bool = True  # one line through junctions where it continues straight on
    join_angle_deg: float = 3.0  # how straight "straight on" must be
    bridge_gaps_px: float = 0.0  # join line ends facing each other across a gap; 0 = off
    curve_fit: str = "arcs"  # "off" | "arcs" (arcs + circles) | "arcs_splines" (+ freeform splines)
    curve_tolerance_px: float = 1.5  # max distance a fitted curve may stray from the traced pixels
    ornament_splines: bool = False  # freeform detail (carving, scrollwork) as smooth splines
    ocr_enabled: bool = True  # recognize text (the caller runs OCR and passes the results in)
    ocr_engine: str = "auto"  # "auto" | "vision" (macOS) | "rapid"
    ocr_min_confidence: float = 0.5
    ocr_remove_text: bool = True  # take recognized lettering out of the linework
    # line weights, as stroke width relative to the drawing's typical thin line
    medium_ratio: float = 1.3  # at least this much wider -> "medium"
    heavy_ratio: float = 2.2  # at least this much wider -> "heavy"

    @classmethod
    def from_dict(cls, d: dict | None) -> "Settings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k) and v is not None:
                cur = getattr(s, k)
                setattr(s, k, type(cur)(v) if not isinstance(cur, bool) else bool(v))
        return s


# --------------------------------------------------------------------------- results


@dataclass
class VPath:
    points: np.ndarray  # (N, 2) float, pixel coords
    closed: bool
    width: float  # measured stroke width in px
    weight: str = "thin"  # "thin" | "medium" | "heavy"
    curves: dict = field(default_factory=dict)  # segment index -> curves.Arc | curves.Spline
    circle: tuple | None = None  # (center, radius) when the whole path is a circle


@dataclass
class Result:
    width: int
    height: int
    paths: list[VPath]
    skew_deg: float
    ink: np.ndarray  # cleaned binary mask (uint8 0/255), for preview
    enhanced: np.ndarray | None = None  # sharpened grayscale, if sharpening was on
    texts: list[TextItem] = field(default_factory=list)  # recognized text, final coordinates
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- loading


def load_image(data: bytes, pdf_dpi: float = 300.0) -> tuple[np.ndarray, float | None]:
    """Return (grayscale uint8 image, dpi or None)."""
    if data[:5] == b"%PDF-":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(data)
        page = pdf[0]
        img = page.render(scale=pdf_dpi / 72.0, grayscale=True).to_pil().convert("L")
        return np.array(img), pdf_dpi

    im = Image.open(io.BytesIO(data))
    im.load()
    dpi = None
    raw = im.info.get("dpi")
    if raw and raw[0] and float(raw[0]) >= 100:  # 72/96 dpi tags are usually bogus on scans
        dpi = float(raw[0])

    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.array(im).astype(np.float64)
        lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
        a = np.clip((a - lo) / max(hi - lo, 1e-9) * 255, 0, 255)
        return a.astype(np.uint8), dpi
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.array(im.convert("L")), dpi


# --------------------------------------------------------------------------- raster stages


def sharpen(gray: np.ndarray, s: Settings) -> np.ndarray:
    """Unsharp mask: gray + amount * (gray - blur(gray)).

    Restores edge contrast lost to scanner/lens blur, so faint lines survive thresholding
    and closely spaced parallel lines (double walls, window frames) stay apart."""
    if s.sharpen_amount <= 0 or s.sharpen_radius_px <= 0:
        return gray
    blur = cv2.GaussianBlur(gray, (0, 0), s.sharpen_radius_px)
    a = float(s.sharpen_amount)
    return cv2.addWeighted(gray, 1.0 + a, blur, -a, 0)  # saturates to 0..255


def binarize(gray: np.ndarray, s: Settings) -> np.ndarray:
    """Return ink mask (uint8, 255 = ink)."""
    if s.threshold == "adaptive":
        block = max(31, (min(gray.shape) // 40) | 1)
        g = cv2.GaussianBlur(gray, (3, 3), 0)
        ink = cv2.adaptiveThreshold(
            g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 15
        )
    elif s.threshold == "manual":
        ink = np.where(gray < int(s.manual_threshold), 255, 0).astype(np.uint8)
    else:
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if s.invert == "yes" or (s.invert == "auto" and np.count_nonzero(ink) > ink.size * 0.5):
        ink = 255 - ink
    return ink


def clean(ink: np.ndarray, s: Settings) -> np.ndarray:
    if s.close_gaps_px > 0:
        r = int(s.close_gaps_px)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)

    if s.despeckle_px > 0:
        # remove small ink blobs
        n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= s.despeckle_px
        keep[0] = False
        ink = np.where(keep[lab], 255, 0).astype(np.uint8)
        del lab
        # fill pinholes inside thick strokes (they would become skeleton loops)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(255 - ink, connectivity=4)
        hole = stats[:, cv2.CC_STAT_AREA] < max(4, s.despeckle_px // 2)
        ink[hole[lab]] = 255
    return ink


# --------------------------------------------------------------------------- skeleton graph


@dataclass
class _Edge:
    a: int | None  # node id at start (None = free / loop)
    b: int | None
    pts: np.ndarray  # (N,2) float
    width: float

    @property
    def length(self) -> float:
        return _polylen(self.pts)


def _polylen(p: np.ndarray, closed: bool = False) -> float:
    if len(p) < 2:
        return 0.0
    d = np.diff(p, axis=0)
    L = float(np.hypot(d[:, 0], d[:, 1]).sum())
    if closed:
        L += float(np.hypot(*(p[0] - p[-1])))
    return L


def cross_sections(ink: np.ndarray, skel: np.ndarray) -> np.ndarray:
    """For each skeleton pixel, the number of ink pixels closer to it than to any other
    skeleton pixel. Divided by the centerline step length this is the local stroke width,
    measured continuously (a distance transform only gives whole-pixel steps)."""
    src = np.where(skel, 0, 255).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    counts = np.bincount(labels[ink > 0], minlength=int(labels.max()) + 1)
    out = np.zeros(skel.shape, np.float32)
    out[skel] = counts[labels[skel]]
    return out


def trace_skeleton(skel: np.ndarray, xsec: np.ndarray, break_ratio: float = 1.8):
    """Turn a 1px skeleton into nodes (positions) and edges (pixel paths).
    `xsec` is cross_sections(): ink area owned by each skeleton pixel."""
    sk = np.pad(skel.astype(np.uint8), 1)
    H, W = sk.shape
    kern = np.ones((3, 3), np.float32)
    kern[1, 1] = 0
    deg = cv2.filter2D(sk, cv2.CV_16S, kern, borderType=cv2.BORDER_CONSTANT)
    deg[sk == 0] = 0

    junction = ((deg >= 3) & (sk > 0)).astype(np.uint8)
    endpoint = (deg == 1) & (sk > 0)

    # junction pixels that touch each other form one node
    nj, jlab = cv2.connectedComponents(junction, connectivity=8)
    node_of: dict[int, int] = {}
    node_pos: list[tuple[float, float]] = []

    jflat = jlab.ravel()
    jidx = np.flatnonzero(jflat)
    if len(jidx):
        labs = jflat[jidx]
        order = np.argsort(labs, kind="stable")
        jidx, labs = jidx[order], labs[order]
        splits = np.flatnonzero(np.diff(labs)) + 1
        for group in np.split(jidx, splits):
            nid = len(node_pos)
            ys, xs = np.divmod(group, W)
            node_pos.append((xs.mean() - 1, ys.mean() - 1))
            for p in group.tolist():
                node_of[p] = nid
    for p in np.flatnonzero(endpoint.ravel()).tolist():
        y, x = divmod(p, W)
        node_of[p] = len(node_pos)
        node_pos.append((x - 1.0, y - 1.0))

    skb = sk.ravel().tobytes()
    visited = bytearray(len(skb))
    offs = (-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1)
    xflat = np.pad(xsec, 1).ravel()

    raw_edges: list[tuple[int | None, int | None, list[int]]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for p, a in node_of.items():
        for o in offs:
            q = p + o
            if not skb[q]:
                continue
            if q in node_of:
                b = node_of[q]
                if b != a:
                    key = (min(p, q), max(p, q))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        raw_edges.append((a, b, [p, q]))
                continue
            if visited[q]:
                continue
            path = [p, q]
            visited[q] = 1
            prev, cur = p, q
            end_node = None
            while True:
                nxt = None
                for o2 in offs:
                    r = cur + o2
                    if r == prev or not skb[r]:
                        continue
                    if r in node_of:
                        nxt = r
                        break
                    if not visited[r]:
                        nxt = r
                if nxt is None:
                    break
                path.append(nxt)
                if nxt in node_of:
                    end_node = node_of[nxt]
                    break
                visited[nxt] = 1
                prev, cur = cur, nxt
            raw_edges.append((a, end_node, path))

    # closed loops with no node on them (e.g. a circle)
    for s0 in np.flatnonzero((deg.ravel() == 2) & (sk.ravel() > 0)).tolist():
        if visited[s0]:
            continue
        visited[s0] = 1
        path = [s0]
        prev, cur = -1, s0
        while True:
            nxt = None
            for o in offs:
                r = cur + o
                if r != prev and skb[r] and not visited[r]:
                    nxt = r
                    break
            if nxt is None:
                break
            visited[nxt] = 1
            path.append(nxt)
            prev, cur = cur, nxt
        if len(path) > 2:
            # anchor the ring on a node so it is chained (and split by weight) as a closed loop
            path.append(s0)
            y, x = divmod(s0, W)
            nid = len(node_pos)
            node_pos.append((x - 1.0, y - 1.0))
            raw_edges.append((nid, nid, path))

    pos = np.array(node_pos, dtype=np.float64).reshape(-1, 2)
    jpos = {i: pos[i] for i in range(len(pos))}
    edges: list[_Edge] = []
    for a, b, path in raw_edges:
        arr = np.asarray(path)
        ys, xs = np.divmod(arr, W)
        pts = np.stack([xs - 1.0, ys - 1.0], axis=1)
        if a is not None:
            pts[0] = jpos[a]
        if b is not None:
            pts[-1] = jpos[b]
        # local width = owned ink area / local centerline length (1 straight, 1.41 diagonal)
        if len(pts) > 1:
            step = np.hypot(*np.diff(pts, axis=0).T)
            run = np.empty(len(pts))
            run[0], run[-1] = step[0] / 2, step[-1] / 2
            run[1:-1] = (step[:-1] + step[1:]) / 2
        else:
            run = np.ones(1)
        w = xflat[arr] / np.maximum(run, 0.5)
        # one continuous stroke can change weight (e.g. wall running into a door leaf):
        # split there so each piece keeps its own width
        cuts = _width_breaks(w, ratio=break_ratio)
        bounds = [0, *cuts, len(arr) - 1]
        ends = [a]
        for c in cuts:
            nid = len(jpos)
            jpos[nid] = pts[c]
            ends.append(nid)
        ends.append(b)
        for k in range(len(bounds) - 1):
            i0, i1 = bounds[k], bounds[k + 1]
            # skip the end pixels: at junctions and line tips they own extra ink
            inner = w[i0 + 1 : i1] if i1 - i0 > 2 else w[i0 : i1 + 1]
            # per-pixel ownership is lumpy where the centerline steps diagonally (curves,
            # slight angles) but averages out; trim junction/tip spikes and take the mean
            lo, hi = np.percentile(inner, [5, 95])
            mid = inner[(inner >= lo) & (inner <= hi)]
            width = float(mid.mean()) if len(mid) else float(np.median(inner))
            edges.append(_Edge(ends[k], ends[k + 1], pts[i0 : i1 + 1].copy(), max(width, 1.0)))
    pos = np.array([jpos[i] for i in range(len(jpos))]).reshape(-1, 2)
    return pos, edges


def _width_breaks(w: np.ndarray, ratio: float = 1.8) -> list[int]:
    """Indices along a path where stroke width jumps by more than `ratio` and stays."""
    n = len(w)
    # compare windows about one stroke-width long: edge raggedness on a wide stroke varies
    # over that scale and must not read as a weight change
    k = max(6, int(np.median(w)) if n else 6)
    if n < 4 * k:
        return []
    lw = np.log(np.maximum(uniform_filter1d(w, size=2 * k + 1, mode="nearest"), 1.0))
    diff = np.zeros(n)
    diff[k : n - k] = np.abs(lw[2 * k :] - lw[: n - 2 * k])
    hot = diff > math.log(ratio)
    # don't cut inside (or just outside) a stroke the path runs into: where a thin line
    # crosses a wall its width reads high for about one wall width beyond the wall's edge
    margin = max(2 * k, int(np.ceil(1.5 * w.max())))
    cuts = []
    i = 0
    while i < n:
        if hot[i]:
            j = i
            while j < n and hot[j]:
                j += 1
            c = i + int(np.argmax(diff[i:j]))
            if margin <= c <= n - margin and (not cuts or c - cuts[-1] >= 2 * k):
                cuts.append(c)
            i = j
        else:
            i += 1
    return cuts


def _ref_width(widths, lengths) -> float:
    """The drawing's typical thin line: length-weighted 20th-percentile stroke width."""
    if not len(widths):
        return 1.0
    ws, ls = np.asarray(widths, float), np.asarray(lengths, float)
    order = np.argsort(ws)
    cum = np.cumsum(ls[order])
    return float(ws[order][min(np.searchsorted(cum, cum[-1] * 0.2), len(ws) - 1)])


def _degrees(edges: list[_Edge]) -> dict[int, int]:
    d: dict[int, int] = defaultdict(int)
    for e in edges:
        if e.a is not None:
            d[e.a] += 1
        if e.b is not None:
            d[e.b] += 1
    return d


def _node_widths(edges: list[_Edge]) -> dict[int, float]:
    """Widest stroke meeting at each node."""
    w: dict[int, float] = defaultdict(float)
    for e in edges:
        for n in (e.a, e.b):
            if n is not None:
                w[n] = max(w[n], e.width)
    return w


def prune(edges: list[_Edge], s: Settings) -> list[_Edge]:
    for _ in range(3):
        deg = _degrees(edges)
        nw = _node_widths(edges)
        out = []
        changed = False
        for e in edges:
            L = e.length
            da = deg.get(e.a, 0) if e.a is not None else 0
            db = deg.get(e.b, 0) if e.b is not None else 0
            is_spur = (da <= 1 and db >= 3) or (db <= 1 and da >= 3)
            # a spur is noise if it barely sticks out of the stroke it hangs off
            hub = e.b if db >= 3 else e.a
            spur_len = s.prune_px + 0.5 * nw.get(hub, 0.0) if is_spur else 0.0
            tiny_loop = e.a is not None and e.a == e.b and L < 3 * e.width + 4
            if (is_spur and L < spur_len) or tiny_loop:
                changed = True
                continue
            out.append(e)
        edges = out
        if not changed:
            break
    return edges


@dataclass
class _Chain:
    pts: np.ndarray
    a: int | None
    b: int | None
    closed: bool
    width: float
    end_snap: tuple[bool, bool] = (False, False)  # are first/last segments grid-snapped
    raw: np.ndarray | None = None  # dense pixel chain before simplification
    curves: dict = field(default_factory=dict)
    circle: tuple | None = None


def build_chains(edges: list[_Edge], weight_of=lambda w: "thin") -> list[_Chain]:
    """Join edges through nodes of degree 2 into long polylines."""
    deg = _degrees(edges)
    inc: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, e in enumerate(edges):
        if e.a is not None:
            inc[e.a].append((i, 0))
        if e.b is not None:
            inc[e.b].append((i, 1))
    used = [False] * len(edges)

    def soft(n):
        """Pass-through node: exactly two edges of the same line weight."""
        if n is None or deg.get(n, 0) != 2:
            return False
        w = [edges[j].width for j, _ in inc[n]]
        return weight_of(w[0]) == weight_of(w[1]) or max(w) <= 1.2 * min(w)

    def walk(i: int, from_end: int):
        e = edges[i]
        used[i] = True
        pts = [e.pts if from_end == 0 else e.pts[::-1]]
        lens = [e.length]
        widths = [e.width]
        start = e.a if from_end == 0 else e.b
        cur = e.b if from_end == 0 else e.a
        while soft(cur) and cur != start:
            nxt = next(((j, end) for j, end in inc[cur] if not used[j]), None)
            if nxt is None:
                break
            j, end = nxt
            f = edges[j]
            used[j] = True
            seg = f.pts if end == 0 else f.pts[::-1]
            pts.append(seg[1:])
            lens.append(f.length)
            widths.append(f.width)
            cur = f.b if end == 0 else f.a
        P = np.concatenate(pts)
        w = float(np.average(widths, weights=np.maximum(lens, 1e-6)))
        closed = start is not None and start == cur and len(P) > 3
        if closed:
            P = P[:-1]
        return _Chain(P, start, None if closed else cur, closed, w)

    chains = []
    for i, e in enumerate(edges):
        if used[i]:
            continue
        if not soft(e.a):
            chains.append(walk(i, 0))
        elif not soft(e.b):
            chains.append(walk(i, 1))
    for i, e in enumerate(edges):  # what's left: rings of soft nodes / node-less loops
        if not used[i]:
            c = walk(i, 0)
            if e.a is None and e.b is None:  # node-less loop came back with duplicate point
                c.closed, c.pts = True, c.pts[:-1]
            chains.append(c)
    return chains


# --------------------------------------------------------------------------- geometry


def simplify(P: np.ndarray, eps: float, closed: bool) -> np.ndarray:
    if len(P) < 3 or eps <= 0:
        return P
    out = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), eps, closed)
    return out.reshape(-1, 2).astype(np.float64)


def estimate_skew(chains: list[np.ndarray], closed: list[bool], skip: list[set] | None = None) -> float:
    """Length-weighted dominant orientation modulo 90 deg, in degrees (-45, 45].
    `skip` lists, per chain, segment indices to ignore (chords of curves point every way)."""
    vx = vy = 0.0
    for n, (P, c) in enumerate(zip(chains, closed)):
        Q = np.vstack([P, P[:1]]) if c else P
        d = np.diff(Q, axis=0)
        L = np.hypot(d[:, 0], d[:, 1])
        m = L > 10
        if skip and skip[n]:
            m[list(skip[n])] = False
        if not m.any():
            continue
        th = np.arctan2(d[m, 1], d[m, 0])
        vx += float((L[m] * np.cos(4 * th)).sum())
        vy += float((L[m] * np.sin(4 * th)).sum())
    if vx == 0 and vy == 0:
        return 0.0
    return math.degrees(math.atan2(vy, vx) / 4)


def _intersect(m1, d1, m2, d2, fallback, max_shift):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 0.05:  # nearly parallel: average the two projections
        p1 = m1 + d1 * np.dot(fallback - m1, d1)
        p2 = m2 + d2 * np.dot(fallback - m2, d2)
        return (p1 + p2) / 2
    w = m2 - m1
    t = (w[0] * d2[1] - w[1] * d2[0]) / cross
    p = m1 + t * d1
    if np.hypot(*(p - fallback)) > max_shift:
        return fallback
    return p


@dataclass
class _Line:
    m: np.ndarray  # a point on the line
    d: np.ndarray  # unit direction
    start: np.ndarray  # original segment end points (fallbacks)
    end: np.ndarray
    length: float
    snap: int | None  # snapped direction class, None = free angle
    width: float = 1.0  # stroke width of the polyline it came from


def fit_lines(P: np.ndarray, closed: bool, width: float, offset_deg: float, s: Settings) -> list[_Line]:
    """One infinite line per polyline segment, snapped to the drawing's grid where close."""
    n = len(P)
    nseg = n if closed else n - 1
    step = 45.0 if s.snap_45 else 90.0
    classes = round(180 / step)
    min_seg = max(3 * s.simplify_px, 6.0)
    corner = max(2 * s.simplify_px, 0.9 * width)

    # segments of sampled curves keep their own angles (they are fitted as arcs later)
    curvy = cv.curvy_segments(P, closed, s.curve_tolerance_px, width) if s.curve_fit != "off" else set()
    lines: list[_Line] = []
    for i in range(nseg):
        p, q = P[i], P[(i + 1) % n]
        d = q - p
        L = float(np.hypot(*d))
        if L < 1e-9:
            continue
        th = math.degrees(math.atan2(d[1], d[0]))
        snap = None
        if L >= min_seg and i not in curvy:
            rel = th - offset_deg
            k = round(rel / step)
            if abs(rel - k * step) <= s.snap_tolerance_deg:
                th = offset_deg + k * step
                snap = k % classes
        r = math.radians(th)
        lines.append(_Line((p + q) / 2, np.array([math.cos(r), math.sin(r)]), p, q, L, snap, width))

    # drop short un-snapped "chamfers" (one segment or a short run of them) between two
    # snapped, non-parallel segments (rounded corners from thick strokes) so the corner
    # becomes a crisp intersection
    m = len(lines)
    if m > 2:
        drop: set[int] = set()
        i = 0
        while i < m:
            if lines[i].snap is not None:
                i += 1
                continue
            j = i  # run of un-snapped segments i..j
            while j + 1 < (m if not closed else i + m - 1) and lines[(j + 1) % m].snap is None:
                j += 1
            run = [k % m for k in range(i, j + 1)]
            prv, nxt = i - 1, j + 1
            if closed or (prv >= 0 and nxt < m):
                a_, b_ = lines[prv % m], lines[nxt % m]
                cross = a_.d[0] * b_.d[1] - a_.d[1] * b_.d[0]
                total = sum(lines[k].length for k in run)
                if (
                    len(run) <= 3 and total < (corner if len(run) == 1 else 1.5 * corner)
                    and a_.snap is not None and b_.snap is not None and abs(cross) > 0.5
                ):
                    drop.update(run)
            i = j + 1
        lines = [ln for k, ln in enumerate(lines) if k not in drop]
    return lines


def align_lines(all_lines: list[list[_Line]], offset_deg: float, s: Settings):
    """Snap parallel lines that are nearly coincident onto one shared line, drawing-wide.
    A wall traced as several pieces then lies on exactly one line."""
    step = 45.0 if s.snap_45 else 90.0

    def tol(ln: _Line) -> float:  # two distinct lines cannot both sit inside one stroke
        return max(1.0, s.simplify_px, 0.3 * ln.width)

    groups: dict[int, list[_Line]] = defaultdict(list)
    for lines in all_lines:
        for ln in lines:
            if ln.snap is not None:
                groups[ln.snap].append(ln)
    for k, lines in groups.items():
        r = math.radians(offset_deg + k * step)
        nrm = np.array([-math.sin(r), math.cos(r)])
        offs = np.array([float(np.dot(ln.m, nrm)) for ln in lines])
        order = np.argsort(offs)
        cluster = [order[0]]
        for a, b in zip(order[:-1], order[1:]):
            t = min(tol(lines[a]), tol(lines[b]))
            if offs[b] - offs[a] <= t and offs[b] - offs[cluster[0]] <= 2 * tol(lines[cluster[0]]):
                cluster.append(b)
                continue
            _settle(lines, offs, cluster, nrm)
            cluster = [b]
        _settle(lines, offs, cluster, nrm)


def _settle(lines, offs, cluster, nrm):
    if len(cluster) < 2:
        return
    w = np.array([lines[i].length for i in cluster])
    target = float(np.average(offs[cluster], weights=w))
    for i in cluster:
        lines[i].m = lines[i].m + (target - offs[i]) * nrm


def _intersect(a: _Line, b: _Line, max_shift: float) -> np.ndarray:
    fallback = (a.end + b.start) / 2
    cross = a.d[0] * b.d[1] - a.d[1] * b.d[0]
    if abs(cross) < 0.05:  # nearly parallel: average the two projections
        p1 = a.m + a.d * np.dot(fallback - a.m, a.d)
        p2 = b.m + b.d * np.dot(fallback - b.m, b.d)
        return (p1 + p2) / 2
    w = b.m - a.m
    t = (w[0] * b.d[1] - w[1] * b.d[0]) / cross
    p = a.m + t * a.d
    return fallback if np.hypot(*(p - fallback)) > max_shift else p


def lines_to_points(lines: list[_Line], P: np.ndarray, closed: bool, max_shift: float) -> np.ndarray:
    """Rebuild polyline vertices as intersections of consecutive lines."""
    out = []
    if closed:
        for i in range(len(lines)):
            out.append(_intersect(lines[i - 1], lines[i], max_shift))
    else:
        f, l = lines[0], lines[-1]
        out.append(f.m + f.d * np.dot(P[0] - f.m, f.d))
        for i in range(1, len(lines)):
            out.append(_intersect(lines[i - 1], lines[i], max_shift))
        out.append(l.m + l.d * np.dot(P[-1] - l.m, l.d))
    return np.array(out)


def _dedupe(P: np.ndarray, closed: bool, tol: float = 0.25) -> np.ndarray:
    if len(P) < 2:
        return P
    keep = [P[0]]
    for p in P[1:]:
        if np.hypot(*(p - keep[-1])) > tol:
            keep.append(p)
    if closed and len(keep) > 2 and np.hypot(*(keep[0] - keep[-1])) <= tol:
        keep.pop()
    if not closed and len(keep) == 1:
        keep.append(P[-1])
    return np.array(keep)


def _drop_collinear(P: np.ndarray, closed: bool, tol: float = 0.3) -> np.ndarray:
    """Remove interior vertices that lie (almost) on the line through their neighbours."""
    pts = list(P)
    changed = True
    while changed and len(pts) > (3 if closed else 2):
        changed = False
        n = len(pts)
        rng = range(n) if closed else range(1, n - 1)
        for i in rng:
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            ac = c - a
            L = np.hypot(*ac)
            if L < 1e-9:
                continue
            dist = abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / L
            between = np.dot(b - a, ac) > 0 and np.dot(c - b, ac) > 0
            if dist < tol and between:
                del pts[i]
                changed = True
                break
    return np.array(pts)


def reconcile_junctions(chains: list["_Chain"]):
    """Make all chain ends meeting at a node share one exact point. Snapped end segments
    keep their angle (their end slides along its own line); free ones go to the point."""
    ends: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ci, c in enumerate(chains):
        if c.closed or len(c.pts) < 2:
            continue
        if c.a is not None:
            ends[c.a].append((ci, 0))
        if c.b is not None:
            ends[c.b].append((ci, -1))
    for refs in ends.values():
        if len(refs) < 2:
            continue
        A = np.zeros((2, 2))
        rhs = np.zeros(2)
        pts, info = [], []
        for ci, idx in refs:
            P = chains[ci].pts
            p = P[idx]
            q = P[1] if idx == 0 else P[-2]
            d = q - p
            n = np.hypot(*d)
            pts.append(p)
            snapped = chains[ci].end_snap[0 if idx == 0 else 1]
            info.append((ci, idx, p, d / n if n > 1e-9 else None, snapped))
            if n < 1e-9:
                continue
            d = d / n
            M = np.eye(2) - np.outer(d, d)
            wgt = 4.0 if snapped else 1.0  # trust squared-up lines more
            A += wgt * M
            rhs += wgt * (M @ p)
        mean = np.mean(pts, axis=0)
        lam = 1e-3
        x = np.linalg.solve(A + lam * np.eye(2), rhs + lam * mean)
        if np.hypot(*(x - mean)) > 3 * max(chains[ci].width for ci, _ in refs) + 4:
            x = mean
        for ci, idx, p, d, snapped in info:
            P = chains[ci].pts
            if snapped and d is not None and len(P) > 1:
                P[idx] = p + d * np.dot(x - p, d)
            else:
                P[idx] = x


def trim_junction_tails(c: _Chain, deg: dict[int, int], nw: dict[int, float], s: Settings):
    """Where a thin line runs into a thick one, the skeleton bends toward the thick
    stroke's centerline. Drop that bent end segment so the line can be extended straight."""
    if c.closed:
        return
    for idx, node in ((0, c.a), (-1, c.b)):
        if len(c.pts) < 3 or node is None or deg.get(node, 0) < 3:
            continue
        hub_w = nw.get(node, 0.0)
        if hub_w <= c.width * 1.3:
            continue
        # drop every vertex lying inside the thick stroke (within ~its half-width of the
        # junction, allowing for lines that enter at an angle)
        hub = c.pts[0].copy() if idx == 0 else c.pts[-1].copy()
        reach = 0.6 * hub_w + 2 * s.simplify_px
        while len(c.pts) > 2:
            nxt = c.pts[1] if idx == 0 else c.pts[-2]
            if np.hypot(*(nxt - hub)) >= reach:
                break
            c.pts = c.pts[1:] if idx == 0 else c.pts[:-1]
        # the remaining end segment still starts at a bent vertex; drop it too if short
        if len(c.pts) > 2:
            seg = c.pts[1] - c.pts[0] if idx == 0 else c.pts[-1] - c.pts[-2]
            if np.hypot(*seg) < reach:
                c.pts = c.pts[1:] if idx == 0 else c.pts[:-1]


def _point_back(P: np.ndarray, dist: float) -> np.ndarray:
    """The point `dist` along polyline P from its first vertex (or its far end if shorter).
    Directions measured over this stretch ignore the little kinks junctions leave."""
    walked = 0.0
    for a, b in zip(P[:-1], P[1:]):
        L = float(np.hypot(*(b - a)))
        if walked + L >= dist:
            return a + (b - a) * ((dist - walked) / max(L, 1e-9))
        walked += L
    return P[-1]


def _end_heading(P: np.ndarray, skip: float, span: float) -> float | None:
    """Outward heading (radians) of polyline P at P[0], allowing for its bend: the heading
    over [skip, skip + span] from the end, extrapolated to the end using the turn relative to
    the next span back. A piece too short for that gives its overall direction."""
    L = _polylen(P)
    if L < 1e-6:
        return None
    if L < skip + 2 * span:
        d = P[0] - _point_back(P, min(L, skip + span))
        return math.atan2(d[1], d[0]) if np.hypot(*d) > 1e-9 else None
    d = _point_back(P, skip) - _point_back(P, skip + span)
    d2 = _point_back(P, skip + span) - _point_back(P, skip + 2 * span)
    th, th2 = math.atan2(d[1], d[0]), math.atan2(d2[1], d2[0])
    turn = (th - th2 + math.pi) % (2 * math.pi) - math.pi
    return th + turn * (skip + span / 2) / span


def _smooth_joins(P: np.ndarray, closed: bool, marks, nw: dict[int, float], width: float, s: Settings) -> np.ndarray:
    """Pieces joined at a junction often meet with a small jog or hook inside the junction's
    ink blob. Around each join, drop the vertices near the junction point if they all lie
    close to the straight line between the vertices just outside it."""
    n = len(P)
    tol = max(s.simplify_px, 0.3 * width) + 0.5
    drop: set[int] = set()
    for lo, hi, c, node in marks:
        r = 0.6 * max(nw.get(node, 0.0), width) + 2 * s.simplify_px + 1.0
        near = lambda k: np.hypot(*(P[k % n] - c)) <= r  # noqa: E731
        a, b = lo, hi
        if b < a:  # wraps around the start of a closed loop
            b += n
        while (a - 1 >= 0 or closed) and b - (a - 1) < n - 1 and near(a - 1):
            a -= 1
        while (b + 1 < n or closed) and (b + 1) - a < n - 1 and near(b + 1):
            b += 1
        if not closed and (a == 0 or b >= n - 1):
            continue  # the window reaches the end of the line: nothing to straighten to
        # straighten to the nearest vertices that are still kept, and check every vertex in
        # between, including ones earlier joins dropped: a run of short pieces must not
        # collapse, one harmless-looking step at a time, into a single chord
        a -= 1
        while (a % n) in drop and b - a < n - 1 and (a - 1 >= 0 or closed):
            a -= 1
        b += 1
        while (b % n) in drop and b - a < n - 1 and (b + 1 < n or closed):
            b += 1
        if (a % n) in drop or (b % n) in drop:
            continue
        A, B = P[a % n], P[b % n]
        d = B - A
        L = float(np.hypot(*d))
        if L < 1e-9:
            continue
        span = [k % n for k in range(a + 1, b)]
        off = np.abs(d[0] * (P[span, 1] - A[1]) - d[1] * (P[span, 0] - A[0])) / L
        t = ((P[span] - A) @ d) / (L * L)
        if np.all(off <= tol) and np.all((t > 0) & (t < 1)):
            drop.update(span)
    if not drop or n - len(drop) < (3 if closed else 2):
        return P
    return P[[k for k in range(n) if k not in drop]]


def join_chains(chains: list[_Chain], s: Settings, deg: dict[int, int], nw: dict[int, float], same_weight) -> tuple[list[_Chain], int, int]:
    """Merge pieces of what is really one line.

    * through junctions: at a node where another line touches or crosses, the two pieces that
      continue straight on (within join_angle_deg) become one polyline. A T keeps its stem
      separate; an X becomes two long lines.
    * across gaps (bridge_gaps_px > 0): free line ends that face each other along the same
      line, no further apart than the limit, are joined with a straight segment.

    Only pieces of the same line weight are joined. Returns (chains, joins, bridges)."""
    from scipy.spatial import cKDTree

    cos_tol = math.cos(math.radians(s.join_angle_deg))
    ends = []  # (chain, which end 0/1, point, outward unit direction, node)
    for ci, c in enumerate(chains):
        if c.closed or len(c.pts) < 2:
            continue
        for which in (0, 1):
            P = c.pts if which == 0 else c.pts[::-1]
            node = c.a if which == 0 else c.b
            # direction of the line itself, skipping any hook inside the junction blob
            skip = min(0.6 * max(nw.get(node, 0.0), c.width) + 2.0, 0.3 * _polylen(c.pts))
            span = max(15.0, 2 * c.width)
            d = _point_back(P, skip) - _point_back(P, skip + span)
            n = float(np.hypot(*d))
            if n > 1e-9:
                # the end's own heading, allowing for the line's bend. Measured on the traced
                # pixels where available: simplification cuts across curves, so the polyline's
                # end segment can point well off the curve's real heading at the junction
                R = c.raw if c.raw is not None and len(c.raw) > 4 else c.pts
                R = R if which == 0 else R[::-1]
                te = _end_heading(R, skip, max(12.0, 2 * c.width))
                if te is None:
                    te = math.atan2(d[1], d[0])
                ends.append((ci, which, P[0], d / n, node, np.array([math.cos(te), math.sin(te)])))

    def bend(i: int, j: int) -> float:
        """How far (radians) end j is from continuing end i, curvature allowed for."""
        return math.acos(max(-1.0, min(1.0, float(np.dot(ends[i][5], -ends[j][5])))))

    paired: set[tuple[int, int]] = set()
    ends_node = {(e[0], e[1]): e[4] for e in ends}
    ends_pt = {(e[0], e[1]): e[2] for e in ends}
    cands = []  # (score, end index i, end index j, is_gap)

    tan_tol = math.tan(math.radians(s.join_angle_deg))

    def facing(e1, e2, overlap: float) -> tuple[bool, float]:
        """Do two ends continue each other along one straight line? -> (ok, distance).
        They must point in opposite directions, and the second must lie on the first's line
        (sideways offset within the angle tolerance, plus a pixel of slack)."""
        if float(np.dot(e1[3], -e2[3])) < cos_tol:
            return False, 0.0
        g = e2[2] - e1[2]
        along = float(np.dot(g, e1[3]))
        side = abs(float(e1[3][0] * g[1] - e1[3][1] * g[0]))
        ok = along >= -overlap and side <= tan_tol * abs(along) + 1.5
        return ok, float(np.hypot(*g))

    def pair_up(idx: list[int], radius, overlap: float) -> None:
        if len(idx) < 2:
            return
        tree = cKDTree(np.array([ends[k][2] for k in idx]))
        for x, y in tree.query_pairs(float(max(radius(k) for k in idx))):
            i, j = idx[x], idx[y]
            e1, e2 = ends[i], ends[j]
            if e1[0] == e2[0] or not same_weight(chains[e1[0]].width, chains[e2[0]].width):
                continue
            ok, L = facing(e1, e2, overlap)
            if ok and L <= min(radius(i), radius(j)):
                cands.append((bend(i, j) + L, i, j, L >= 0.5))
                paired.add((min(i, j), max(i, j)))

    is_free = [e[4] is None or deg.get(e[4], 0) <= 1 for e in ends]
    if s.join_junctions:
        # ends at junctions: the continuation may stop at a neighbouring junction point
        # (a line crossing a thick stroke often thins to two junctions a few px apart),
        # so look within the width of the widest stroke there
        hub = lambda k: 3 * max(nw.get(ends[k][4], 0.0), chains[ends[k][0]].width) + 3.0  # noqa: E731
        # at a junction the two pieces may overlap a little inside the thick stroke
        pair_up([k for k in range(len(ends)) if not is_free[k]], hub, overlap=float("inf"))
    if s.bridge_gaps_px > 0:
        pair_up([k for k in range(len(ends)) if is_free[k]], lambda k: s.bridge_gaps_px, overlap=1.0)
    if s.join_junctions and s.curve_fit != "off":
        # a curve (an arch ring, say) that other lines butt into is cut into short pieces
        # that bend a little from one to the next: too little to be arcs on their own. At a
        # junction, rejoin the two ends that clearly continue each other, so the curve can
        # be fitted as a whole. Straighter continuations are paired first (lower score).
        by_node = defaultdict(list)
        for k, e in enumerate(ends):
            if not is_free[k]:
                by_node[e[4]].append(k)
        max_bend = math.radians(CURVE_JOIN_DEG)
        for ks in by_node.values():
            if len(ks) < 3:
                continue
            dev = {(i, j): bend(i, j) for i in ks for j in ks if i < j}
            for (i, j), b_ij in dev.items():
                if b_ij > max_bend or (i, j) in paired:
                    continue  # too bent, or already a straight candidate
                if ends[i][0] == ends[j][0] or not same_weight(chains[ends[i][0]].width, chains[ends[j][0]].width):
                    continue
                # each must be the other's best continuation at this junction
                if any(v < b_ij for (a, b_), v in dev.items() if (a, b_) != (i, j) and ({a, b_} & {i, j})):
                    continue
                cands.append((b_ij, i, j, False))

    partner: dict[tuple[int, int], tuple[int, int, bool]] = {}
    joins = bridges = 0
    for _, i, j, gap in sorted(cands, key=lambda t: t[0]):
        a, b = ends[i][:2], ends[j][:2]
        if a in partner or b in partner:
            continue
        partner[a] = (*b, gap)
        partner[b] = (*a, gap)
        if is_free[i] and is_free[j]:
            bridges += 1
        else:
            joins += 1
    if not partner:
        return chains, 0, 0

    # a line joined across two junction points a few px apart leaves the short stub between
    # them (part of the crossing) lying on top of the joined line: drop it
    out, seen = [], set()
    spans = {}
    for (ci, w_), (cj, wj, gap) in partner.items():
        u, v = ends_node.get((ci, w_)), ends_node.get((cj, wj))
        if gap and u is not None and v is not None and u != v:
            spans[frozenset((u, v))] = max(spans.get(frozenset((u, v)), 0.0), float(np.hypot(*(ends_pt[(ci, w_)] - ends_pt[(cj, wj)]))))
    for ci, c in enumerate(chains):
        key = frozenset((c.a, c.b))
        if (ci, 0) not in partner and (ci, 1) not in partner and key in spans and _polylen(c.pts) <= spans[key] + 2.0:
            seen.add(ci)
    for ci, c in enumerate(chains):
        if ci in seen:
            continue
        if c.closed:
            out.append(c)
            seen.add(ci)
            continue
        # walk back to the first piece of this line (state: chain, end we enter it by)
        cur, cycle = (ci, 0), False
        while (cur[0], cur[1]) in partner:
            pj, pw, _ = partner[(cur[0], cur[1])]
            cur = (pj, 1 - pw)
            if cur[0] == ci:
                cycle = True
                break
        first = cur
        pts, raws, lens, widths = [], [], [], []
        marks = []  # (first index, last index, junction point, node) of each join
        count = 0
        snap0 = snap1 = False
        node0 = node1 = None
        gap_before = False
        while True:
            k, entry = cur
            seen.add(k)
            ch = chains[k]
            P = ch.pts if entry == 0 else ch.pts[::-1]
            R = None if ch.raw is None else (ch.raw if entry == 0 else ch.raw[::-1])
            if not pts:
                node0 = ch.a if entry == 0 else ch.b
                snap0 = ch.end_snap[entry]
                pts.append(P)
            else:
                marks.append((count - 1, count if gap_before else count - 1, P[0], node1))
                pts.append(P if gap_before else P[1:])  # junction point is shared
            count += len(pts[-1])
            raws.append(R)
            lens.append(_polylen(ch.pts))
            widths.append(ch.width)
            exit_end = 1 - entry
            node1 = ch.b if exit_end == 1 else ch.a
            snap1 = ch.end_snap[exit_end]
            nxt = partner.get((k, exit_end))
            if nxt is None or (nxt[0], nxt[1]) == first or nxt[0] in seen:
                break
            gap_before = nxt[2]
            cur = (nxt[0], nxt[1])
        P = np.concatenate(pts)
        w = float(np.average(widths, weights=np.maximum(lens, 1e-6)))
        # a line that comes back to where it started (a room outline) is a loop
        closed = len(P) > 3 and (
            cycle or (node0 is not None and node0 == node1 and np.hypot(*(P[0] - P[-1])) <= max(2.0, w / 2))
        )
        if closed:
            if np.hypot(*(P[0] - P[-1])) <= max(2.0, w / 2):
                P = P[:-1]
                marks.append((0, 0, P[0], node0))
            else:
                marks.append((len(P) - 1, 0, P[0], node0))
        P = _smooth_joins(P, closed, marks, nw, w, s)
        merged = _Chain(
            _drop_collinear(_dedupe(P, closed), closed),
            None if closed else node0,
            None if closed else node1,
            closed,
            w,
            (snap0, snap1),
            None if any(r is None for r in raws) else np.concatenate(raws),
        )
        out.append(merged)
    return out, joins, bridges


def ornament_regions(chains: list[_Chain], shape: tuple[int, int], ref: float, skew: float, long_len, arc_r):
    """Where is the drawing carved ornament (scrollwork, foliage, friezes)? Ornament is a
    dense cluster of short pieces running at every angle. Balusters, grilles and window
    details are dense too, but their pieces run with the drawing's grid. Returns
    (mask, scale, count): a region mask at 1/scale of the image, and how many regions."""
    q = max(1, int(round(ref)))  # mask pixels are about one stroke width
    H, W = shape
    every = np.zeros((H // q + 1, W // q + 1), np.uint8)
    angled = np.zeros_like(every)
    for c in chains:
        n = len(c.pts)
        for k in cv.free_segments(c.pts, c.closed, c.curves, c.raw, 0.0, long_len(c), arc_r(c)):
            a, b = c.pts[k], c.pts[(k + 1) % n]
            arc = c.curves.get(k)
            line = cv._sample(cv.arc_beziers(a, b, arc), 8) if arc is not None else np.array([a, b])
            Q = (line / q).round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(every, [Q], False, 1, 1)
            ang = (math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) - skew) % 45
            if arc is not None or min(ang, 45 - ang) > ORNAMENT_OFF_GRID_DEG:  # curls run every way
                cv2.polylines(angled, [Q], False, 1, 1)
    r = 4  # pieces within ~4 stroke widths of each other belong to one cluster
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    n, lab, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(every, k), connectivity=8)
    if n <= 1:
        return np.zeros_like(every), q, 0
    total = np.bincount(lab.ravel(), weights=every.ravel(), minlength=n)
    off = np.bincount(lab.ravel(), weights=angled.ravel(), minlength=n)
    # lengths here are in mask pixels, i.e. stroke widths
    pick = (off >= ORNAMENT_MIN_ANGLED) & (off >= ORNAMENT_MIN_SHARE * total)
    pick[0] = False
    return pick[lab].astype(np.uint8), q, int(pick.sum())


def extend_free_ends(c: _Chain, deg: dict[int, int]):
    if c.closed or len(c.pts) < 2:
        return
    ext = c.width / 2
    for idx, nb, node in ((0, 1, c.a), (-1, -2, c.b)):
        if node is not None and deg.get(node, 0) != 1:
            continue
        d = c.pts[idx] - c.pts[nb]
        n = np.hypot(*d)
        if n > 1e-9:
            c.pts[idx] = c.pts[idx] + d / n * min(ext, n)


# --------------------------------------------------------------------------- driver


ORNAMENT_OFF_GRID_DEG = 7.0  # a piece this far off 0/45/90 deg runs "at an angle"
ORNAMENT_MIN_ANGLED = 20.0  # an ornament region has at least this much angled linework (stroke widths)...
ORNAMENT_MIN_SHARE = 0.3  # ...making up at least this share of its short pieces
ORNAMENT_MAX_ARC_RADIUS = 20.0  # arcs up to this radius (stroke widths) count as ornament curls
CURVE_JOIN_DEG = 30.0  # at a junction, curved pieces may bend this much from one to the next
ENLARGE_AUTO_BELOW = 1600  # "auto" enlarges images whose long side is shorter than this...
ENLARGE_AUTO_TARGET = 3000  # ...to about this long side
ENLARGE_MAX_SIDE = 9000  # never enlarge beyond this (memory and time)


def enlarge_factor(shape: tuple[int, int], s: Settings) -> int:
    long_side = max(shape[:2])
    if s.enlarge == "auto":
        f = math.ceil(ENLARGE_AUTO_TARGET / long_side) if long_side < ENLARGE_AUTO_BELOW else 1
    else:
        try:
            f = int(float(s.enlarge))
        except ValueError:
            f = 1
    f = max(1, min(f, 4, ENLARGE_MAX_SIDE // max(long_side, 1)))
    return f


def enlarge(gray: np.ndarray, f: int) -> np.ndarray:
    """Smoothly enlarge by `f`, then re-sharpen at the scale of one original pixel so a
    one-pixel gap between two lines becomes a clear gap rather than a grey smear."""
    H, W = gray.shape
    big = cv2.resize(gray, (W * f, H * f), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(big, (0, 0), 0.7 * f)
    return cv2.addWeighted(big, 2.5, blur, -1.5, 0)


def _scaled_settings(s: Settings, f: int) -> Settings:
    """Settings in the enlarged image's pixels. Close gaps is left alone: it bridges breaks
    of a pixel or so in the enlarged image; scaling it would re-merge the closely spaced lines
    that enlarging is meant to separate."""
    return replace(
        s,
        sharpen_radius_px=s.sharpen_radius_px * f,
        despeckle_px=int(round(s.despeckle_px * f * f)),
        prune_px=s.prune_px * f,
        simplify_px=s.simplify_px * f,
        min_length_px=s.min_length_px * f,
        bridge_gaps_px=s.bridge_gaps_px * f,
        curve_tolerance_px=s.curve_tolerance_px * f,
    )


def vectorize(gray: np.ndarray, s: Settings, texts: list[TextItem] | None = None) -> Result:
    """Vectorize `gray`, enlarging it first if the settings ask for (or "auto" picks) that.
    The result is always in the original image's pixel coordinates."""
    f = enlarge_factor(gray.shape, s)
    if f == 1:
        r = _vectorize(gray, s, texts, 1)
        r.stats["enlarge"] = 1
        return r
    H, W = gray.shape
    big = enlarge(gray, f)
    # pixel centres: x_big = (x + 0.5) * f - 0.5
    up = lambda q: (np.asarray(q, np.float64) + 0.5) * f - 0.5  # noqa: E731
    down = lambda q: (np.asarray(q, np.float64) + 0.5) / f - 0.5  # noqa: E731
    texts = [TextItem(t.text, up(t.quad), t.confidence) for t in (texts or [])]
    r = _vectorize(big, _scaled_settings(s, f), texts, f)
    for p in r.paths:
        p.points = down(p.points)
        p.width /= f
        for c in p.curves.values():
            if isinstance(c, cv.Arc):
                c.center, c.radius = down(c.center), c.radius / f
            else:
                c.fit = down(c.fit)
        if p.circle is not None:
            p.circle = (down(p.circle[0]), p.circle[1] / f)
    for t in r.texts:
        t.quad = down(t.quad)
    r.width, r.height = W, H
    r.stats["thin_width_px"] = round(r.stats["thin_width_px"] / f, 1)
    r.stats["enlarge"] = f
    return r


def _vectorize(gray: np.ndarray, s: Settings, texts: list[TextItem] | None, px: int) -> Result:
    """The pipeline proper. `px` is how many working pixels make one original pixel."""
    """`texts` are OCR results for `gray` (see ocr.run_ocr); they are filtered by confidence,
    fitted to the glyph ink, optionally removed from the linework, and returned in Result."""
    t0 = time.perf_counter()
    H, W = gray.shape
    enhanced = sharpen(gray, s)
    ink = clean(binarize(enhanced, s), s)
    texts = [  # copies: the caller may cache its OCR results, and these get transformed
        TextItem(t.text, t.quad.copy(), t.confidence)
        for t in (texts or [])
        if s.ocr_enabled and t.confidence >= s.ocr_min_confidence
    ]
    if texts:
        glyphs = text_ink(ink, texts)
        texts = [fit_to_ink(t, glyphs) for t in texts]
        if s.ocr_remove_text:
            ink = cv2.subtract(ink, glyphs)
        del glyphs
    t_clean = time.perf_counter()

    skel = skeletonize(ink > 0)
    xsec = cross_sections(ink, skel)
    t_skel = time.perf_counter()

    # split continuous strokes at the smallest jump between adjacent weight classes
    steps = [s.medium_ratio, s.heavy_ratio / s.medium_ratio, s.heavy_ratio]
    break_ratio = max(1.25, min(r for r in steps if r > 1.0) if any(r > 1.0 for r in steps) else 1.8)
    _, edges = trace_skeleton(skel, xsec, break_ratio)
    del skel
    edges = prune(edges, s)
    deg = _degrees(edges)
    nw = _node_widths(edges)
    ref = _ref_width([e.width for e in edges], [e.length for e in edges])

    def weight_of(w: float) -> str:
        if w >= 3 * px and w >= s.heavy_ratio * ref:
            return "heavy"
        if w >= 3 * px and w >= s.medium_ratio * ref:
            return "medium"
        return "thin"

    chains = build_chains(edges, weight_of)

    for c in chains:
        c.raw = c.pts.copy()
        c.pts = simplify(c.pts, s.simplify_px, c.closed)
        if s.square_up:
            trim_junction_tails(c, deg, nw, s)

    # drop isolated scraps
    def free(n):
        return n is None or deg.get(n, 0) <= 1

    chains = [
        c
        for c in chains
        if len(c.pts) >= 2
        and not (free(c.a) and free(c.b) and _polylen(c.pts, c.closed) < s.min_length_px)
    ]

    curvy = [cv.curvy_segments(c.pts, c.closed, s.curve_tolerance_px, c.width) for c in chains]
    skew = estimate_skew([c.pts for c in chains], [c.closed for c in chains], curvy)
    if abs(skew) > 10:  # not a skewed scan, just a drawing with odd angles
        skew = 0.0
    if s.square_up:
        all_lines = [fit_lines(c.pts, c.closed, c.width, skew, s) for c in chains]
        align_lines(all_lines, skew, s)
        for c, lines in zip(chains, all_lines):
            if not lines:
                continue
            max_shift = max(4 * s.simplify_px, 1.5 * c.width, 6.0)
            c.pts = lines_to_points(lines, c.pts, c.closed, max_shift)
            c.end_snap = (lines[0].snap is not None, lines[-1].snap is not None)
        reconcile_junctions(chains)
        for c in chains:
            c.pts = _drop_collinear(_dedupe(c.pts, c.closed), c.closed)
    n_joins = n_bridges = 0
    if s.join_junctions or s.bridge_gaps_px > 0:
        def same_weight(w1: float, w2: float) -> bool:
            return weight_of(w1) == weight_of(w2) or max(w1, w2) <= 1.25 * min(w1, w2)

        chains, n_joins, n_bridges = join_chains(chains, s, deg, nw, same_weight)
    if s.extend_ends:
        for c in chains:
            extend_free_ends(c, deg)

    n_ornament = 0
    if s.curve_fit != "off":
        for c in chains:
            if c.raw is not None and len(c.pts) >= 3:
                c.pts, c.closed, c.curves, c.circle = cv.fit_curves(
                    c.pts, c.closed, c.raw, s.curve_tolerance_px, s.curve_fit == "arcs_splines", c.width
                )
        if s.ornament_splines:
            long_len = lambda c: max(6 * c.width, 10 * s.simplify_px)  # noqa: E731
            arc_r = lambda c: ORNAMENT_MAX_ARC_RADIUS * c.width  # noqa: E731
            mask, q, n_ornament = ornament_regions(chains, (H, W), ref, skew, long_len, arc_r)
            if n_ornament:
                for c in chains:
                    if c.raw is not None and c.circle is None and len(c.pts) >= 2:
                        c.pts, c.closed, c.curves = cv.fit_freeform(
                            c.pts, c.closed, c.curves, c.raw, s.curve_tolerance_px, c.width,
                            long_len=long_len(c), mask=mask, mask_scale=q, grid_deg=skew,
                            max_arc_radius=arc_r(c),
                        )
        for c in chains:
            c.raw = None

    if s.deskew and abs(skew) > 0.05:
        r = math.radians(-skew)
        R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        ctr = np.array([W / 2, H / 2])
        for c in chains:
            c.pts = (c.pts - ctr) @ R.T + ctr
            c.circle = cv.rotate(c.curves, c.circle, R, ctr)
        for t in texts:
            t.quad = (t.quad - ctr) @ R.T + ctr

    # text that is nearly level or vertical is made exactly so
    for t in texts:
        a = t.angle_deg
        delta = round(a / 90) * 90 - a
        if 0 < abs(delta) <= 3:
            r = math.radians(delta)
            R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
            c0 = t.center
            t.quad = (t.quad - c0) @ R.T + c0

    paths = [
        VPath(c.pts, bool(c.closed), float(c.width), weight_of(c.width), c.curves, c.circle)
        for c in chains
        if len(c.pts) >= 2 and (c.curves or c.circle is not None or _polylen(c.pts, c.closed) >= 0.5)
    ]

    t_end = time.perf_counter()
    return Result(
        width=W,
        height=H,
        paths=paths,
        skew_deg=skew,
        ink=ink,
        texts=texts,
        enhanced=enhanced if enhanced is not gray else None,
        stats={
            "paths": len(paths),
            "vertices": int(sum(len(p.points) for p in paths if p.circle is None)),
            "weights": {k: sum(p.weight == k for p in paths) for k in ("thin", "medium", "heavy")},
            "thin_width_px": round(ref, 1),
            "texts": len(texts),
            "joined": n_joins,
            "bridged": n_bridges,
            "arcs": sum(isinstance(k, cv.Arc) for p in paths for k in p.curves.values()),
            "splines": sum(isinstance(k, cv.Spline) for p in paths for k in p.curves.values()),
            "circles": sum(p.circle is not None for p in paths),
            "ornament_regions": n_ornament,
            "seconds": round(t_end - t0, 2),
            "timing": {
                "clean": round(t_clean - t0, 2),
                "skeleton": round(t_skel - t_clean, 2),
                "vectorize": round(t_end - t_skel, 2),
            },
        },
    )
