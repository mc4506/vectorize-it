"""Replace curved runs of a traced polyline with true arcs, circles and splines.

A *smooth run* is a stretch of the simplified polyline whose vertices all turn gently (a
curve sampled by Douglas-Peucker) as opposed to the sharp corners of linework. Each run is
fitted against the dense skeleton pixels it came from:

* arcs   : greedy split of the run into the fewest arcs that each pass exactly through their
           end vertices and stay within tolerance of the pixels (door swings, curved walls)
* circle : a closed shape that is smooth all round and fits one circle (columns, fixtures)
* spline : (optional) a run that would need many arcs or doesn't fit them becomes one
           interpolating cubic spline, if that also stays within tolerance

All geometry is in image pixels (y down). An arc's `sweep` is signed in that frame:
positive = increasing atan2 angle, which is clockwise on screen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MAX_TURN = 40.0  # deg; a vertex turning more than this is a corner, not part of a curve
MIN_SEGMENTS = 3  # a curve run needs at least this many polyline segments
MIN_TOTAL_TURN = 20.0  # deg; ...and must bend at least this much overall


@dataclass
class Arc:
    center: np.ndarray
    radius: float
    sweep: float  # degrees, signed (image frame)


@dataclass
class Spline:
    fit: np.ndarray  # (M, 2) points the curve passes through, both ends included


# ----------------------------------------------------------------------------- fitting


def fit_circle(pts: np.ndarray):
    """Algebraic (Kasa) circle fit -> (center, radius) or None."""
    if len(pts) < 5:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = np.array([sol[0] / 2, sol[1] / 2])
    r2 = sol[2] + c @ c
    if r2 <= 0:
        return None
    return c, math.sqrt(r2)


def fit_arc(a: np.ndarray, b: np.ndarray, pts: np.ndarray) -> tuple[Arc, np.ndarray] | None:
    """Least-squares arc through fixed end points a and b. The centre lies on the chord's
    perpendicular bisector, which makes the fit linear in one unknown. Returns the arc and
    the radial residual of every point."""
    m = (a + b) / 2
    d = b - a
    L = float(np.hypot(*d))
    if L < 1e-6 or len(pts) < 3:
        return None
    n = np.array([-d[1], d[0]]) / L
    h2 = (L / 2) ** 2
    q = pts - m
    A = (q * q).sum(1) - h2
    B = 2 * (q @ n)
    BB = float((B * B).sum())
    if BB < 1e-9:
        return None
    t = float((A * B).sum() / BB)
    c = m + t * n
    r = math.sqrt(t * t + h2)
    if r > 50 * L + 1e4:  # effectively straight
        return None
    resid = np.abs(np.hypot(*(pts - c).T) - r)

    def ang(p):
        return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0]))

    a0, a1 = ang(a), ang(b)
    am = ang(pts[len(pts) // 2])
    ccw = (a1 - a0) % 360.0  # sweep going the positive way round
    sweep = ccw if (am - a0) % 360.0 < ccw else ccw - 360.0
    return Arc(c, r, sweep), resid


def _arc_ok(arc_fit, chord: float, tol: float) -> Arc | None:
    if arc_fit is None:
        return None
    arc, resid = arc_fit
    if abs(arc.sweep) < 8 or arc.radius < 2:
        return None
    # an arc this flat is just a line: leave it to the linework
    sagitta = arc.radius - math.sqrt(max(arc.radius**2 - (chord / 2) ** 2, 0.0))
    if abs(arc.sweep) <= 180 and sagitta < tol:
        return None
    # a true arc hugs its pixels; a flat arc bridging a straight run plus bits of the curves
    # at either end strays by about its sagitta, so keep these limits tight
    if resid.max() > 1.5 * tol or math.sqrt((resid**2).mean()) > 0.5 * tol:
        return None
    return arc


# ----------------------------------------------------------------------------- beziers


def arc_beziers(p: np.ndarray, q: np.ndarray, arc: Arc) -> list[np.ndarray]:
    """Cubic Bezier approximation (<= 90 deg pieces), exact end points p and q."""
    c, r = arc.center, arc.radius
    a0 = math.atan2(p[1] - c[1], p[0] - c[0])
    sw = math.radians(arc.sweep)
    k = max(1, math.ceil(abs(sw) / (math.pi / 2) - 1e-9))
    out = []
    prev = p.astype(float)
    for i in range(k):
        t1, t2 = a0 + sw * i / k, a0 + sw * (i + 1) / k
        kappa = 4 / 3 * math.tan((t2 - t1) / 4)
        end = q.astype(float) if i == k - 1 else c + r * np.array([math.cos(t2), math.sin(t2)])
        c1 = prev + kappa * r * np.array([-math.sin(t1), math.cos(t1)])
        c2 = end - kappa * r * np.array([-math.sin(t2), math.cos(t2)])
        out.append(np.array([prev, c1, c2, end]))
        prev = end
    return out


def spline_beziers(fit: np.ndarray) -> list[np.ndarray]:
    """The same cubic B-spline CAD programs build through fit points, as Bezier pieces."""
    from ezdxf.math import Vec3, fit_points_to_cad_cv

    bs = fit_points_to_cad_cv([Vec3(float(x), float(y), 0) for x, y in fit])
    return [np.array([[v.x, v.y] for v in seg]) for seg in bs.bezier_decomposition()]


def _sample(beziers: list[np.ndarray], n: int = 16) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    pts = [
        (1 - t) ** 3 * b[0] + 3 * (1 - t) ** 2 * t * b[1] + 3 * (1 - t) * t**2 * b[2] + t**3 * b[3]
        for b in beziers
    ]
    return np.vstack(pts)


def _dists(pts: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Distance from each of `pts` to the densely sampled `curve`."""
    out = []
    for chunk in np.array_split(pts, max(1, len(pts) // 512)):
        d = np.hypot(chunk[:, None, 0] - curve[None, :, 0], chunk[:, None, 1] - curve[None, :, 1])
        out.append(d.min(axis=1))
    return np.concatenate(out)


# ----------------------------------------------------------------------------- runs


def turns(Q: np.ndarray) -> np.ndarray:
    """Signed turning angle (deg) at each interior vertex of the open polyline Q."""
    d = np.diff(Q, axis=0)
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    t = (a[1:] - a[:-1] + 180.0) % 360.0 - 180.0
    return t


def smooth_runs(Q: np.ndarray, min_radius: float = 0.0) -> list[tuple[int, int]]:
    """Vertex ranges (i0, i1) of Q (open) that look like sampled curves.

    A vertex is part of a curve if it turns gently AND the bend it implies (segment length
    / turn) is no tighter than `min_radius`. The second test rejects corners of thick
    strokes, which thinning rounds into several small turns over a few pixels."""
    if len(Q) < MIN_SEGMENTS + 1:
        return []
    t = turns(Q)  # t[k] is at vertex k+1
    seg = np.hypot(*np.diff(Q, axis=0).T)
    near = np.minimum(seg[:-1], seg[1:])  # shorter neighbouring segment of each vertex
    with np.errstate(divide="ignore"):
        radius = near / np.radians(np.maximum(np.abs(t), 1e-6))
    smooth = (np.abs(t) <= MAX_TURN) & (radius >= min_radius)
    runs = []
    k = 0
    while k < len(t):
        if not smooth[k]:
            k += 1
            continue
        j = k
        while j < len(t) and smooth[j]:
            j += 1
        i0, i1 = k, j + 1  # vertices k+1..j are smooth -> segments from vertex k to j+1
        if i1 - i0 >= MIN_SEGMENTS and np.abs(t[k:j]).sum() >= MIN_TOTAL_TURN:
            runs.append((i0, i1))
        k = j
    return runs


def _merge_close(Q: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Analysis copy of Q with vertices closer than `spacing` merged (pixel-noise zig-zags
    and the little chamfers thinning leaves at corners). Returns (M, rep): M[m] is a merged
    vertex and rep[m] the index in Q that stands for it. End vertices are kept."""
    groups = [[0]]
    for k in range(1, len(Q)):
        if k < len(Q) - 1 and np.hypot(*(Q[k] - Q[groups[-1][-1]])) < spacing and len(groups) > 1:
            groups[-1].append(k)
        else:
            groups.append([k])
    M = np.array([Q[g].mean(axis=0) if len(g) > 1 else Q[g[0]] for g in groups])
    rep = np.array([g[len(g) // 2] for g in groups])
    return M, rep


def _analysis(Q: np.ndarray, tol: float, width: float):
    spacing = max(4 * tol, 0.6 * width)
    M, rep = _merge_close(Q, spacing)
    return M, rep, smooth_runs(M, min_radius=max(1.5 * width, 4 * tol))


def curvy_segments(P: np.ndarray, closed: bool, tol: float = 1.5, width: float = 2.0) -> set[int]:
    """Segment indices of P that belong to curve runs (so squaring-up leaves them alone)."""
    Q, shift = _open_form(P, closed)
    M, rep, runs = _analysis(Q, max(tol, 0.2 * width), width)
    out = set()
    n = len(P)
    for m0, m1 in runs:
        for k in range(rep[m0], rep[m1]):
            out.add((k + shift) % n if closed else k)
    return out


def _open_form(P: np.ndarray, closed: bool) -> tuple[np.ndarray, int]:
    """Closed polylines are cut open at a sharp corner (so runs never wrap) and closed by
    repeating that vertex. Returns (Q, shift): Q[k] == P[(k + shift) % n]."""
    if not closed:
        return P, 0
    n = len(P)
    ext = np.vstack([P[-1:], P, P[:1]])
    t = turns(ext)  # turning at every vertex of the closed polygon
    sharp = np.flatnonzero(np.abs(t) > MAX_TURN)
    shift = int(sharp[0]) if len(sharp) else 0
    Q = np.vstack([np.roll(P, -shift, axis=0), np.roll(P, -shift, axis=0)[:1]])
    return Q, shift


# ----------------------------------------------------------------------------- tangents


def _extend_to_tangents(Q: np.ndarray, pieces: dict, raw: np.ndarray, vidx: np.ndarray, tol: float, width: float) -> None:
    """Where an arc runs into a straight segment it is tangent to (an arch springing from
    its jamb, a rounded corner), simplification puts the vertex somewhere along the curve,
    so the arc stops short and the last bit of curve is drawn straight. Move that vertex
    along the straight segment to the true tangent point and refit the arc. In place."""
    ends = {j: i for i, (j, _) in pieces.items()}  # end vertex -> start vertex
    last = len(Q) - 1

    def pixels(a: int, b: int) -> np.ndarray:
        return raw[a : b + 1] if a <= b else raw[b : a + 1][::-1]

    def nearest(p: np.ndarray) -> int:
        return int(np.argmin(np.hypot(*(raw - p).T)))

    for i in sorted(pieces):
        j, arc = pieces[i]
        if not isinstance(arc, Arc):
            continue
        # (moving end, its straight neighbour, the fixed end)
        sides = []
        if j < last and j not in pieces:
            sides.append((j, j + 1, i))
        if i > 0 and i not in ends:
            sides.append((i, i - 1, j))
        for v, w, fixed in sides:
            u = Q[w] - Q[v]
            L = float(np.hypot(*u))
            if L < 1e-9:
                continue
            u = u / L
            cur = arc
            for _ in range(3):  # the tangent point moves as the arc is refitted
                c = cur.center
                # the straight must be tangent to the circle (centre at one radius from it)
                off = abs(float(u[0] * (c[1] - Q[v][1]) - u[1] * (c[0] - Q[v][0])))
                if abs(off - cur.radius) > 2 * tol:
                    break
                s = float(np.dot(c - Q[v], u))  # foot of the perpendicular from the centre
                if s <= 0.5 * tol or s >= L - max(2 * tol, width):
                    break
                T = Q[v] + s * u
                a, b = (fixed, v) if fixed < v else (v, fixed)
                pa, pb = (Q[a], T) if fixed < v else (T, Q[b])
                seg = pixels(vidx[fixed], nearest(T))
                trim = 0.75 * width + 1.0
                keep = (np.hypot(*(seg - Q[fixed]).T) > trim) & (np.hypot(*(seg - T).T) > trim)
                seg = seg[keep] if keep.sum() >= max(5, len(seg) // 3) else seg
                chord = float(np.hypot(*(pb - pa)))
                new = _arc_ok(fit_arc(pa, pb, seg), chord, tol)
                if new is None:
                    break
                Q[v] = T
                vidx[v] = nearest(T)
                L -= s
                cur = new
            if cur is not arc:
                pieces[i] = (j, cur)
                arc = cur


# ----------------------------------------------------------------------------- driver


def fit_curves(P: np.ndarray, closed: bool, raw: np.ndarray, tol: float, splines: bool, width: float = 2.0):
    """Returns (points, closed, curves, circle):
    points/closed : the polyline with each fitted run collapsed to its two end vertices
    curves        : {segment index: Arc | Spline} for the collapsed segments
    circle        : (center, radius) if the whole closed shape is one circle, else None"""
    if len(P) < 3 or len(raw) < 5:
        return P, closed, {}, None
    # the skeleton of a wide, ragged stroke wobbles more than a thin one's
    tol = max(tol, 0.2 * width)

    Q, _ = _open_form(P, closed)
    Q = Q.copy()  # arc ends may be moved (see _extend_to_tangents)
    raw_closed = closed

    # whole closed shape smooth: a circle?
    if closed:
        t = turns(np.vstack([P[-1:], P, P[:1]]))
        if len(P) >= 6 and np.all(np.abs(t) <= MAX_TURN):
            fc = fit_circle(raw)
            if fc is not None:
                c, r = fc
                resid = np.abs(np.hypot(*(raw - c).T) - r)
                if r >= 3 and resid.max() <= 2 * tol and math.sqrt((resid**2).mean()) <= tol:
                    return P, closed, {}, (c, r)

    M, rep, runs = _analysis(Q, tol, width)
    if closed and not runs:
        t = turns(np.vstack([M[-2:-1], M]))  # M repeats Q's first vertex at its end
        if np.all(np.abs(t) <= MAX_TURN) and len(M) > MIN_SEGMENTS:
            runs = [(0, len(M) - 1)]  # smooth all round but not a circle (an oval)
    if not runs:
        return P, closed, {}, None

    # where each vertex of Q sits on the dense pixel chain
    vidx = np.array([int(np.argmin(np.hypot(*(raw - v).T))) for v in Q])

    def pixels(i: int, j: int) -> np.ndarray:
        a, b = vidx[i], vidx[j]
        if raw_closed and j - i == len(Q) - 1:  # all the way round
            return np.vstack([raw[a:], raw[: a + 1]])
        if a <= b:
            seg = raw[a : b + 1]
        elif raw_closed:
            seg = np.vstack([raw[a:], raw[: b + 1]])
        else:
            seg = raw[b : a + 1][::-1]
        return seg

    def fit_pixels(i: int, j: int) -> np.ndarray:
        """Pixels to fit against: near a run's ends the skeleton bends into the junction or
        line-end blob, so leave out about one stroke width there."""
        seg = pixels(i, j)
        trim = 0.75 * width + 1.0
        keep = (np.hypot(*(seg - Q[i]).T) > trim) & (np.hypot(*(seg - Q[j]).T) > trim)
        return seg[keep] if keep.sum() >= max(5, len(seg) // 3) else seg

    pieces: dict[int, tuple[int, object]] = {}  # start vertex of Q -> (end vertex, curve)
    for m0, m1 in runs:
        i0, i1 = int(rep[m0]), int(rep[m1])
        found = []  # greedy over merged vertices: from each, the longest arc that fits
        m = m0
        while m < m1:
            for mj in range(m1, m + 1, -1):
                i, j = int(rep[m]), int(rep[mj])
                chord = float(np.hypot(*(Q[j] - Q[i])))
                arc = _arc_ok(fit_arc(Q[i], Q[j], fit_pixels(i, j)), chord, tol)
                if arc is not None:
                    found.append((i, j, arc))
                    m = mj
                    break
            else:
                found.append((int(rep[m]), int(rep[m + 1]), None))  # stays straight
                m += 1
        arcs = [f for f in found if f[2] is not None]
        # arcs describe the run well if they cover it and neighbouring arcs agree; changing
        # radius or direction from arc to arc (ovals, S-curves, freeform) is a spline's job
        changes = any(
            a[1] == b[0]
            and (np.sign(a[2].sweep) != np.sign(b[2].sweep)
                 or max(a[2].radius, b[2].radius) > 1.25 * min(a[2].radius, b[2].radius))
            for a, b in zip(arcs, arcs[1:])
        )
        clean = len(arcs) == len(found) and not changes
        if splines and not clean:
            fit = np.vstack([Q[i0], M[m0 + 1 : m1], Q[i1]])  # noise-free through-points
            try:
                curve = _sample(spline_beziers(fit))
                d = _dists(fit_pixels(i0, i1), curve)
                # robust: a stray noise pixel or two must not veto an otherwise good curve
                if np.percentile(d, 99) <= 2 * tol and d.max() <= 3 * tol:
                    pieces[i0] = (i1, Spline(fit.copy()))
                    continue
            except Exception:
                pass
        for i, j, arc in arcs:
            pieces[i] = (j, arc)

    if not pieces:
        return P, closed, {}, None

    _extend_to_tangents(Q, pieces, raw, vidx, tol, width)

    # rebuild: keep vertices not swallowed by a curve, record curve segments
    pts, curves = [], {}
    k = 0
    last = len(Q) - 1
    while k <= last:
        pts.append(Q[k])
        if k in pieces:
            j, curve = pieces[k]
            curves[len(pts) - 1] = curve
            k = j
        else:
            k += 1
    pts = np.array(pts)
    if closed:
        if len(pts) == 2:  # the whole loop is one curve: an open path that ends where it began
            return pts, False, curves, None
        pts = pts[:-1]  # Q repeats its first vertex at the end
    return pts, closed, curves, None


# ----------------------------------------------------------------------------- freeform


CORNER_DEG = 80.0  # the traced line turns at least this much within about a stroke width


def _cross(u: np.ndarray, V: np.ndarray) -> np.ndarray:
    """z of the 2-D cross product u x v for each row v of V."""
    return u[0] * V[:, 1] - u[1] * V[:, 0]


def _rdp(P: np.ndarray, eps: float) -> np.ndarray:
    if len(P) < 3:
        return P
    import cv2

    return cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), eps, False).reshape(-1, 2).astype(np.float64)


def _smooth_chain(R: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along a pixel chain (removes the pixel staircase), ends kept."""
    from scipy.ndimage import gaussian_filter1d

    if len(R) < 5 or sigma <= 0:
        return R.astype(np.float64)
    S = np.stack([gaussian_filter1d(R[:, k].astype(np.float64), sigma, mode="nearest") for k in (0, 1)], axis=1)
    S[0], S[-1] = R[0], R[-1]
    return S


def _corners(S: np.ndarray, m: int) -> list[int]:
    """Indices along smoothed chain S where it turns sharply: at least CORNER_DEG within
    2*m samples (about two stroke widths). Smooth bends turn more gradually."""
    n = len(S)
    if n < 2 * m + 3:
        return []
    d = np.gradient(S, axis=0)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.zeros(n)
    turn[m : n - m] = np.abs(th[2 * m :] - th[: n - 2 * m])
    # a corner turns at one point between straight arms: over twice the window it turns
    # little more. A tight curl keeps turning (about twice as much)
    wide = np.zeros(n)
    M = 2 * m
    if n > 2 * M:
        wide[M : n - M] = np.abs(th[2 * M :] - th[: n - 2 * M])
        wide[:M], wide[n - M :] = wide[M], wide[n - M - 1]
    else:
        wide[:] = turn
    hot = (np.degrees(turn) >= CORNER_DEG) & (wide < 1.5 * turn)
    out = []
    k = m
    while k < n - m:
        if hot[k]:
            j = k
            while j < n - m and hot[j]:
                j += 1
            c = k + int(np.argmax(turn[k:j]))
            if not out or c - out[-1] >= 2 * m:
                out.append(c)
            k = j
        else:
            k += 1
    return out


def _fit_section(S: np.ndarray, R: np.ndarray, tol: float, width: float):
    """Fit through-points for a smooth section of chain: smoothed points S, raw pixels R.
    Returns (fit points, is_curve): a straight section gives just its two ends."""
    trim = 0.75 * width + 1.0
    keep = (np.hypot(*(R - S[0]).T) > trim) & (np.hypot(*(R - S[-1]).T) > trim)
    Rk = R[keep] if keep.sum() >= 5 else R
    # ornament is small: a bend of a pixel or so is real, so judge straightness strictly
    for eps in (tol / 2, tol / 4):
        fit = _rdp(S, eps)
        if len(fit) == 2:
            d = np.abs(_cross(fit[1] - fit[0], Rk - fit[0])) / max(np.hypot(*(fit[1] - fit[0])), 1e-9)
            if d.max() <= 0.75 * tol:
                return fit, False
            continue
        try:
            d = _dists(Rk, _sample(spline_beziers(fit), 24))
        except Exception:
            continue
        if np.percentile(d, 95) <= tol and d.max() <= 2 * tol:
            return fit, True
    return _rdp(S, tol / 2), False  # give up: a fine polyline


def _inside(R: np.ndarray, mask: np.ndarray, scale: float) -> bool:
    """Do most of the pixels R lie inside the (downscaled) region mask?"""
    q = np.clip((R / scale).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
    return bool(mask[q[:, 1], q[:, 0]].mean() >= 0.5)


def free_segments(P: np.ndarray, closed: bool, curves: dict, raw: np.ndarray, tol: float, long_len: float,
                  max_arc_radius: float = 0.0) -> list[int]:
    """Indices of P's segments that are candidate freeform detail: short straight pieces,
    and small arcs (a scroll's curl is fitted as arcs first)."""
    n = len(P)
    if n < 2 or raw is None or len(raw) < 2:
        return []
    out = []
    for k in range(n if closed else n - 1):
        if k in curves:
            c = curves[k]
            if isinstance(c, Arc) and c.radius <= max_arc_radius:
                out.append(k)
            continue
        a, b = P[k], P[(k + 1) % n]
        L = float(np.hypot(*(b - a)))
        if L < long_len:
            out.append(k)
    return out


def fit_freeform(P: np.ndarray, closed: bool, curves: dict, raw: np.ndarray, tol: float, width: float,
                 long_len: float, mask: np.ndarray | None = None, mask_scale: float = 1.0,
                 grid_deg: float = 0.0, max_arc_radius: float = 0.0):
    """Refit freeform detail (carved ornament, scrollwork, foliage) as smooth splines.

    Works on runs of segments that are not already curves and not long straight lines
    (architecture keeps its exact geometry). Each run is refitted from the traced pixels:
    split at sharp corners, and every smooth stretch between corners becomes one spline
    (or a straight line, if it is one). Returns (points, closed, curves)."""
    n = len(P)
    if n < 2 or raw is None or len(raw) < 8:
        return P, closed, curves
    tol = max(tol, 0.2 * width)
    nseg = n if closed else n - 1
    vidx = np.array([int(np.argmin(np.hypot(*(raw - v).T))) for v in P])

    def pix(i: int, j: int) -> np.ndarray:  # raw pixels from vertex i to vertex j (j after i)
        a, b = vidx[i % n], vidx[j % n]
        if closed and (j - i) % n == 0 and j != i:
            return np.vstack([raw[a:], raw[: a + 1]])
        if a <= b:
            return raw[a : b + 1]
        if closed:
            return np.vstack([raw[a:], raw[: b + 1]])
        return raw[b : a + 1][::-1]

    def straight(k: int, a: np.ndarray, b: np.ndarray, L: float, lim: float) -> bool:
        R = pix(k, k + 1)
        if len(R) < 3:
            return True
        trim = 0.75 * width + 1.0
        keep = (np.hypot(*(R - a).T) > trim) & (np.hypot(*(R - b).T) > trim)
        R = R[keep] if keep.sum() >= 3 else R
        # mostly straight: lines touching it (a lattice, say) leave brief kinks in its pixels
        return bool(np.percentile(np.abs(_cross(b - a, R - a)) / max(L, 1e-9), 80) <= lim)

    def free(k: int) -> bool:
        if k in curves:  # small arcs (a scroll fitted arc by arc) are refitted too
            c = curves[k]
            return isinstance(c, Arc) and c.radius <= max_arc_radius
        a, b = P[k], P[(k + 1) % n]
        L = float(np.hypot(*(b - a)))
        if L >= long_len:  # a long segment is architecture if its pixels are straight
            return not straight(k, a, b, L, 1.5 * tol)
        # a shorter one on the drawing's grid with straight pixels is a frame, a sill, a
        # bar: architecture inside the ornament (snapped ornament has curving pixels)
        ang = (math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) - grid_deg) % 45
        if min(ang, 45 - ang) < 1.0 and L >= 3 * width and straight(k, a, b, L, 0.5 * tol):
            return False
        return True

    fr = [free(k) for k in range(nseg)]
    if not any(fr):
        return P, closed, curves

    def heading(k: int, at_end: bool) -> float:  # direction of segment k at its start / end
        d = P[(k + 1) % n] - P[k]
        h = math.atan2(d[1], d[0])
        c = curves.get(k)
        if isinstance(c, Arc):  # the tangent leans off the chord by half the sweep
            h += math.radians(c.sweep / 2) * (1 if at_end else -1)
        return h

    def gentle(k1: int, k2: int) -> bool:  # does segment k2 carry on smoothly from k1?
        t = (heading(k2, False) - heading(k1, True) + math.pi) % (2 * math.pi) - math.pi
        return abs(math.degrees(t)) < 60  # box corners turn 90; a tight curl ~45 a vertex

    # a short straight piece held as "architecture" but smoothly continuing free pieces on
    # both sides is the flat part of a curl, not a frame: free it
    held = [k for k in range(nseg) if not fr[k] and k not in curves
            and float(np.hypot(*(P[(k + 1) % n] - P[k]))) < long_len]
    changed = True
    while changed:  # a flat stretch can be two or three pieces long
        changed = False
        for k in held:
            if fr[k]:
                continue
            kp, kn = k - 1, k + 1
            if not closed and (kp < 0 or kn >= nseg):
                continue
            kp, kn = kp % nseg, kn % nseg
            # free on one side, and on the other free or another held piece carrying on
            ok_p = fr[kp] or (kp in held and gentle(kp, k))
            ok_n = fr[kn] or (kn in held and gentle(k, kn))
            if (fr[kp] or fr[kn]) and ok_p and ok_n and gentle(kp, k) and gentle(k, kn):
                fr[k] = changed = True
    if mask is not None:  # only inside ornament regions
        inside = [_inside(pix(k, k + 1), mask, mask_scale) for k in range(nseg)]
        fr = [f and i for f, i in zip(fr, inside)]
        if not any(fr):
            return P, closed, curves
        # a larger arc that carries on a curl (a scroll's outer turn) goes with it, so the
        # whole scroll becomes one smooth curve rather than half arcs, half spline
        changed = True
        while changed:
            changed = False
            for k in range(nseg):
                if fr[k] or not inside[k] or not isinstance(curves.get(k), Arc):
                    continue
                prv = fr[k - 1] if (k > 0 or closed) else False
                nxt = fr[(k + 1) % nseg] if (k + 1 < nseg or closed) else False
                if prv or nxt:
                    fr[k] = changed = True
    # runs of consecutive free segments (for a closed path, start after a fixed segment)
    start = 0
    if closed:
        if all(fr):
            start = None
        else:
            start = next(k for k in range(nseg) if not fr[k]) + 1
    runs = []
    if start is None:
        runs.append((0, nseg))  # segments 0..nseg-1: the whole loop
    else:
        k = 0
        while k < nseg:
            idx = (start + k) % nseg if closed else k
            if fr[idx]:
                j = k
                while j < nseg and fr[((start + j) % nseg) if closed else j]:
                    j += 1
                runs.append((idx, idx + (j - k)))
                k = j
            else:
                k += 1

    sigma = max(1.0, 0.35 * width)
    m = max(3, int(round(0.75 * width)))
    replaced = {}  # first segment of a run -> (last segment + 1, [(point, curve-or-None), ...])
    for k0, k1 in runs:
        R = pix(k0, k1)
        if len(R) < 8:
            continue
        S = _smooth_chain(R, sigma)
        S[0], S[-1] = P[k0 % n], P[k1 % n]
        cuts = [0, *_corners(S, m), len(S) - 1]
        # snap corners onto the existing vertex there, so neighbouring geometry still meets
        run_vs = [P[v % n] for v in range(k0, k1 + 1)]
        pts = [P[k0 % n]]
        secs = []
        any_curve = False
        for a, b in zip(cuts, cuts[1:]):
            if b - a < 2:
                continue
            end = S[b].copy()
            if b != len(S) - 1:
                dv = [np.hypot(*(v - end)) for v in run_vs]
                if min(dv) <= width + 2:
                    end = run_vs[int(np.argmin(dv))].copy()
            seg = S[a : b + 1].copy()
            seg[0], seg[-1] = pts[-1], end
            fit, is_curve = _fit_section(seg, R[a : b + 1], tol, width)
            if is_curve:
                secs.append((Spline(fit.copy()),))
                pts.append(end)
                any_curve = True
            else:
                for q in fit[1:]:
                    secs.append((None,))
                    pts.append(q)
        if any_curve:
            replaced[k0] = (k1, list(zip(pts[:-1], [x[0] for x in secs])), pts[-1])

    if not replaced:
        return P, closed, curves

    # rebuild the path: untouched segments as they were, runs from their refits
    out_pts, out_curves = [], {}
    if closed and start is None:  # the whole loop was one run
        k1, items, last = replaced[0]
        for q, c in items:
            if c is not None:
                out_curves[len(out_pts)] = c
            out_pts.append(q)
        out_pts.append(last)
        P2 = np.array(out_pts)
        if len(P2) == 2 or np.hypot(*(P2[0] - P2[-1])) > 1e-6:
            return P2, False, out_curves  # one curve all round: an open path ending where it began
        return P2[:-1], True, out_curves
    first = start if closed else 0
    k = first
    stop = first + nseg
    while k < stop:
        idx = k % nseg if closed else k
        if idx in replaced:
            k1, items, _ = replaced[idx]
            for q, c in items:
                if c is not None:
                    out_curves[len(out_pts)] = c
                out_pts.append(q)
            k += k1 - idx
            continue
        if idx in curves:
            out_curves[len(out_pts)] = curves[idx]
        out_pts.append(P[idx % n])
        k += 1
    if not closed:
        out_pts.append(P[-1])
    return np.array(out_pts), closed, out_curves


# ----------------------------------------------------------------------------- output helpers


def segments(points: np.ndarray, closed: bool, curves: dict):
    """Yield (p, q, curve-or-None) for every segment of a path."""
    n = len(points)
    for i in range(n if closed else n - 1):
        yield points[i], points[(i + 1) % n], curves.get(i)


def path_beziers(p: np.ndarray, q: np.ndarray, curve) -> list[np.ndarray] | None:
    if isinstance(curve, Arc):
        return arc_beziers(p, q, curve)
    if isinstance(curve, Spline):
        return spline_beziers(curve.fit)
    return None


def svg_d(points: np.ndarray, closed: bool, curves: dict, circle=None, nd: int = 1) -> str:
    """SVG path data (image coordinates)."""
    f = lambda v: f"{v[0]:.{nd}f} {v[1]:.{nd}f}"  # noqa: E731
    if circle is not None:
        (cx, cy), r = circle
        return f"M{cx - r:.{nd}f} {cy:.{nd}f}a{r:.{nd}f} {r:.{nd}f} 0 1 0 {2 * r:.{nd}f} 0a{r:.{nd}f} {r:.{nd}f} 0 1 0 {-2 * r:.{nd}f} 0Z"
    out = ["M" + f(points[0])]
    for p, q, curve in segments(points, closed, curves):
        bz = path_beziers(p, q, curve)
        if bz is None:
            out.append("L" + f(q))
        else:
            out.extend("C" + f(b[1]) + " " + f(b[2]) + " " + f(b[3]) for b in bz)
    if closed:
        out.append("Z")
    return "".join(out)


def rotate(curves: dict, circle, R: np.ndarray, ctr: np.ndarray):
    """Apply the rotation (about ctr) used for deskewing. Sweeps are unchanged."""
    for c in curves.values():
        if isinstance(c, Arc):
            c.center = (c.center - ctr) @ R.T + ctr
        else:
            c.fit = (c.fit - ctr) @ R.T + ctr
    if circle is not None:
        circle = ((circle[0] - ctr) @ R.T + ctr, circle[1])
    return circle
