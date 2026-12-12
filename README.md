# vectorize-it

Turns monochrome scans of architectural drawings into clean **centerline** vector drawings:
each wall or line becomes a single editable polyline, not an outline. Lettering is read with
**OCR** and exported as real, editable text. Exports **DXF** (for AutoCAD, Rhino, SketchUp,
etc.), **vector PDF** and **SVG** (for Illustrator, Inkscape, the web).

It runs as a local web app. Drop in a scan, adjust the settings and watch the result update,
then download.

## Run it

Requires [uv](https://docs.astral.sh/uv/). The project is pinned to Python 3.13 (scikit-image
has no build for 3.15 yet), and uv downloads 3.13 itself if needed.

```sh
uv run vectorize-it            # opens http://127.0.0.1:8765 in your browser
uv run vectorize-it --port 9000 --no-browser
uv run pytest                  # tests (uses a synthetic noisy, skewed floor plan)
```

Input: PNG, TIFF (including 1-bit and 16-bit), JPEG, BMP, or a PDF (first page, rendered at 300 DPI).

## What it does to a scan

| Stage | Purpose |
|---|---|
| Enlarge (auto for small images) | Images under 1600 px are traced from a smoothly enlarged (2–4×), re-sharpened copy, so lines only a pixel or two apart stay separate and edges are placed to a fraction of a pixel. Results are mapped back to the original's pixels. |
| Sharpen (optional) | Unsharp mask on the original before thresholding. Restores edge contrast lost to scanner blur, so faint lines survive and closely spaced parallel lines (double walls, window frames) stay apart. Off by default. |
| Text (OCR) | Reads labels, dimensions and notes at any orientation, fits each box to its glyphs, and removes those glyphs from the linework (lines passing under the text are kept). See below. |
| Threshold | Otsu (default), adaptive (for uneven lighting or yellowed paper), or manual. Detects negatives automatically. |
| Cleanup | Bridges hairline breaks, removes dust specks, fills pinholes in thick strokes. |
| Skeletonize | Thins every stroke to its 1 px centerline. Stroke width is measured as the ink area each centerline pixel owns, so it's accurate to a fraction of a pixel at any angle. |
| Trace graph | Walks the skeleton into nodes (line ends, junctions) and edges, and splits strokes where their weight changes (e.g. a wall running into a door leaf). |
| Prune | Removes short spurs that thinning creates at corners and where specks touch lines. |
| Chain + simplify | Joins edges into long polylines, then Douglas–Peucker simplification. |
| Square up | Detects scan skew, snaps near-0/90° (optionally 45°) segments, aligns pieces of the same wall onto one shared line across the whole drawing, and rebuilds corners and T-junctions as exact intersections. |
| Join lines | Where another line meets or crosses a straight line, the line is traced in pieces. Pieces that continue each other straight on (within *Join if within*) and have the same weight are rejoined into one line, so an X gives two lines and a T keeps its stem separate. Optionally, line ends that face each other across a small break in the scan are bridged. |
| Curves | Curved runs (gently turning vertices with a plausible radius) are refitted against the traced pixels as true **arcs**, closed round shapes as **circles**, and optionally freeform curves as **splines**. |
| Finish | Straightens the skew, extends free line ends to the real stroke tip, and sorts lines into **thin**, **medium** and **heavy** by measured stroke width. |

## Curves

*Fit curves* (in the sidebar):

| Mode | Result |
|---|---|
| Off | Everything is straight segments, as traced. |
| **Arcs & circles** (default) | Door swings, curved walls and rounded corners become arcs; round columns and fixtures become circles. |
| Arcs, circles & splines | Additionally, freeform curves (ovals, S-bends, landscaping) that arcs don't describe well become one smooth spline each. |

- Fits are checked against the dense traced pixels, not the simplified polyline. An arc must
  hug them (max deviation 1.5× *Curve tolerance*, RMS 0.5×). The tolerance widens
  automatically for thick strokes, whose centerline is less exact.
- Thick-wall corners, which thinning rounds slightly, are not mistaken for arcs: a curve's
  radius must be clearly larger than the stroke width.
- Arches and other curves that lines butt into are rejoined across those junctions first
  (with *Join lines through junctions* on), so each ring is fitted as a whole rather than as
  short pieces. At a fork, the piece that continues the curve's bend is preferred.
- Where an arc runs into a straight line it's tangent to (an arch springing from its jamb, a
  rounded corner), the arc is carried down to the true tangent point instead of stopping where
  simplification happened to put a vertex.
- Curve segments are excluded from squaring-up and from skew detection.

### Carved ornament

With *Smooth carved ornament as splines* on, the app finds the areas of a drawing that are
carving, scrollwork or foliage and redraws their lines as smooth splines:

- **Finding ornament:** ornament is a dense cluster of short pieces and small curls running at
  every angle. Balusters, grilles and window details are dense too, but run with the drawing's
  grid, so they're left alone. Big curves meeting straight lines (arches, door swings) stay arcs.
- **Refitting:** each line in an ornament area is refitted from its traced pixels. It's split
  where the carving has a real point (a sharp turn within about a stroke width; a tight curl keeps
  turning and isn't a point), and each smooth stretch becomes one spline through a few fit points,
  checked against the pixels with the *Curve tolerance*.
- **Inside an ornament area**, straight pieces on the grid (frames, sills, bars) keep their exact
  geometry, so carving framed by a moulding keeps a crisp frame.
- In DXF each smooth stretch is a `SPLINE`. The result is only as good as the scan: at low
  resolution, carving is a few pixels across and its splines follow the blobs the scan shows.
  Use *Enlarge before tracing* for small images.
- DXF output: `CIRCLE`, `ARC` (a path that is one arc), `LWPOLYLINE` with arc segments
  (bulges) when lines and arcs join, and `SPLINE` built through its fit points the way CAD
  programs do it. The PDF and the on-screen preview draw the same curves.

## Line weights

Each line's width is compared with the drawing's *typical thin line* (shown in the stats panel):

| Weight | Default rule | DXF layer | Lineweight |
|---|---|---|---|
| Thin | narrower than 1.3× the typical thin line | `VECTOR-THIN` | 0.25 mm |
| Medium | at least 1.3× | `VECTOR-MEDIUM` | 0.35 mm |
| Heavy | at least 2.2× | `VECTOR-HEAVY` | 0.50 mm |

Adjust both thresholds under **Line weights**. Setting *Medium* above *Heavy* switches back to
two weights. A stroke that changes weight partway along, such as a wall running into a door
leaf, is split at the change. The PDF draws each line at its measured width. Two-point lines are written as `LINE`, everything else as `LWPOLYLINE`.

## Text recognition (OCR)

| Engine | Platform | Notes |
|---|---|---|
| **Apple Vision** (default on Mac) | macOS | Most accurate, keeps word spacing, no download. Built into macOS. |
| **RapidOCR** | any | PP-OCR models on ONNX Runtime. Can merge words ("BED2") and confuse O/0. |

- Large sheets are read in overlapping 2048 px tiles, so small lettering on A1/A0 sheets is
  found (an A1 sheet at 300 DPI takes about 1–2 s with Vision, 5 s with RapidOCR).
- Vertical text is kept vertical. With RapidOCR, vertical text is assumed to read bottom-to-top,
  which is the drafting convention.
- Text within 3° of level or vertical is made exactly level or vertical, after deskew.
- Each item's box is fitted to its actual glyph ink. That gives the baseline, the cap height
  (the DXF `TEXT` height) and the length (via the width factor).
- **Fix mistakes before exporting.** The *Recognized text* list in the sidebar is editable;
  × leaves an item out. Clicking a purple box on the drawing jumps to its entry. Edits are kept
  while you change other settings, and an edited line keeps the original lettering's proportions.
- Text goes on DXF layer `TEXT`, style `OCR` (Arial). In the PDF it's Helvetica.
- OCR results are cached per image. Only changing the engine or the sharpening re-runs OCR.
- Turn off *Remove lettering from linework* to keep the traced strokes as well as the text.

## Getting real dimensions

Set **Scan resolution (DPI)**. It's read from the file when present; otherwise the default is 300.
At **1 : 1** the DXF has the size of the paper. Enter the drawing's scale (e.g. **1 : 100**) to
get real-world units: a wall that measures 10 mm on paper becomes 1000 mm in CAD. The PDF and
SVG are always paper size.

## Export formats

| | DXF | PDF | SVG |
|---|---|---|---|
| Size | paper × drawing scale, mm or in | paper | paper, mm or in (`width`/`height` + `viewBox`) |
| Layers | `VECTOR-THIN` / `-MEDIUM` / `-HEAVY`, `TEXT` | none | same names, as Inkscape layers (Illustrator imports top-level groups as layers) |
| Line widths | layer lineweights 0.25 / 0.35 / 0.50 mm | each line's measured width | per-layer pens 0.25 / 0.35 / 0.50 mm |
| Curves | `CIRCLE`, `ARC`, bulged `LWPOLYLINE`, `SPLINE` | Bézier curves | `<circle>`, true arc commands (`A`), Béziers for splines |
| Text | `TEXT` (Arial), width factor matched | Helvetica, stretched to match | `<text>` (Arial/Helvetica), `textLength` matched to the scan |

SVG coordinates match the paper: y points down, origin at the top-left of the sheet.

## Tuning tips

- **Small or low-resolution image (under ~1600 px, e.g. a web image or screenshot)?** Leave
  *Enlarge before tracing* on *Auto*, or pick 3–4× yourself. If closely spaced double lines
  (window frames, railings) still merge, set *Close gaps* to 0. Rescanning at 300–400 DPI beats
  any enlargement.
- **Soft or faint scan (photocopy, low-res, or out of focus)?** Turn on *Sharpen original*: start
  around amount 1.5, with the radius about equal to the scan's blur (1–3 px at 300 DPI). Check the
  **Sharpened** view; too much exaggerates paper grain, so raise *Remove specks under* to compensate.
- **Two close lines merging into one?** Sharpen, and lower *Close gaps* to 0, because closing can
  re-bridge a gap that sharpening opened.
- **Straight lines split into segments?** Work through these in order:
  1. Keep *Join lines through junctions* on. It rebuilds lines cut by crossings and T-junctions.
     If pieces that are visibly one line still don't join, raise *Join if within* to 5–8°.
  2. If the line has real breaks in the scan, set *Bridge gaps up to* a little above the
     largest gap (compare it with the image in the **Cleaned** view). Keep it below the spacing of
     any dashed lines, or they'll become solid.
  3. For hairline breaks, raise *Close gaps* by 1–2 instead. It works on the image, before tracing.
  4. If a line changes weight partway (the **Overlay** colours change along it), it's split on
     purpose. Move the *Medium* / *Heavy* thresholds if it shouldn't be.
- **Dust or noise turning into short lines?** Raise *Remove specks under* and *Drop fragments under*.
- **Little hooks or spikes at corners?** Raise *Remove spurs under*.
- **Too many vertices on curves, or wobbly straight lines?** Raise *Simplify tolerance*.
- **Lines landing in the wrong weight?** Compare the measured *typical thin line* with your pens,
  then move the *Medium* / *Heavy* thresholds. Use the **Overlay** view; the colours show each weight.
- **Intentionally angled walls being forced square?** Lower *Snap tolerance* or turn off *Square up angles*.
- Use the **Sharpened** and **Cleaned** views to check thresholding before tuning anything else. The vector result
  can only be as good as that image.

## Known limitations

- **OCR** handles printed and neat hand lettering best; messy handwriting may need editing.
  Lettering touching linework (e.g. text overlapping a wall) can't be separated, so it stays in
  the linework as well as being exported as text.
- **Ellipses** are exported as splines (with splines on) or as chains of arcs, not as
  `ELLIPSE` entities. Very small arcs (under about three simplified segments) stay as polylines.
- **Dashed lines** become separate short segments (or solid lines if *Bridge gaps* is above the dash spacing). **Solid poché fills** are traced along their centerline.
- Very dense hatching on large sheets is slower, because the skeleton walk is pure Python.

## Layout

```
vectorize_it/pipeline.py   raster → centerline geometry (all stages above)
vectorize_it/curves.py     arc / circle / spline fitting and curve output helpers
vectorize_it/ocr.py        OCR engines (Apple Vision / RapidOCR), tiling, glyph fitting
vectorize_it/export.py     DXF / PDF / SVG writers, unit and scale conversion, text edits
vectorize_it/server.py     FastAPI app + `vectorize-it` command
vectorize_it/static/       single-page UI (no build step)
tests/                     synthetic plan generator + tests
```
