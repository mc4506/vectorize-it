"""Local web app: upload a scan, tune settings with live preview, download DXF / PDF."""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import uuid
import webbrowser
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from . import curves as cv
from .export import OutputOptions, apply_text_edits, to_dxf, to_pdf, to_svg
from .ocr import TextItem, available_engines, get_engine, run_ocr, warm_up
from .pipeline import Result, Settings, load_image, sharpen, vectorize

STATIC = Path(__file__).parent / "static"
MAX_IMAGES = 6
PREVIEW_MAX_SIDE = 4000

app = FastAPI(title="vectorize-it")


class _Entry:
    def __init__(self, gray: np.ndarray, dpi: float | None, name: str):
        self.gray = gray
        self.dpi = dpi
        self.name = name
        self.preview_png: bytes | None = None
        self.cache_key: str | None = None
        self.cache: Result | None = None
        self.ocr_key: tuple | None = None
        self.ocr: list[TextItem] = []
        self.ocr_error: str | None = None
        self.lock = threading.Lock()


_store: "OrderedDict[str, _Entry]" = OrderedDict()
_store_lock = threading.Lock()


def _get(image_id: str) -> _Entry:
    with _store_lock:
        e = _store.get(image_id)
        if e is None:
            raise HTTPException(404, "Image not found (the server may have restarted) - upload again.")
        _store.move_to_end(image_id)
        return e


def _png(img: np.ndarray, max_side: int) -> bytes:
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    if f < 1:
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _ocr(e: _Entry, s: Settings) -> list[TextItem] | None:
    """OCR depends only on the engine and the sharpening, so other settings reuse it."""
    if not s.ocr_enabled:
        return None
    try:
        engine = get_engine(s.ocr_engine).name
    except RuntimeError as ex:
        e.ocr_error = str(ex)
        return None
    key = (engine, s.sharpen_amount, s.sharpen_radius_px)
    if e.ocr_key != key:
        try:
            e.ocr = run_ocr(sharpen(e.gray, s), engine)
            e.ocr_error = None
        except Exception as ex:  # an OCR failure must not block vectorizing
            e.ocr, e.ocr_error = [], f"Text recognition failed: {ex}"
        e.ocr_key = key
    return e.ocr


def _run(e: _Entry, settings: dict) -> Result:
    s = Settings.from_dict(settings)
    key = json.dumps(asdict(s), sort_keys=True)
    with e.lock:
        if e.cache_key != key:
            e.cache = vectorize(e.gray, s, texts=_ocr(e, s))
            e.cache_key = key
        return e.cache


# ----------------------------------------------------------------------------- routes


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/defaults")
def defaults():
    return asdict(Settings())


@app.get("/api/ocr-engines")
def ocr_engines():
    return {"available": available_engines()}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    try:
        gray, dpi = load_image(data)
    except Exception as ex:  # unreadable / unsupported file
        raise HTTPException(400, f"Could not read image: {ex}") from ex
    image_id = uuid.uuid4().hex
    with _store_lock:
        _store[image_id] = _Entry(gray, dpi, file.filename or "scan")
        while len(_store) > MAX_IMAGES:
            _store.popitem(last=False)
    h, w = gray.shape
    return {"id": image_id, "width": w, "height": h, "dpi": dpi, "name": file.filename}


@app.get("/api/image/{image_id}/original.png")
def original(image_id: str):
    e = _get(image_id)
    if e.preview_png is None:
        e.preview_png = _png(e.gray, PREVIEW_MAX_SIDE)
    return Response(e.preview_png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


class VectorizeRequest(BaseModel):
    settings: dict = {}


@app.post("/api/image/{image_id}/vectorize")
def run_vectorize(image_id: str, req: VectorizeRequest):
    e = _get(image_id)
    r = _run(e, req.settings)
    return {
        "width": r.width,
        "height": r.height,
        "skew_deg": round(r.skew_deg, 3),
        "stats": r.stats,
        "paths": [
            {
                # vertices (for the node overlay); a circle has none worth showing
                "d": [] if p.circle is not None else np.round(p.points, 1).tolist(),
                "svg": cv.svg_d(p.points, p.closed, p.curves, p.circle),
                "closed": p.closed,
                "weight": p.weight,
                "w": round(p.width, 1),
            }
            for p in r.paths
        ],
        "texts": [
            {
                "key": t.key,
                "text": t.text,
                "confidence": round(t.confidence, 2),
                "quad": np.round(t.quad, 1).tolist(),
                "angle": round(t.angle_deg, 2),
                "height": round(t.height, 1),
            }
            for t in r.texts
        ],
        "ocr_error": e.ocr_error if Settings.from_dict(req.settings).ocr_enabled else None,
        "cleaned_png": base64.b64encode(_png(255 - r.ink, PREVIEW_MAX_SIDE)).decode(),
        "sharpened_png": (
            base64.b64encode(_png(r.enhanced, PREVIEW_MAX_SIDE)).decode()
            if r.enhanced is not None
            else None
        ),
    }


class ExportRequest(BaseModel):
    settings: dict = {}
    format: str = "dxf"
    dpi: float = 300.0
    units: str = "mm"
    scale: float = 1.0
    text_edits: dict[str, str] = {}  # TextItem.key -> corrected text ("" deletes)


@app.post("/api/image/{image_id}/export")
def export(image_id: str, req: ExportRequest):
    e = _get(image_id)
    if req.dpi <= 0 or req.scale <= 0:
        raise HTTPException(400, "DPI and scale must be positive.")
    r = _run(e, req.settings)
    opt = OutputOptions(dpi=req.dpi, units="in" if req.units == "in" else "mm", scale=req.scale)
    stem = Path(e.name).stem or "drawing"
    texts = apply_text_edits(r.texts, req.text_edits)
    if req.format == "pdf":
        data, mime, ext = to_pdf(r, opt, texts), "application/pdf", "pdf"
    elif req.format == "svg":
        data, mime, ext = to_svg(r, opt, texts), "image/svg+xml", "svg"
    else:
        data, mime, ext = to_dxf(r, opt, texts), "application/dxf", "dxf"
    return Response(
        data,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="{stem}.{ext}"'},
    )


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description="vectorize-it local web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://{args.host}:{args.port}/"
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    threading.Thread(target=warm_up, daemon=True).start()  # load the OCR model early
    print(f"vectorize-it running at {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
