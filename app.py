"""Kandinsky ImageSR 2.0 Studio — Starlette + Uvicorn server for Colab and local CUDA."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import queue
import re
import tempfile
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path
from threading import Lock
from urllib.parse import unquote, urlparse

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import torch
import uvicorn
from PIL import Image, ImageOps
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from kandinsky_image_sr.image_processor import to_srgb
from kandinsky_image_sr.png import save_png
from kandinsky_image_sr.runtime import (
    MAX_OUTPUT_SIDE,
    MODEL_ID,
    MODEL_REVISION,
    detect_gpu,
    fit_input_size,
    load_pipeline,
    release_memory,
)

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
EXAMPLES_DIR = ASSETS_DIR / "examples"
VERSION = "0.3.0-colab"
MODEL_LOCK = Lock()
SSE_KEEPALIVE_SECONDS = 5.0
_PROGRESS_STATE = threading.local()


def _configure_logging() -> logging.Logger:
    logger = logging.getLogger("imagesr")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    return logger


LOGGER = _configure_logging()

_UPLOAD_DIR: Path | None = None
_ALLOWED_UPLOAD_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}

PIPELINE = None
PIPELINE_CONFIG: dict = {}


class AppError(Exception):
    """User-facing request or validation error."""


def get_upload_folder() -> Path:
    """Return the directory used for uploaded inputs and exported PNG outputs."""
    global _UPLOAD_DIR
    env_dir = os.getenv("ISR_UPLOAD_DIR")
    if env_dir:
        folder = Path(env_dir)
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    if _UPLOAD_DIR is None:
        _UPLOAD_DIR = Path(tempfile.mkdtemp(prefix="imagesr-studio-"))
    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return _UPLOAD_DIR


def get_pipeline():
    """Return the cached pipeline instance, loading it lazily if needed."""
    global PIPELINE
    if PIPELINE is None:
        LOGGER.info("Loading Kandinsky ImageSR pipeline (config=%s)", PIPELINE_CONFIG)
        PIPELINE = load_pipeline(**PIPELINE_CONFIG)
        LOGGER.info("Pipeline loaded")
    return PIPELINE


def _fit_input_size(size: tuple[int, int], scale: int) -> tuple[int, int]:
    return fit_input_size(size, scale)


def _supports_progress_callback(callable_obj) -> bool:
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False
    return "progress_callback" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _upscale_one(image: Image.Image, scale: int, creativity: int):
    pipeline = get_pipeline()
    yield None

    def on_progress(done: int, total: int) -> None:
        LOGGER.info("Tile %d/%d complete", done, total)
        callback = getattr(_PROGRESS_STATE, "callback", None)
        if callback is not None:
            callback(done, total)

    kwargs: dict = {"upscale_factor": scale, "creativity": creativity}
    if _supports_progress_callback(pipeline.__call__):
        kwargs["progress_callback"] = on_progress

    started = time.perf_counter()
    try:
        output = pipeline(image, **kwargs).images[0]
        LOGGER.info("Inference finished in %.2fs", time.perf_counter() - started)
        yield output
    finally:
        release_memory()


def _requested_path(value) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, dict):
        raise AppError(f"Expected an image, got {type(value).__name__}")
    if path := value.get("path"):
        return path
    url = value.get("url") or ""
    if "/api/files/" in url:
        return unquote(url.split("/api/files/", 1)[1])
    if url.startswith(("http://", "https://")):
        raise AppError("Upload the image instead of passing a URL.")
    return unquote(urlparse(url).path)


def _local_path(value) -> str:
    """Resolve a bundled example or a file inside the Studio upload folder."""
    requested = _requested_path(value)
    if requested.startswith("example:"):
        slug = requested.removeprefix("example:")
        if re.fullmatch(r"[a-z0-9-]+", slug):
            example = EXAMPLES_DIR / f"{slug}.jpg"
            if example.is_file():
                return str(example)
        raise AppError("Choose an available example.")
    folder = os.path.realpath(get_upload_folder())
    candidate = requested if os.path.isabs(requested) else os.path.join(folder, requested)
    path = os.path.realpath(candidate)
    if path == folder or os.path.commonpath([path, folder]) != folder:
        raise AppError("Upload the image first.")
    return path


def _open_srgb(value) -> Image.Image:
    with Image.open(_local_path(value)) as image:
        return to_srgb(ImageOps.exif_transpose(image))


def _validate(scale, creativity) -> tuple[int, int]:
    try:
        scale_value = int(float(scale))
        creativity_value = int(float(creativity))
    except (TypeError, ValueError, OverflowError):
        raise AppError("Scale and creativity must be numbers.")
    upscale_factors = getattr(get_pipeline(), "upscale_factors", (1, 2, 4))
    if scale_value not in upscale_factors or scale_value != float(scale):
        raise AppError(f"Scale must be one of: {', '.join(map(str, upscale_factors))}.")
    if not 0 <= creativity_value <= 8 or float(creativity) != creativity_value:
        raise AppError("Creativity must be a whole number from 0 to 8.")
    return scale_value, creativity_value


def _save_temp(image: Image.Image, prefix: str) -> str:
    folder = get_upload_folder()
    fd, filename = tempfile.mkstemp(prefix=prefix, suffix=".png", dir=folder)
    os.close(fd)
    path = Path(filename)
    try:
        save_png(image, path)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return str(path)


def _save_preview_webp(image: Image.Image, prefix: str, quality: int = 92) -> str:
    folder = get_upload_folder()
    fd, filename = tempfile.mkstemp(prefix=prefix, suffix=".webp", dir=folder)
    os.close(fd)
    path = Path(filename)
    try:
        image.save(path, format="WEBP", quality=quality, method=4)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return str(path)


def _render_events(source, scale, creativity, *, compare: bool):
    """Observe real phases; exhaust the inference generator before exporting PNGs."""
    if source is None:
        raise AppError("Upload a source image first.")
    yield {"phase": "preparing"}
    scale_value, creativity_value = _validate(scale, creativity)
    image = None
    result = None
    baseline = None
    try:
        image = _open_srgb(source)
        original_size = image.size
        fitted_size = _fit_input_size(original_size, scale_value)
        if fitted_size != original_size:
            image = image.resize(fitted_size, resample=Image.Resampling.LANCZOS)
        LOGGER.info(
            "Enhance request: source=%s scale=x%d creativity=%d input=%dx%d fitted=%dx%d",
            source,
            scale_value,
            creativity_value,
            original_size[0],
            original_size[1],
            fitted_size[0],
            fitted_size[1],
        )
        yield {"phase": "waiting_gpu"}
        with MODEL_LOCK:
            with closing(_upscale_one(image, scale_value, creativity_value)) as inference:
                for item in inference:
                    if item is None:
                        yield {"phase": "processing"}
                    else:
                        result = item
        if result is None:
            raise RuntimeError("The model returned no image.")
        yield {"phase": "finalizing"}
        out_size = result.size
        info = (
            f"{image.width} × {image.height} → {out_size[0]} × {out_size[1]} px"
            f" · ×{scale_value} · Creativity {creativity_value}"
        )
        if fitted_size != original_size:
            info += f" · Input resized from {original_size[0]} × {original_size[1]} px"
        result_path = _save_temp(result, "imagesr-result-")
        preview_path = None
        baseline_path = None
        if compare:
            try:
                preview_path = _save_preview_webp(result, "imagesr-preview-")
                baseline = image if out_size == image.size else image.resize(out_size, Image.Resampling.BICUBIC)
                baseline_path = _save_preview_webp(baseline, "imagesr-baseline-")
            except Exception:
                Path(result_path).unlink(missing_ok=True)
                if preview_path is not None:
                    Path(preview_path).unlink(missing_ok=True)
                raise
        del result, baseline, image
        result = baseline = image = None
        release_memory()
        LOGGER.info("Export complete: output=%dx%d", out_size[0], out_size[1])
        yield {
            "phase": "ready",
            "paths": (result_path, baseline_path, info),
            "preview_path": preview_path,
            "input_size": list(original_size),
            "processed_size": list(fitted_size),
            "output_size": list(out_size),
        }
    finally:
        del result, baseline, image
        release_memory()


def _render(source, scale, creativity, *, compare: bool) -> tuple[str, str | None, str | None, str]:
    ready = None
    with closing(_render_events(source, scale, creativity, compare=compare)) as events:
        for event in events:
            if event["phase"] == "ready":
                ready = event
    if ready is None:
        raise RuntimeError("Processing ended without a result.")
    result_path, baseline_path, info = ready["paths"]
    return result_path, baseline_path, ready.get("preview_path"), info


def _run(source, scale, creativity, *, compare: bool) -> tuple[str, str | None, str | None, str]:
    if source is None:
        raise AppError("Upload a source image first.")
    try:
        return _render(source, scale, creativity, compare=compare)
    except (OSError, RuntimeError, ValueError) as error:
        raise AppError(str(error).split("\n")[0]) from error


def _file_url(path: str) -> str:
    return f"/api/files/{Path(path).name}"


def api_enhance(source: str, scale: int = 4, creativity: int = 4) -> dict:
    """Enhance or upscale an uploaded image and return file URLs for the Studio."""
    result, baseline, preview, info = _run(source, scale, creativity, compare=True)
    assert baseline is not None and preview is not None
    return {
        "image_url": _file_url(result),
        "preview_url": _file_url(preview),
        "baseline_url": _file_url(baseline),
        "info": info,
        "scale": int(scale),
        "creativity": int(creativity),
    }


def api_enhance_stream(source: str, scale: int = 4, creativity: int = 4):
    """Yield observed phase events for the Studio UI."""
    try:
        with closing(_render_events(source, scale, creativity, compare=True)) as events:
            for event in events:
                if event["phase"] != "ready":
                    yield event
                    continue
                result, baseline, info = event.pop("paths")
                preview = event.pop("preview_path", None)
                payload = {
                    **event,
                    "image_url": _file_url(result),
                    "baseline_url": _file_url(baseline),
                    "info": info,
                    "scale": int(scale),
                    "creativity": int(creativity),
                }
                if preview is not None:
                    payload["preview_url"] = _file_url(preview)
                yield payload
    except AppError:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        LOGGER.exception("Image processing failed")
        raise AppError(str(error).split("\n")[0]) from error


# ------------------------------------------------------------------ HTTP routes


async def _studio_page(request: Request) -> HTMLResponse:
    return HTMLResponse((APP_DIR / "static/index.html").read_text(encoding="utf-8"))


async def health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ready",
            "version": VERSION,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_loaded": PIPELINE is not None,
            "examples_available": EXAMPLES_DIR.is_dir(),
            "gpu": detect_gpu(),
        }
    )


async def _http_upload(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        return JSONResponse({"detail": "Missing uploaded file."}, status_code=400)
    data = await upload.read()
    if not data:
        return JSONResponse({"detail": "Uploaded file is empty."}, status_code=400)
    raw_ext = Path(upload.filename or "").suffix.lower()
    ext = raw_ext if raw_ext in _ALLOWED_UPLOAD_EXTS else ".bin"
    saved_name = f"{uuid.uuid4().hex}{ext}"
    target = get_upload_folder() / saved_name
    target.write_bytes(data)
    return JSONResponse({"path": saved_name, "url": _file_url(saved_name)})


async def _http_file(request: Request):
    filename = request.path_params.get("filename", "")
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return JSONResponse({"detail": "Invalid file name."}, status_code=400)
    folder = os.path.realpath(get_upload_folder())
    resolved = os.path.realpath(os.path.join(folder, filename))
    if resolved == folder or os.path.commonpath([resolved, folder]) != folder:
        return JSONResponse({"detail": "Access denied."}, status_code=403)
    target = Path(resolved)
    if not target.is_file():
        return JSONResponse({"detail": "File not found."}, status_code=404)
    return FileResponse(target, headers={"Cache-Control": "private, max-age=3600"})


async def _http_enhance(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "Expected a JSON object."}, status_code=400)
    try:
        payload = await run_in_threadpool(
            api_enhance,
            body.get("source"),
            body.get("scale", 4),
            body.get("creativity", 4),
        )
    except AppError as error:
        return JSONResponse({"detail": str(error)}, status_code=400)
    return JSONResponse(payload)


async def _http_enhance_stream(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "Expected a JSON object."}, status_code=400)

    source = body.get("source")
    scale = body.get("scale", 4)
    creativity = body.get("creativity", 4)

    events_queue: queue.Queue[tuple[str, object]] = queue.Queue()
    cancel_event = threading.Event()

    def worker() -> None:
        _PROGRESS_STATE.callback = lambda done, total: events_queue.put(
            ("event", {"phase": "processing", "detail": f"Enhancing tile {done}/{total}…"})
        )
        try:
            with closing(api_enhance_stream(source, scale, creativity)) as events:
                for event in events:
                    if cancel_event.is_set():
                        break
                    events_queue.put(("event", event))
        except Exception as error:
            LOGGER.exception("Unhandled error during image enhancement")
            first_line = str(error).splitlines()[0] if str(error) else ""
            if isinstance(error, AppError) and first_line:
                message = first_line
            elif first_line:
                message = f"{type(error).__name__}: {first_line}"
            else:
                message = type(error).__name__
            events_queue.put(("error", message))
        finally:
            _PROGRESS_STATE.callback = None
            events_queue.put(("done", None))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    def sse_events():
        try:
            while True:
                try:
                    kind, payload = events_queue.get(timeout=SSE_KEEPALIVE_SECONDS)
                except queue.Empty:
                    yield ": keepalive\n\n"
                    continue
                if kind == "event":
                    yield f"data: {json.dumps(payload)}\n\n"
                elif kind == "error":
                    yield f"data: {json.dumps({'phase': 'error', 'message': payload})}\n\n"
                    break
                elif kind == "done":
                    break
        finally:
            cancel_event.set()

    return StreamingResponse(
        sse_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def create_app() -> Starlette:
    routes = [
        Route("/", _studio_page, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/upload", _http_upload, methods=["POST"]),
        Route("/api/files/{filename:str}", _http_file, methods=["GET"]),
        Route("/api/enhance", _http_enhance, methods=["POST"]),
        Route("/api/enhance_stream", _http_enhance_stream, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=APP_DIR / "static"), name="static"),
    ]
    if ASSETS_DIR.is_dir():
        routes.append(Mount("/studio-assets", app=StaticFiles(directory=ASSETS_DIR), name="studio-assets"))
    return Starlette(routes=routes)


server = create_app()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kandinsky ImageSR 2.0 Studio server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default=None)
    parser.add_argument("--cpu-offload", choices=("auto", "true", "false"), default="auto")
    parser.add_argument("--gguf", default=None, help="Path to an ImageSR GGUF file or TorchAO directory")
    parser.add_argument("--attention", choices=("auto", "flash", "flash3", "native"), default="auto")
    parser.add_argument("--model-path", default=None, help="Local model bundle directory")
    parser.add_argument("--lazy", action="store_true", help="Defer model loading until first inference request")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    PIPELINE_CONFIG = {
        "model_path": args.model_path,
        "device": args.device,
        "cpu_offload": args.cpu_offload,
        "gguf_path": args.gguf,
        "attention": args.attention,
    }
    if not args.lazy:
        get_pipeline()
    uvicorn.run(server, host=args.host, port=args.port)
