"""Validate API shape, resizing, SSE streaming, CPU offload selection, and generator cleanup."""

import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_runtime import FakePipeline, load


@pytest.fixture(scope="module")
def app():
    return load()


@pytest.fixture()
def uploaded_sample(app) -> str:
    folder = app.get_upload_folder()
    target = folder / "sample-test-input.png"
    Image.new("RGB", (64, 48), color=(120, 150, 180)).save(target, format="PNG")
    return target.name


def test_output_limit_preserves_shape_and_small_inputs(app):
    assert app._fit_input_size((4000, 3000), 4) == (2048, 1536)
    assert app._fit_input_size((768, 576), 4) == (768, 576)
    assert app._fit_input_size((3000, 4000), 4) == (1536, 2048)
    assert app._fit_input_size((4096, 3), 4) == (2048, 2)


@pytest.mark.parametrize("scale,creativity", [(3, 4), (2.5, 4), (4, 8.5), (4, -1), (4, "nan"), ("inf", 4)])
def test_invalid_parameters_rejected(app, scale, creativity):
    with pytest.raises(app.AppError):
        app._validate(scale, creativity)


def test_gpu_stream_closes_before_export(app, monkeypatch, uploaded_sample):
    events = []

    def fake_gpu(image, scale, creativity):
        try:
            events.append("allocated")
            yield None
            yield image.copy()
        finally:
            events.append("released")

    original_save = app._save_temp

    def save(image, prefix):
        assert events[-1] == "released"
        return original_save(image, prefix)

    monkeypatch.setattr(app, "_upscale_one", fake_gpu)
    monkeypatch.setattr(app, "_save_temp", save)
    result = list(app.api_enhance_stream(uploaded_sample, 1, 4))
    assert [r["phase"] for r in result] == ["preparing", "waiting_gpu", "processing", "finalizing", "ready"]
    assert result[-1]["output_size"] == [64, 48]
    assert result[-1]["image_url"].startswith("/api/files/")


def test_cancellation_closes_worker_and_releases_model_lock(app, monkeypatch, uploaded_sample):
    closed = []

    def fake_gpu(*args):
        try:
            yield None
            raise AssertionError("Cancelled request must not resume inference")
        finally:
            closed.append(True)

    monkeypatch.setattr(app, "_upscale_one", fake_gpu)
    stream = app.api_enhance_stream(uploaded_sample, 1, 4)
    assert next(stream)["phase"] == "preparing"
    assert next(stream)["phase"] == "waiting_gpu"
    assert next(stream)["phase"] == "processing"
    stream.close()
    assert closed == [True]
    assert app.MODEL_LOCK.acquire(blocking=False)
    app.MODEL_LOCK.release()


def test_error_cannot_emit_ready_and_releases_lock(app, monkeypatch, uploaded_sample):
    def bad_gpu(*args):
        yield None
        raise RuntimeError("Simulated inference failure")

    monkeypatch.setattr(app, "_upscale_one", bad_gpu)
    phases = []
    with pytest.raises(app.AppError, match="Simulated inference failure"):
        for event in app.api_enhance_stream(uploaded_sample, 1, 4):
            phases.append(event["phase"])
    assert "ready" not in phases
    assert app.MODEL_LOCK.acquire(blocking=False)
    app.MODEL_LOCK.release()


def test_sync_api_remains_compatible(app, uploaded_sample):
    result = app.api_enhance(uploaded_sample, 2, 4)
    assert set(result) == {"image_url", "preview_url", "baseline_url", "info", "scale", "creativity"}
    assert result["scale"] == 2
    assert result["image_url"].startswith("/api/files/")
    assert result["preview_url"].endswith(".webp")
    assert result["baseline_url"].endswith(".webp")


def test_file_access_restricted_to_uploads_or_examples(app, uploaded_sample):
    with pytest.raises(app.AppError):
        app._local_path("/etc/passwd")
    with pytest.raises(app.AppError):
        app._local_path("../README.md")
    with pytest.raises(app.AppError):
        app._local_path("example:../../README")
    assert Path(app._local_path(uploaded_sample)).name == uploaded_sample


def test_http_endpoints_and_sse_stream(app):
    client = TestClient(app.server)

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "Kandinsky" in index_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["version"] == app.VERSION
    assert health["model_loaded"] is True
    assert health["examples_available"] is False
    assert "gpu" in health

    buf = io.BytesIO()
    Image.new("RGB", (32, 24), color=(10, 20, 30)).save(buf, format="PNG")
    upload_resp = client.post("/api/upload", files={"file": ("tiny.png", buf.getvalue(), "image/png")})
    assert upload_resp.status_code == 200
    uploaded = upload_resp.json()
    assert uploaded["path"].endswith(".png")

    enhance_resp = client.post("/api/enhance", json={"source": uploaded["path"], "scale": 2, "creativity": 4})
    assert enhance_resp.status_code == 200
    enhanced = enhance_resp.json()
    assert enhanced["scale"] == 2

    file_resp = client.get(enhanced["image_url"])
    assert file_resp.status_code == 200
    assert file_resp.headers["content-type"].startswith("image/png")
    with Image.open(io.BytesIO(file_resp.content)) as out_img:
        assert out_img.size == (64, 48)

    for key in ("preview_url", "baseline_url"):
        prev_resp = client.get(enhanced[key])
        assert prev_resp.status_code == 200
        assert prev_resp.headers["content-type"].startswith("image/webp")
        with Image.open(io.BytesIO(prev_resp.content)) as prev_img:
            assert prev_img.size == (64, 48)

    stream_resp = client.post("/api/enhance_stream", json={"source": uploaded["path"], "scale": 1, "creativity": 4})
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[5:].strip())
        for line in stream_resp.text.splitlines()
        if line.startswith("data:")
    ]
    assert [e["phase"] for e in events] == ["preparing", "waiting_gpu", "processing", "finalizing", "ready"]
    assert events[-1]["output_size"] == [32, 24]
    assert events[-1]["preview_url"].endswith(".webp")
    assert events[-1]["baseline_url"].endswith(".webp")
    assert events[-1]["image_url"].endswith(".png")

    bad_scale = client.post("/api/enhance", json={"source": uploaded["path"], "scale": 3, "creativity": 4})
    assert bad_scale.status_code == 400

    bad_file = client.get("/api/files/does-not-exist.png")
    assert bad_file.status_code == 404


def test_auto_offload_selection_for_t4_vs_l4(app, monkeypatch):
    from kandinsky_image_sr import runtime

    monkeypatch.setattr(runtime, "resolve_model_path", lambda **kwargs: Path("."))
    monkeypatch.setattr(runtime, "configure_attention", lambda *args, **kwargs: None)

    monkeypatch.setattr(
        runtime,
        "detect_gpu",
        lambda: {"available": True, "name": "Tesla T4", "vram_gb": 15.0, "bf16_native": False, "recommended_offload": True},
    )
    t4_pipe = runtime.load_pipeline(device="cuda", cpu_offload="auto", attention="native")
    assert isinstance(t4_pipe, FakePipeline)
    assert t4_pipe.offloaded is True

    monkeypatch.setattr(
        runtime,
        "detect_gpu",
        lambda: {"available": True, "name": "NVIDIA L4", "vram_gb": 22.5, "bf16_native": True, "recommended_offload": False},
    )
    l4_pipe = runtime.load_pipeline(device="cuda", cpu_offload="auto", attention="native")
    assert l4_pipe.offloaded is False
    assert l4_pipe.device == "cuda"


def test_sse_emits_error_on_unexpected_exception(app, monkeypatch, uploaded_sample):
    def crash_gpu(*args):
        yield None
        raise TypeError("bad tensor dtype")

    monkeypatch.setattr(app, "_upscale_one", crash_gpu)
    client = TestClient(app.server)
    resp = client.post("/api/enhance_stream", json={"source": uploaded_sample, "scale": 1, "creativity": 4})
    assert resp.status_code == 200
    events = [json.loads(line[5:].strip()) for line in resp.text.splitlines() if line.startswith("data:")]
    assert events[-1] == {"phase": "error", "message": "TypeError: bad tensor dtype"}
    assert app.MODEL_LOCK.acquire(blocking=False)
    app.MODEL_LOCK.release()


def test_sse_emits_keepalives_and_tile_progress(app, monkeypatch, uploaded_sample):
    import time

    def slow_gpu(image, scale, creativity):
        yield None
        time.sleep(0.06)
        cb = getattr(app._PROGRESS_STATE, "callback", None)
        if cb is not None:
            cb(1, 2)
        yield image.copy()

    monkeypatch.setattr(app, "_upscale_one", slow_gpu)
    monkeypatch.setattr(app, "SSE_KEEPALIVE_SECONDS", 0.02)
    client = TestClient(app.server)
    resp = client.post("/api/enhance_stream", json={"source": uploaded_sample, "scale": 1, "creativity": 4})
    assert resp.status_code == 200
    assert ": keepalive" in resp.text
    events = [json.loads(line[5:].strip()) for line in resp.text.splitlines() if line.startswith("data:")]
    assert any(e.get("phase") == "processing" and e.get("detail") == "Enhancing tile 1/2…" for e in events)
    assert events[-1]["phase"] == "ready"


def test_release_memory_runs_cleanly(app, monkeypatch):
    import types
    from kandinsky_image_sr import runtime

    calls = []
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: calls.append("empty_cache"),
        ipc_collect=lambda: calls.append("ipc_collect"),
    )
    monkeypatch.setattr(runtime.torch, "cuda", fake_cuda)
    runtime.release_memory()
    assert calls == ["empty_cache", "ipc_collect"]


