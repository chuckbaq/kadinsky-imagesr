# Kandinsky ImageSR 2.0 (Colab & Local CUDA)

Version **0.3.0-colab**. An image-first Studio interface and Python runtime for Kandinsky ImageSR 2.0, packaged for Google Colab (with tunnel support and direct notebook inference) and local CUDA machines without Hugging Face Spaces or ZeroGPU dependencies.

Upload, drop or paste an image; choose ×1, ×2 or ×4 and select **Enhance** or **Upscale**. **Creativity** opens the 0–8 setting (default 4). **Fill** is the default viewer mode: the image covers the full-width viewer while preserving proportions; drag or scroll to reframe. **Fit** shows the complete image and **100%** shows native pixels. **Download** saves the full-resolution lossless RGB PNG.

The pipeline retains the model's timestep mapping, BF16 precision, 1024-pixel output tiles, 25% overlap, EXIF orientation, sRGB conversion, bicubic comparison baseline, and parallel PNG encoder. The longest output side is capped at 8192 pixels (larger inputs are resized before processing).

## Google Colab

Open [`colab.ipynb`](colab.ipynb) in Google Colab:

1. **Check GPU & Runtime**: Inspects the allocated GPU (`L4`, `A100`, or fallback `T4`), VRAM, and native BF16 support.
2. **Install dependencies**: Installs `requirements.txt` without overwriting Colab's preinstalled CUDA PyTorch (with an option to install `gguf`).
3. **Optional Google Drive cache**: Persists Hugging Face model downloads across Colab sessions via `HF_HOME`.
4. **Load pipeline**: Supports `cpu_offload` (`auto`, `true`, `false`), `attention` (`auto`, `native`, `flash`), and optional GGUF/TorchAO quantized weights.
   - **L4 (24 GB) / A100 (40/80 GB)**: `auto` keeps the model on GPU with native BF16.
   - **T4 (15 GB fallback)**: `auto` enables `enable_model_cpu_offload()` automatically; optional GGUF weights further reduce VRAM usage.
5. **Direct notebook inference**: Upload or point to an image, run `enhance_image(...)`, preview before/after, and download the PNG directly in the notebook.
6. **Tunneled Studio Web UI**: Reuses the loaded pipeline in memory, starts `uvicorn` on `127.0.0.1:7860`, and exposes the `static/` Studio UI over a `cloudflared` tunnel (with `google.colab.output.serve_kernel_port_as_window(7860)` as a fallback).

## Local CUDA Server

Install PyTorch with CUDA for your system, then:

```sh
pip install -r requirements.txt
python app.py
```

CLI options:

- `--host` (default `0.0.0.0`) and `--port` (default `7860`)
- `--device` (defaults to `cuda` if available, else `cpu`, or `ISR_DEVICE`)
- `--cpu-offload` (`auto` | `true` | `false`, or `ISR_CPU_OFFLOAD`)
- `--gguf` (path to an ImageSR `.gguf` file or TorchAO transformer directory, or `ISR_GGUF_PATH`)
- `--attention` (`auto` | `flash` | `flash3` | `native`, or `ISR_ATTENTION`)
- `--model-path` (local model directory, or `ISR_MODEL_PATH`)
- `--lazy` (defer model loading until the first inference request)

## Runtime and HTTP API

The backend is a Starlette + Uvicorn app serving the frontend from `static/`:

- `GET /` — Studio web UI
- `GET /health` — Version, model revision, load status, examples availability, and detected GPU info
- `POST /api/upload` — Multipart image upload (`file`), returning `{"path", "url"}`
- `GET /api/files/{filename}` — Serves uploaded inputs and generated PNGs from the session upload directory
- `POST /api/enhance` — Synchronous JSON endpoint (`{"source", "scale", "creativity"}`) returning `{"image_url", "baseline_url", "info", "scale", "creativity"}`
- `POST /api/enhance_stream` — Server-Sent Events (`text/event-stream`) emitting phase events (`preparing`, `waiting_gpu`, `processing`, `finalizing`, `ready`, or `error`)

## Validation

```sh
pip install pytest httpx
python -m pytest -q tests/test_contract.py
node --test tests/image-utils.test.mjs
```

These tests use `tests/fake_runtime.py` as an explicit CPU simulation harness for API contracts, SSE phase streaming, cancellation/lock cleanup, resizing rules, and file-access boundaries. They do not exercise real GPU inference or model quality.

## Credits and licenses

- [Kandinsky Lab](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0): model and pipeline, MIT.
- [Original Space](https://huggingface.co/spaces/kandinskylab/Kandinsky-ImageSR-2.0-Demo): inference integration and comparison assets. Upstream revision recorded in `UPSTREAM.json`.
- The bundled VAE is from [FLUX.1-schnell by Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.1-schnell), Apache-2.0.
- UI and UX by [Sylvain Filoni / fffiloni](https://huggingface.co/fffiloni).
