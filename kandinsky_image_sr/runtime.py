"""Colab and local CUDA runtime helpers for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import ctypes
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps

from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.attention import AttentionBackend, configure_attention
from kandinsky_image_sr.image_processor import to_srgb
from kandinsky_image_sr.pipeline import DEFAULT_TIMESTEPS

MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
MODEL_REVISION = "a4c0b6cdb9456c7dca23771303d5059d8b610807"
MAX_OUTPUT_SIDE = 8192


def detect_gpu() -> dict[str, Any]:
    """Return CUDA device details and whether CPU offloading is recommended."""
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not getattr(cuda, "is_available", lambda: False)():
        return {
            "available": False,
            "name": None,
            "vram_gb": 0.0,
            "bf16_native": False,
            "compute_capability": None,
            "recommended_offload": False,
        }

    try:
        props = cuda.get_device_properties(0)
        name = getattr(props, "name", None) or cuda.get_device_name(0)
        total_memory = float(getattr(props, "total_memory", 0))
        vram_gb = round(total_memory / (1024**3), 2)
        cc = cuda.get_device_capability(0)
        cc_list = [int(cc[0]), int(cc[1])]
        is_bf16 = getattr(cuda, "is_bf16_supported", lambda: False)
        bf16_native = bool(cc >= (8, 0) and is_bf16())
        recommended_offload = bool(vram_gb > 0 and vram_gb < 20.0)
        return {
            "available": True,
            "name": name,
            "vram_gb": vram_gb,
            "bf16_native": bf16_native,
            "compute_capability": cc_list,
            "recommended_offload": recommended_offload,
        }
    except Exception:
        return {
            "available": True,
            "name": None,
            "vram_gb": 0.0,
            "bf16_native": False,
            "compute_capability": None,
            "recommended_offload": False,
        }


def _is_valid_local_bundle(path: Path) -> bool:
    transformer = path / "transformer/config.json"
    index = path / "model_index.json"
    vae_config = path / "vae/config.json"
    vae_weights = path / "vae/diffusion_pytorch_model.safetensors"
    if not (
        transformer.is_file()
        and index.is_file()
        and vae_config.is_file()
        and vae_weights.is_file()
        and vae_weights.stat().st_size > 1024
    ):
        return False
    config = json.loads(index.read_text(encoding="utf-8"))
    transformer_cfg = json.loads(transformer.read_text(encoding="utf-8"))
    return bool(
        transformer_cfg.get("baked_visual_modulation")
        and 1 in config.get("upscale_factors", ())
        and config.get("one_step_t_by_factor", {}).get("1") == DEFAULT_TIMESTEPS[1]
    )


def download_model_to_dir(
    target_dir: str | Path,
    *,
    revision: str | None = None,
    token: str | bool | None = None,
) -> Path:
    """Download a symlink-free model bundle into `target_dir`."""
    resolved_token = token if token is not None else (os.getenv("HF_TOKEN") or False)
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        MODEL_ID,
        revision=revision or os.getenv("ISR_MODEL_REVISION", MODEL_REVISION),
        local_dir=str(target),
        allow_patterns=["model_index.json", "transformer/*.json", "transformer/*.safetensors", "vae/*"],
        token=resolved_token,
    )
    return target


def resolve_model_path(
    model_path: str | Path | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
) -> Path:
    """Use a valid local model directory if present, otherwise fetch from HF Hub."""
    candidate = model_path or os.getenv("ISR_MODEL_PATH")
    if candidate:
        local = Path(candidate)
        if _is_valid_local_bundle(local):
            return local
    resolved_token = token if token is not None else (os.getenv("HF_TOKEN") or False)
    return Path(
        snapshot_download(
            MODEL_ID,
            revision=revision or os.getenv("ISR_MODEL_REVISION", MODEL_REVISION),
            allow_patterns=["model_index.json", "transformer/*.json", "transformer/*.safetensors", "vae/*"],
            token=resolved_token,
        )
    )


def _parse_offload_setting(cpu_offload: str | bool | None) -> str | bool:
    if isinstance(cpu_offload, bool):
        return cpu_offload
    value = str(cpu_offload if cpu_offload is not None else "auto").strip().lower()
    if value == "auto":
        env_val = os.getenv("ISR_CPU_OFFLOAD")
        if env_val is None or not env_val.strip():
            return "auto"
        value = env_val.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    if value == "auto":
        return "auto"
    raise ValueError(f"cpu_offload must be 'auto', true, or false, got {cpu_offload!r}")


def load_pipeline(
    model_path: str | Path | None = None,
    *,
    device: str | None = None,
    cpu_offload: str | bool = "auto",
    gguf_path: str | Path | None = None,
    attention: str = "auto",
    revision: str | None = None,
    token: str | bool | None = None,
) -> KandinskyImageSRPipeline:
    """Load KandinskyImageSRPipeline with optional CPU offloading, GGUF weights, and attention backend."""
    cuda = getattr(torch, "cuda", None)
    cuda_available = bool(cuda is not None and getattr(cuda, "is_available", lambda: False)())
    resolved_device = device or os.getenv("ISR_DEVICE") or ("cuda" if cuda_available else "cpu")
    resolved_gguf = gguf_path or os.getenv("ISR_GGUF_PATH")
    resolved_path = resolve_model_path(model_path=model_path, revision=revision, token=token)

    offload_mode = _parse_offload_setting(cpu_offload)
    explicit_offload = offload_mode is True
    if offload_mode == "auto":
        gpu_info = detect_gpu()
        use_offload = bool(resolved_device.startswith("cuda") and gpu_info["recommended_offload"])
    else:
        use_offload = bool(offload_mode)

    if resolved_gguf:
        from kandinsky_image_sr.quantization import load_quantized_pipeline

        pipeline = load_quantized_pipeline(str(resolved_path), resolved_gguf, device=resolved_device)
        if explicit_offload and resolved_device.startswith("cuda"):
            pipeline.enable_model_cpu_offload()
    else:
        pipeline = KandinskyImageSRPipeline.from_pretrained(
            resolved_path, dtype=torch.bfloat16, local_files_only=True
        )
        if use_offload and resolved_device.startswith("cuda"):
            pipeline.enable_model_cpu_offload()
        else:
            pipeline = pipeline.to(resolved_device)

    backend_name = (attention or os.getenv("ISR_ATTENTION") or "auto").strip().lower()
    configure_attention(pipeline.transformer, AttentionBackend(backend_name), torch.device(resolved_device))
    return pipeline


def fit_input_size(size: tuple[int, int], scale: int) -> tuple[int, int]:
    """Clamp input dimensions so the longest output side stays within MAX_OUTPUT_SIDE."""
    max_input_side = MAX_OUTPUT_SIDE // scale
    longest_side = max(size)
    if longest_side <= max_input_side:
        return size
    width, height = size
    ratio = max_input_side / longest_side
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def release_memory() -> None:
    """Force garbage collection, clear CUDA cache, and trim Linux glibc heap arenas."""
    gc.collect()
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and getattr(cuda, "is_available", lambda: False)():
        for fn_name in ("empty_cache", "ipc_collect"):
            fn = getattr(cuda, fn_name, None)
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def enhance_image(
    pipeline: KandinskyImageSRPipeline,
    source: Image.Image | str | Path,
    *,
    scale: int = 4,
    creativity: int = 4,
) -> tuple[Image.Image, dict[str, Any]]:
    """Run single-image enhancement/upscaling with EXIF orientation, sRGB, and 8192px cap."""
    scale_value = int(scale)
    creativity_value = int(creativity)
    if scale_value not in pipeline.upscale_factors:
        raise ValueError(f"scale must be one of {pipeline.upscale_factors}, got {scale_value}")
    if not 0 <= creativity_value <= 8:
        raise ValueError(f"creativity must be an integer from 0 to 8, got {creativity_value}")

    if isinstance(source, Image.Image):
        image = to_srgb(ImageOps.exif_transpose(source))
    else:
        with Image.open(source) as opened:
            image = to_srgb(ImageOps.exif_transpose(opened))

    original_size = image.size
    fitted_size = fit_input_size(original_size, scale_value)
    if fitted_size != original_size:
        image = image.resize(fitted_size, resample=Image.Resampling.LANCZOS)

    try:
        result = pipeline(image, upscale_factor=scale_value, creativity=creativity_value).images[0]
        metadata = {
            "input_size": list(original_size),
            "processed_size": list(fitted_size),
            "output_size": list(result.size),
            "scale": scale_value,
            "creativity": creativity_value,
            "resized_input": fitted_size != original_size,
        }
        return result, metadata
    finally:
        del image
        release_memory()
