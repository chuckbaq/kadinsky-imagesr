"""CPU-only API harness. Explicit stand-in: does not test model inference."""

import importlib
import os
import sys
import types
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["NO_PROXY"] = "127.0.0.1,localhost"

import huggingface_hub


class FakePipeline:
    upscale_factors = (1, 2, 4)

    def __init__(self):
        self.transformer = types.SimpleNamespace(set_attention_backend=lambda backend: None)
        self.offloaded = False
        self.device = "cpu"

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def to(self, device):
        self.device = device
        return self

    def enable_model_cpu_offload(self):
        self.offloaded = True
        return self

    def __call__(self, image, upscale_factor, creativity):
        return types.SimpleNamespace(
            images=[
                image.resize(
                    tuple(n * upscale_factor for n in image.size),
                    Image.Resampling.BICUBIC,
                )
            ]
        )


def load():
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.Tensor = type("Tensor", (), {})
    torch.device = lambda dev: types.SimpleNamespace(type=str(dev).split(":")[0])
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = torch

    package = types.ModuleType("kandinsky_image_sr")
    package.__path__ = [str(ROOT / "kandinsky_image_sr")]
    package.KandinskyImageSRPipeline = FakePipeline
    sys.modules["kandinsky_image_sr"] = package

    pipeline = types.ModuleType("kandinsky_image_sr.pipeline")
    pipeline.DEFAULT_TIMESTEPS = {1: 0.05, 2: 0.15, 4: 0.244}
    sys.modules["kandinsky_image_sr.pipeline"] = pipeline

    huggingface_hub.snapshot_download = lambda *a, **k: str(ROOT)
    app = importlib.import_module("app")
    app.PIPELINE = FakePipeline()
    return app


if __name__ == "__main__":
    import uvicorn

    app = load()
    uvicorn.run(app.server, host="0.0.0.0", port=7860)
