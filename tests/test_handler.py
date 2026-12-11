"""Testes offline do handler (sem GPU e sem baixar modelos).

    python -m pytest -q
"""

import base64
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import handler  # noqa: E402


def _png_base64(size=(32, 24), color=(200, 40, 40)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class _StubPipeline:
    """Imita uma DiffusionPipeline para validar o fluxo do handler."""

    # sample_sigmas do checkpoint exclui o sigma terminal (8 passos).
    config = {"_name_or_path": "stub-model", "sample_sigmas": [1.0, 0.98, 0.95, 0.92, 0.89, 0.84, 0.7, 0.41]}

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        count = kwargs.get("num_images_per_prompt", 1)
        size = (kwargs.get("width") or 1024, kwargs.get("height") or 1024)

        class _Out:
            images = [Image.new("RGB", size, (0, 128, 255)) for _ in range(count)]

        return _Out()


@pytest.fixture()
def stub(monkeypatch, tmp_path):
    pipe = _StubPipeline()
    monkeypatch.setattr(handler, "get_pipeline", lambda kind: (pipe, True))
    monkeypatch.setattr(handler, "OUTPUT_DIR", tmp_path)
    return pipe


@pytest.fixture()
def family_21(monkeypatch):
    monkeypatch.setattr(handler, "FAMILY", "2.1")
    return "2.1"


@pytest.fixture()
def family_20(monkeypatch):
    monkeypatch.setattr(handler, "FAMILY", "2.0")
    return "2.0"


# ---------------------------------------------------------------------------
# 2.1 (default)
# ---------------------------------------------------------------------------

def test_21_normalize_mode_auto(family_21):
    assert handler._normalize_mode({}) == "text2image"
    assert handler._normalize_mode({"image": "x", "prompt": "p"}) == "edit"
    assert handler._normalize_mode({"mode": "editar"}) == "edit"


def test_21_rejects_img2img(family_21):
    with pytest.raises(ValueError, match="QWEN_MODEL=2.0"):
        handler._normalize_mode({"mode": "img2img"})


def test_21_resolve_size(family_21):
    assert handler._resolve_size({}) == (1024, 1024)
    assert handler._resolve_size({"resolution": 512}) == (512, 512)
    assert handler._resolve_size({"aspect_ratio": "16:9", "resolution": 720}) == (1280, 720)
    assert handler._resolve_size({"aspect_ratio": "9:16", "resolution": 720}) == (720, 1280)


def test_21_text2image_defaults(stub, family_21):
    payload = handler.handler({"input": {"prompt": "a cat"}})
    assert payload["status"] == "success", payload
    assert payload["family"] == "2.1"
    assert payload["true_cfg_scale"] == 1.0
    assert payload["num_inference_steps"] == 8  # do sample_sigmas do checkpoint

    call = stub.calls[-1]
    assert "num_inference_steps" not in call  # o cronograma salvo manda
    assert call["true_cfg_scale"] == 1.0
    assert "negative_prompt" not in call  # CFG=1 não usa negativo
    assert call["use_kv_cache"] is True
    assert call["output_resolution"] == 1024


def test_21_text2image_negative_prompt_with_cfg(stub, family_21):
    payload = handler.handler(
        {"input": {"prompt": "a cat", "true_cfg_scale": 3.0, "negative_prompt": "blurry"}}
    )
    assert payload["status"] == "success", payload
    call = stub.calls[-1]
    assert call["true_cfg_scale"] == 3.0
    assert call["negative_prompt"] == "blurry"


def test_21_edit_single_image(stub, family_21):
    payload = handler.handler(
        {"input": {"mode": "edit", "prompt": "make it blue", "image": _png_base64()}}
    )
    assert payload["status"] == "success", payload
    call = stub.calls[-1]
    assert isinstance(call["image"], Image.Image)
    assert "width" not in call  # pipeline calcula pela referência


def test_21_edit_multiple_images(stub, family_21):
    payload = handler.handler(
        {"input": {"prompt": "combine", "images": [_png_base64(), _png_base64((20, 20))]}}
    )
    assert payload["status"] == "success", payload
    assert isinstance(stub.calls[-1]["image"], list)
    assert len(stub.calls[-1]["image"]) == 2


def test_21_sigmas_override(stub, family_21):
    sigmas = [1.0, 0.5, 0.0]
    payload = handler.handler({"input": {"prompt": "a cat", "sigmas": sigmas}})
    assert payload["status"] == "success", payload
    assert stub.calls[-1]["sigmas"] == sigmas
    assert payload["num_inference_steps"] == 3


def test_21_health(family_21):
    payload = handler.handler({"input": {"health": True}})
    assert payload["status"] == "ok"
    assert payload["family"] == "2.1"
    assert payload["modes"] == ["edit", "text2image"]


# ---------------------------------------------------------------------------
# 2.0 (legado)
# ---------------------------------------------------------------------------

def test_20_normalize_mode(family_20):
    assert handler._normalize_mode({"mode": "T2I"}) == "text2image"
    assert handler._normalize_mode({"mode": "editar"}) == "edit"
    assert handler._normalize_mode({"pipeline": "inpainting"}) == "inpaint"
    with pytest.raises(ValueError):
        handler._normalize_mode({"mode": "video"})


def test_20_resolve_size(family_20):
    assert handler._resolve_size({"aspect_ratio": "16:9"}) == (1664, 928)
    assert handler._resolve_size({"width": 1000, "height": 700}) == (992, 704)


def test_20_text2image_flow(stub, family_20):
    payload = handler.handler(
        {
            "input": {
                "prompt": "a cat",
                "aspect_ratio": "1:1",
                "num_inference_steps": 8,
                "true_cfg_scale": 3.0,
                "seed": 7,
            }
        }
    )
    assert payload["status"] == "success", payload
    assert payload["width"] == 1328 and payload["height"] == 1328
    assert payload["num_inference_steps"] == 8
    assert payload["seed"] == 7
    assert payload["image_base64"]
    call = stub.calls[-1]
    assert call["num_inference_steps"] == 8
    assert call["negative_prompt"] == " "


def test_20_multiple_images(stub, family_20):
    payload = handler.handler(
        {"input": {"prompt": "a cat", "num_images_per_prompt": 3, "seed": -1}}
    )
    assert payload["status"] == "success", payload
    assert len(payload["images"]) == 3
    assert payload["seed"] >= 0


def test_allowed_modes_blocks_edit(monkeypatch):
    monkeypatch.setattr(handler, "FAMILY", "2.0")
    monkeypatch.setattr(handler, "ALLOWED_MODES", {"text2image", "img2img", "inpaint"})
    with pytest.raises(ValueError, match="desativado"):
        handler._normalize_mode({"mode": "edit"})
    assert handler._normalize_mode({"mode": "inpaint"}) == "inpaint"


def test_20_img2img_requires_image(stub, family_20):
    payload = handler.handler({"input": {"mode": "img2img", "prompt": "x"}})
    assert payload["status"] == "error"
    assert "image" in payload["message"]


def test_20_inpaint_requires_mask(stub, family_20):
    payload = handler.handler(
        {"input": {"mode": "inpaint", "prompt": "x", "image": _png_base64()}}
    )
    assert payload["status"] == "error"
    assert "mask" in payload["message"]


# ---------------------------------------------------------------------------
# Comuns
# ---------------------------------------------------------------------------

def test_load_image_data_uri_and_base64():
    encoded = _png_base64()
    assert handler._load_image(f"data:image/png;base64,{encoded}").size == (32, 24)
    assert handler._load_image(encoded).size == (32, 24)
    with pytest.raises(ValueError):
        handler._load_image("/etc/passwd")


def test_missing_prompt(family_21):
    payload = handler.handler({"input": {"mode": "text2image"}})
    assert payload["status"] == "error"
    assert "prompt" in payload["message"]


def test_invalid_parameter_range(stub, family_21):
    payload = handler.handler({"input": {"prompt": "x", "num_images_per_prompt": 9}})
    assert payload["status"] == "error"
