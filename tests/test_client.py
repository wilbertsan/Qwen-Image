"""Testes do cliente (sem rede real)."""

import base64
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import generate  # noqa: E402


def _png_b64() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 200, 120)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_build_payload_text2image():
    args = SimpleNamespace(
        prompt="a cat", resolution=1024, cfg=1.0, steps=50, seed=42, num_images=2,
        aspect_ratio="16:9", negative_prompt=None, image=None,
    )
    payload = generate.build_payload(args)
    assert payload["input"]["prompt"] == "a cat"
    assert payload["input"]["aspect_ratio"] == "16:9"
    assert payload["input"]["num_inference_steps"] == 50
    assert payload["input"]["num_images_per_prompt"] == 2
    assert "images" not in payload["input"]


def test_build_payload_omits_server_defaults():
    args = SimpleNamespace(
        prompt="a cat", resolution=None, cfg=None, steps=None, seed=42, num_images=1,
        aspect_ratio=None, negative_prompt=None, image=None,
    )
    payload = generate.build_payload(args)
    for key in ("resolution", "true_cfg_scale", "num_inference_steps", "aspect_ratio"):
        assert key not in payload["input"]


def test_build_payload_edit_uses_data_uri(tmp_path):
    image = tmp_path / "ref.png"
    Image.new("RGB", (8, 8)).save(image)
    args = SimpleNamespace(
        prompt="edit", resolution=None, cfg=None, steps=None, seed=42, num_images=1,
        aspect_ratio=None, negative_prompt=None, image=[str(image)],
    )
    payload = generate.build_payload(args)
    assert payload["input"]["mode"] == "edit"
    assert payload["input"]["images"][0].startswith("data:image/png;base64,")


def test_save_images_single_and_multiple(tmp_path):
    out = tmp_path / "out"
    single = generate.save_images({"image_base64": _png_b64()}, out, "a")
    assert len(single) == 1 and single[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    multiple = generate.save_images(
        {"images": [{"base64": _png_b64()}, {"base64": _png_b64()}]}, out, "b"
    )
    assert [p.name for p in multiple] == ["b-0.png", "b-1.png"]


def test_save_images_without_base64(tmp_path, capsys):
    saved = generate.save_images({"images": [{"path": "/workspace/outputs/x.png"}]}, tmp_path, "c")
    assert saved == []
    assert "/workspace/outputs/x.png" in capsys.readouterr().err


def test_main_end_to_end(monkeypatch, tmp_path):
    body = {
        "id": "job1",
        "status": "COMPLETED",
        "output": {
            "status": "success",
            "width": 1024,
            "height": 1024,
            "seed": 42,
            "num_inference_steps": 8,
            "generation_seconds": 9.5,
            "image_base64": _png_b64(),
        },
    }

    class _Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return body

    monkeypatch.setattr(generate.requests, "request", lambda *a, **k: _Response())
    monkeypatch.setenv("RUNPOD_API_KEY", "chave-fake")
    monkeypatch.setattr(sys, "argv", ["generate.py", "a cat", "-o", str(tmp_path)])

    assert generate.main() == 0
    files = list(tmp_path.glob("*.png"))
    assert len(files) == 1
    assert files[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_main_reports_worker_error(monkeypatch, tmp_path):
    body = {"id": "job1", "status": "COMPLETED", "output": {"status": "error", "message": "CUDA OOM"}}

    class _Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return body

    monkeypatch.setattr(generate.requests, "request", lambda *a, **k: _Response())
    monkeypatch.setenv("RUNPOD_API_KEY", "chave-fake")
    monkeypatch.setattr(sys, "argv", ["generate.py", "a cat", "-o", str(tmp_path)])

    with pytest.raises(SystemExit, match="CUDA OOM"):
        generate.main()


def test_wait_polls_until_completed(monkeypatch):
    calls = iter([
        {"id": "job1", "status": "IN_QUEUE"},
        {"id": "job1", "status": "IN_PROGRESS"},
        {"id": "job1", "status": "COMPLETED", "output": {"status": "success"}},
    ])
    monkeypatch.setattr(generate, "_request", lambda *a, **k: next(calls))
    monkeypatch.setattr(generate.time, "sleep", lambda _s: None)

    job = generate.wait("http://x", "key", {"id": "job1", "status": "IN_QUEUE"}, timeout=10)
    assert job["status"] == "COMPLETED"
    assert job["output"]["status"] == "success"
