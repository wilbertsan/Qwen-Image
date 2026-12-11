"""Qwen-Image — endpoint serverless para RunPod.

Duas famílias de modelo, escolhidas por QWEN_MODEL:

    QWEN_MODEL=2.1-turbo (default)
        Qwen/Qwen-Image-2.1-Turbo — 7B, 30 GB bf16, 8 passos (cronograma salvo)
        Um único pipeline serve texto→imagem e edição:
            text2image  QwenImage21Pipeline
            edit        QwenImage21Pipeline (com imagem de referência)

    QWEN_MODEL=2.0
        Qwen/Qwen-Image (20B) + Qwen/Qwen-Image-Edit-2509:
            text2image  QwenImagePipeline
            img2img     QwenImageImg2ImgPipeline
            inpaint     QwenImageInpaintPipeline
            edit        QwenImageEditPlusPipeline

Os pesos são carregados uma única vez por worker e reutilizados entre jobs.
O layout do volume é detectado automaticamente (MODEL_ROOT, /runpod-volume,
cache do Hugging Face) ou apontado pelas variáveis de diretório.

Variáveis de ambiente:
    QWEN_MODEL          2.1-turbo | 2.0       (default 2.1-turbo)
    MODEL_ROOT          raiz dos modelos      (default /runpod-volume/models)
    QWEN21_DIR          diffusers repo do Qwen-Image-2.1-Turbo
    QWEN_TEXT_DIR       diffusers repo do Qwen-Image
    QWEN_EDIT_DIR       diffusers repo do Qwen-Image-Edit-2509
    QWEN_QUANTIZATION   none | int8 | fp8     (default none)
    QWEN_OFFLOAD        none | cpu | sequential
                        (default: none no 2.1, cpu no 2.0)
    QWEN_TORCH_COMPILE  0 | 1                 (default 0)
    QWEN_ALLOW_DOWNLOAD 0 | 1                 (default 0)
    QWEN_MAX_CACHED     pipelines em memória  (default 1)
    QWEN_LORA_REPO      repo HF de LoRA a carregar junto (opcional)
    QWEN_LORA_FILE      arquivo do LoRA dentro do repo (opcional)
    QWEN_LORA_SCALE     escala do LoRA        (default 1.0)
    OUTPUT_DIR          onde salvar PNGs      (default /runpod-volume/outputs)
    RETURN_BASE64       auto | 0 | 1          (default auto)
"""

import base64
import gc
import io
import logging
import os
import threading
import time
import traceback
import urllib.request
import uuid
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("qwen-image")

SERVICE_VERSION = "2-qwen-image"

import runpod  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

QWEN_MODEL = os.getenv("QWEN_MODEL", "2.1-turbo").strip().lower()
FAMILY = "2.1" if QWEN_MODEL.startswith("2.1") else "2.0"

REPO_21 = os.getenv("QWEN21_REPO", "Qwen/Qwen-Image-2.1-Turbo")
TEXT_REPO = os.getenv("QWEN_TEXT_REPO", "Qwen/Qwen-Image")
EDIT_REPO = os.getenv("QWEN_EDIT_REPO", "Qwen/Qwen-Image-Edit-2509")

MODEL_ROOT = Path(os.getenv("MODEL_ROOT", "/runpod-volume/models"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/runpod-volume/outputs"))

QUANTIZATION = os.getenv("QWEN_QUANTIZATION", "none").strip().lower()
OFFLOAD = os.getenv("QWEN_OFFLOAD", "").strip().lower() or ("none" if FAMILY == "2.1" else "cpu")
TORCH_COMPILE = os.getenv("QWEN_TORCH_COMPILE", "0").strip().lower() in {"1", "true", "yes", "on"}
ALLOW_DOWNLOAD = os.getenv("QWEN_ALLOW_DOWNLOAD", "0").strip().lower() in {"1", "true", "yes", "on"}
MAX_CACHED = max(1, int(os.getenv("QWEN_MAX_CACHED", "1")))

RESOLUTION_21 = int(os.getenv("QWEN_RESOLUTION", "1024"))

# Presets do Qwen-Image 2.0 (área ~1.76 Mpx).
ASPECT_RATIOS_20 = {
    "1:1": (1328, 1328),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1140),
    "3:4": (1140, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}

# Multiplicadores do 2.1: o model card usa presets de ~4 Mpx, aqui o tamanho
# base vem de QWEN_RESOLUTION / input.resolution (default 1024).
_ASPECT_FACTORS = {
    "1:1": (1, 1),
    "16:9": (16, 9),
    "9:16": (9, 16),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
}

DEFAULT_NEGATIVE = " "
MODE_ALIASES = {
    "auto": "auto",
    "text2image": "text2image",
    "t2i": "text2image",
    "text-to-image": "text2image",
    "txt2img": "text2image",
    "generate": "text2image",
    "edit": "edit",
    "editar": "edit",
    "qwen-image-edit": "edit",
    "img2img": "img2img",
    "image-to-image": "img2img",
    "inpaint": "inpaint",
    "inpainting": "inpaint",
}
MODES_21 = {"text2image", "edit"}
MODES_20 = {"text2image", "img2img", "inpaint", "edit"}

# Restringe os modos deste endpoint (ex.: "text2image,img2img,inpaint" quando
# o repo do Edit nao esta disponivel). Vazio = todos os modos da familia.
ALLOWED_MODES = {
    part.strip() for part in os.getenv("QWEN_ALLOWED_MODES", "").split(",") if part.strip()
} or None

HF_HUB_DIRS = [
    Path(os.getenv("HF_HOME", "/runpod-volume/huggingface-cache")) / "hub",
    Path("/runpod-volume/huggingface-cache/hub"),
    Path("/root/.cache/huggingface/hub"),
]


# ---------------------------------------------------------------------------
# Descoberta de modelos
# ---------------------------------------------------------------------------

def _is_diffusers_dir(path: Path) -> bool:
    return (path / "model_index.json").is_file()


def _hf_snapshot(repo_id: str) -> Path | None:
    slug = "models--" + repo_id.replace("/", "--")
    found: list[Path] = []
    for hub in HF_HUB_DIRS:
        snapshots = hub / slug / "snapshots"
        try:
            if not snapshots.is_dir():
                continue
            found.extend(p for p in snapshots.iterdir() if p.is_dir())
        except OSError:
            # cache inacessível (ex.: /root sem permissão): tenta o próximo
            continue
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for candidate in found:
        if _is_diffusers_dir(candidate):
            return candidate
    return None


def _repo_for(kind: str) -> str:
    if FAMILY == "2.1":
        return REPO_21
    return EDIT_REPO if kind == "edit" else TEXT_REPO


def _dir_env_for(kind: str) -> str | None:
    if FAMILY == "2.1":
        return os.getenv("QWEN21_DIR")
    return os.getenv("QWEN_EDIT_DIR" if kind == "edit" else "QWEN_TEXT_DIR")


def resolve_model(kind: str) -> str:
    """Diretório local do diffusers ou, se permitido, o repo id do HF."""
    repo = _repo_for(kind)
    name = repo.rsplit("/", 1)[-1]

    candidates: list[Path] = []
    for value in (_dir_env_for(kind), os.getenv("MODEL_DIR")):
        if value:
            candidates.append(Path(value))
    candidates += [
        MODEL_ROOT / name,
        Path("/runpod-volume") / name,
        Path("/runpod-volume/models") / name,
        Path("/workspace/models") / name,
        Path("/models") / name,
    ]

    for candidate in candidates:
        if _is_diffusers_dir(candidate):
            return str(candidate)

    snapshot = _hf_snapshot(repo)
    if snapshot is not None:
        return str(snapshot)

    if ALLOW_DOWNLOAD:
        log.warning("modelo %s ausente no volume; baixando %s (pode demorar)", kind, repo)
        return repo

    tested = "\n- ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Modelo do Qwen-Image ({kind}) nao encontrado.\n"
        f"Baixe antes:  python scripts/download_models.py --which {'turbo' if FAMILY == '2.1' else 'all'}\n"
        f"Ou defina QWEN_ALLOW_DOWNLOAD=1 / QWEN21_DIR / QWEN_TEXT_DIR / QWEN_EDIT_DIR.\n"
        f"Caminhos testados:\n- {tested}"
    )


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------

_PIPELINES: "OrderedDict[str, object]" = OrderedDict()
_LOAD_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()


def _pipeline_class(kind: str):
    if FAMILY == "2.1":
        from diffusers import QwenImage21Pipeline

        return QwenImage21Pipeline

    from diffusers import (
        QwenImageEditPlusPipeline,
        QwenImageImg2ImgPipeline,
        QwenImageInpaintPipeline,
        QwenImagePipeline,
    )

    return {
        "text2image": QwenImagePipeline,
        "img2img": QwenImageImg2ImgPipeline,
        "inpaint": QwenImageInpaintPipeline,
        "edit": QwenImageEditPlusPipeline,
    }[kind]


def _quantization_config():
    """Quantiza só o transformer; o text encoder fica em bf16.

    fp8  -> Float8WeightOnlyConfig, exige GPU sm_89+ (L40S, RTX 4090, H100).
    int8 -> Int8WeightOnlyConfig, funciona em qualquer GPU (inclui A40 sm_86).
    """
    if QUANTIZATION in {"none", "", "bf16", "no"}:
        return None

    from diffusers import PipelineQuantizationConfig, TorchAoConfig

    if QUANTIZATION == "fp8":
        from torchao.quantization import Float8WeightOnlyConfig

        quant_type = Float8WeightOnlyConfig()
    elif QUANTIZATION == "int8":
        from torchao.quantization import Int8WeightOnlyConfig

        quant_type = Int8WeightOnlyConfig()
    else:
        raise ValueError(
            f"QWEN_QUANTIZATION invalido: {QUANTIZATION!r} (use 'none', 'int8' ou 'fp8')"
        )

    return PipelineQuantizationConfig(quant_mapping={"transformer": TorchAoConfig(quant_type)})


def _apply_lora(pipe) -> dict | None:
    repo = os.getenv("QWEN_LORA_REPO")
    if not repo:
        return None
    weight_name = os.getenv("QWEN_LORA_FILE") or None
    scale = float(os.getenv("QWEN_LORA_SCALE", "1.0"))
    pipe.load_lora_weights(repo, weight_name=weight_name, adapter_name="endpoint")
    pipe.set_adapters(["endpoint"], adapter_weights=[scale])
    log.info("LoRA carregado repo=%s file=%s scale=%s", repo, weight_name, scale)
    return {"repo": repo, "weight_name": weight_name, "scale": scale}


def _load(kind: str):
    path = resolve_model(kind)
    cls = _pipeline_class(kind)
    started = time.perf_counter()

    kwargs = {"dtype": torch.bfloat16}
    quant = _quantization_config()
    if quant is not None:
        kwargs["quantization_config"] = quant

    log.info(
        "carregando family=%s %s de %s (quant=%s offload=%s compile=%s)",
        FAMILY, kind, path, QUANTIZATION, OFFLOAD, TORCH_COMPILE,
    )
    pipe = cls.from_pretrained(path, **kwargs)

    if OFFLOAD == "cpu":
        pipe.enable_model_cpu_offload()
    elif OFFLOAD == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif OFFLOAD in {"none", "", "gpu"}:
        pipe.to("cuda")
    else:
        raise ValueError(
            f"QWEN_OFFLOAD invalido: {OFFLOAD!r} (use 'none', 'cpu' ou 'sequential')"
        )

    if TORCH_COMPILE:
        pipe.transformer = torch.compile(pipe.transformer)

    pipe.set_progress_bar_config(disable=True)
    _apply_lora(pipe)

    log.info("%s pronto em %.1fs", kind, time.perf_counter() - started)
    return pipe


def get_pipeline(kind: str):
    """Mantém no máximo MAX_CACHED pipelines vivos no worker."""
    with _LOAD_LOCK:
        if kind in _PIPELINES:
            _PIPELINES.move_to_end(kind)
            return _PIPELINES[kind], False

        while len(_PIPELINES) >= MAX_CACHED:
            old_kind, old_pipe = _PIPELINES.popitem(last=False)
            log.info("descartando pipeline %s", old_kind)
            del old_pipe
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        pipe = _load(kind)
        _PIPELINES[kind] = pipe
        return pipe, True


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"available": False}
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": props.name,
        "capability": f"{props.major}.{props.minor}",
        "total_gb": round(props.total_memory / 1024**3, 1),
    }


def _versions() -> dict:
    import accelerate
    import diffusers
    import transformers

    return {
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
    }


def _load_image(value) -> Image.Image:
    """Aceita PIL, URL http(s), data URI ou base64 puro."""
    if isinstance(value, Image.Image):
        return value.convert("RGB")

    if not isinstance(value, str) or not value.strip():
        raise ValueError("imagem invalida: envie URL http(s), data URI ou base64")

    value = value.strip()

    if value.startswith(("http://", "https://")):
        with urllib.request.urlopen(value, timeout=90) as response:
            raw = response.read()
    else:
        if value.startswith("data:"):
            _, _, value = value.partition(",")
        value = "".join(value.split())
        try:
            raw = base64.b64decode(value, validate=True)
        except Exception as exc:
            raise ValueError(
                "base64 invalido; o worker nao acessa arquivos locais, "
                f"envie URL/data URI/base64 ({exc})"
            ) from exc

    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"conteudo nao e uma imagem valida: {exc}") from exc


def _load_mask(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("L")
    return _load_image(value).convert("L")


def _snap(value, low: int = 256, high: int = 3072, multiple: int = 16) -> int:
    value = int(round(float(value) / multiple)) * multiple
    return max(low, min(high, value))


def _images_from(data: dict) -> list:
    values = data.get("images")
    if values is None and data.get("image") is not None:
        values = [data["image"]]
    if values is None:
        return []
    if not isinstance(values, list):
        values = [values]
    return values


def _aspect_key(aspect) -> str:
    key = str(aspect).replace(" ", "").replace("/", ":")
    if key not in _ASPECT_FACTORS:
        raise ValueError(
            f"aspect_ratio invalido: {aspect!r} (use {', '.join(_ASPECT_FACTORS)})"
        )
    return key


def _resolve_size(data: dict, image: Image.Image | None = None) -> tuple[int | None, int | None]:
    width, height = data.get("width"), data.get("height")
    aspect = data.get("aspect_ratio")

    if FAMILY == "2.1":
        base = int(data.get("resolution") or RESOLUTION_21)
        base = _snap(base, low=256, high=3072)
        if aspect:
            key = _aspect_key(aspect)
            num, den = _ASPECT_FACTORS[key]
            if num >= den:
                return _snap(base * num / den), _snap(base)
            return _snap(base), _snap(base * den / num)
        if width and height:
            return _snap(width), _snap(height)
        if image is not None:
            # Deixa o pipeline calcular pelo output_resolution e proporção da imagem.
            return None, None
        return base, base

    if aspect:
        return ASPECT_RATIOS_20[_aspect_key(aspect)]

    if width and height:
        return _snap(width), _snap(height)

    if image is not None:
        iw, ih = image.size
        scale = min(1.0, (1024 * 1024 / (iw * ih)) ** 0.5)
        return _snap(iw * scale), _snap(ih * scale)

    return ASPECT_RATIOS_20["1:1"]


def _normalize_mode(data: dict) -> str:
    raw = str(data.get("mode") or data.get("pipeline") or data.get("task") or "auto").strip().lower()
    mode = MODE_ALIASES.get(raw)
    if mode is None:
        raise ValueError(f"mode invalido: {raw!r} (use {', '.join(MODE_ALIASES)})")

    allowed = MODES_21 if FAMILY == "2.1" else MODES_20
    if mode == "auto":
        mode = "edit" if (_images_from(data) and data.get("prompt")) else "text2image"

    if mode not in allowed:
        raise ValueError(
            f"mode {mode!r} nao existe no Qwen-Image {FAMILY}. "
            f"Disponiveis: {', '.join(sorted(allowed))}. "
            "Use QWEN_MODEL=2.0 para img2img/inpaint."
        )

    if ALLOWED_MODES is not None and mode not in ALLOWED_MODES:
        raise ValueError(
            f"mode {mode!r} desativado neste endpoint (QWEN_ALLOWED_MODES). "
            f"Use: {', '.join(sorted(ALLOWED_MODES))}."
        )
    return mode


def _parse_int(data: dict, key: str, default: int, low: int, high: int) -> int:
    value = int(data.get(key, default))
    if not low <= value <= high:
        raise ValueError(f"{key} deve estar entre {low} e {high} (recebido {value})")
    return value


def _parse_float(data: dict, key: str, default: float, low: float, high: float) -> float:
    value = float(data.get(key, default))
    if not low <= value <= high:
        raise ValueError(f"{key} deve estar entre {low} e {high} (recebido {value})")
    return value


def _seed(data: dict) -> int:
    seed = int(data.get("seed", 42))
    if seed < 0:
        seed = int.from_bytes(os.urandom(4), "little") % (2**32 - 1)
    return seed


def _generators(seed: int, count: int):
    # O 2.1 usa gerador em CPU no exemplo oficial; o 2.0 usa CUDA.
    device = "cpu" if FAMILY == "2.1" else ("cuda" if torch.cuda.is_available() else "cpu")
    return [
        torch.Generator(device=device).manual_seed(seed + index)
        for index in range(count)
    ]


def _publish_image(image: Image.Image) -> dict:
    published: dict = {}
    raw: bytes

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        destination = OUTPUT_DIR / f"{uuid.uuid4().hex}.png"
        image.save(destination, format="PNG")
        raw = destination.read_bytes()
        published["path"] = str(destination)
        published["size_bytes"] = len(raw)
    except OSError as exc:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        raw = buffer.getvalue()
        published["path_error"] = f"{type(exc).__name__}: {exc}"
        published["size_bytes"] = len(raw)

    flag = os.getenv("RETURN_BASE64", "auto").strip().lower()
    include = flag == "1" or (flag not in {"0", "false", "no"} and len(raw) <= 8 * 1024 * 1024)
    if include:
        published["base64"] = base64.b64encode(raw).decode("ascii")

    return published


def _error(message: str, **extra) -> dict:
    return {"status": "error", "message": message, "service_version": SERVICE_VERSION, **extra}


def _health() -> dict:
    resolved = {}
    kinds = ["text2image"] if FAMILY == "2.1" else ["text2image", "edit"]
    for kind in kinds:
        try:
            resolved[kind] = resolve_model(kind)
        except Exception as exc:  # noqa: BLE001 - health nunca levanta exceção
            resolved[kind] = f"indisponivel: {exc}"

    return {
        "status": "ok",
        "service_version": SERVICE_VERSION,
        "family": FAMILY,
        "model": QWEN_MODEL,
        "gpu": _gpu_info(),
        "versions": _versions(),
        "model_paths": resolved,
        "quantization": QUANTIZATION,
        "offload": OFFLOAD,
        "torch_compile": TORCH_COMPILE,
        "allow_download": ALLOW_DOWNLOAD,
        "loaded_pipelines": list(_PIPELINES),
        "modes": sorted(MODES_21 if FAMILY == "2.1" else MODES_20),
        "enabled_modes": sorted(ALLOWED_MODES) if ALLOWED_MODES else None,
    }


# ---------------------------------------------------------------------------
# Geração
# ---------------------------------------------------------------------------

def _call_pipeline_21(pipe, data, prompt, negative_prompt, cfg, count, seed, sigmas):
    refs = [_load_image(ref) for ref in _images_from(data)]
    if len(refs) > 3:
        raise ValueError("edicao aceita no maximo 3 imagens de referencia")

    image = refs[0] if len(refs) == 1 else refs or None
    width, height = _resolve_size(data, refs[-1] if refs else None)

    call = dict(
        prompt=prompt,
        image=image,
        true_cfg_scale=cfg,
        num_images_per_prompt=count,
        generator=_generators(seed, count),
        output_resolution=_snap(data.get("output_resolution") or RESOLUTION_21, low=256, high=3072),
        use_kv_cache=bool(data.get("use_kv_cache", True)),
    )
    if cfg > 1.0:
        call["negative_prompt"] = negative_prompt
    if width and height:
        call.update(width=width, height=height)
    if sigmas:
        call["sigmas"] = sigmas

    return pipe(**call).images


def _call_pipeline_20(pipe, mode, data, prompt, negative_prompt, cfg, count, seed, steps, strength):
    reference = None
    mask = None

    if mode in {"img2img", "inpaint"}:
        refs = _images_from(data)
        if not refs:
            raise ValueError(f"modo {mode} exige 'image' (URL/data URI/base64)")
        reference = _load_image(refs[0])
    if mode == "inpaint":
        if data.get("mask") is None:
            raise ValueError("modo inpaint exige 'mask'")
        mask = _load_mask(data["mask"])

    width, height = _resolve_size(data, reference)

    call = dict(
        prompt=prompt,
        negative_prompt=negative_prompt,
        true_cfg_scale=cfg,
        num_inference_steps=steps,
        num_images_per_prompt=count,
        generator=_generators(seed, count),
    )
    if mode == "text2image":
        call.update(width=width, height=height)
    elif mode == "img2img":
        call.update(image=reference, width=width, height=height, strength=strength)
    elif mode == "inpaint":
        call.update(image=reference, mask_image=mask, width=width, height=height, strength=strength)
    else:  # edit
        refs = _images_from(data)
        if not refs:
            raise ValueError("modo edit exige 'image' ou 'images'")
        if len(refs) > 3:
            raise ValueError("modo edit aceita no maximo 3 imagens de referencia")
        images = [_load_image(ref) for ref in refs]
        call = dict(
            image=images if len(images) > 1 else images[0],
            prompt=prompt,
            negative_prompt=negative_prompt,
            true_cfg_scale=cfg,
            num_inference_steps=steps,
            num_images_per_prompt=count,
            generator=_generators(seed, count),
        )
        if data.get("aspect_ratio") or (data.get("width") and data.get("height")):
            w, h = _resolve_size(data, images[0])
            call.update(width=w, height=h)

    return pipe(**call).images


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

def handler(job):
    data = job.get("input") if isinstance(job, dict) else None
    if not isinstance(data, dict):
        return _error("job invalido: esperado {'input': {...}}")

    if data.get("health"):
        return _health()

    try:
        mode = _normalize_mode(data)
    except ValueError as exc:
        return _error(str(exc))

    if data.get("warmup"):
        try:
            _, loaded = get_pipeline(mode)
        except FileNotFoundError as exc:
            return _error(str(exc))
        except Exception:
            return _error("falha no warmup:\n" + traceback.format_exc()[-4000:])
        return {
            "status": "success",
            "service_version": SERVICE_VERSION,
            "family": FAMILY,
            "mode": mode,
            "warmup": True,
            "model_loaded_this_job": loaded,
            "gpu": _gpu_info(),
        }

    prompt = data.get("prompt")
    if not prompt or not isinstance(prompt, str):
        return _error("prompt is required")

    sigmas = data.get("sigmas")
    if sigmas is not None:
        try:
            sigmas = [float(s) for s in sigmas]
        except (TypeError, ValueError):
            return _error("sigmas deve ser uma lista de floats")

    try:
        negative_prompt = data.get("negative_prompt", DEFAULT_NEGATIVE)
        cfg_default = 1.0 if FAMILY == "2.1" else 4.0
        steps_default = 8 if FAMILY == "2.1" else 50
        cfg = _parse_float(data, "true_cfg_scale", cfg_default, 0.0, 20.0)
        steps = _parse_int(data, "num_inference_steps", steps_default, 1, 100)
        count = _parse_int(data, "num_images_per_prompt", 1, 1, 4)
        seed = _seed(data)
        strength = _parse_float(data, "strength", 0.6, 0.01, 1.0)
    except (TypeError, ValueError) as exc:
        return _error(f"parametro invalido: {exc}")

    loaded_now = False
    try:
        pipe, loaded_now = get_pipeline(mode)
    except FileNotFoundError as exc:
        return _error(str(exc))
    except Exception:
        return _error("falha ao carregar o pipeline:\n" + traceback.format_exc()[-4000:])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    try:
        with _INFER_LOCK, torch.inference_mode():
            if FAMILY == "2.1":
                images = _call_pipeline_21(
                    pipe, data, prompt, negative_prompt, cfg, count, seed, sigmas
                )
            else:
                images = _call_pipeline_20(
                    pipe, mode, data, prompt, negative_prompt, cfg, count, seed, steps, strength
                )
    except ValueError as exc:
        return _error(str(exc))
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _error(
            "CUDA OOM: reduza width/height/resolution, use QWEN_QUANTIZATION=int8 "
            "ou QWEN_OFFLOAD=sequential"
        )
    except Exception:
        return _error(traceback.format_exc()[-4000:])

    generation_seconds = round(time.perf_counter() - started, 2)

    if FAMILY == "2.1":
        config = getattr(pipe, "config", None) or {}
        sample_sigmas = config.get("sample_sigmas") if hasattr(config, "get") else None
        effective_steps = len(sigmas) if sigmas else len(sample_sigmas or []) or steps
    else:
        effective_steps = steps

    # Tamanho real da saída (o pipeline pode recalcular com base na referência).
    width, height = (images[0].width, images[0].height) if images else (None, None)

    published = []
    for index, image in enumerate(images):
        entry = {"index": index, "width": image.width, "height": image.height}
        entry.update(_publish_image(image))
        published.append(entry)

    payload = {
        "status": "success",
        "service_version": SERVICE_VERSION,
        "family": FAMILY,
        "mode": mode,
        "model": str(pipe.config["_name_or_path"]) if hasattr(pipe, "config") else None,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "num_inference_steps": effective_steps,
        "true_cfg_scale": cfg,
        "seed": seed,
        "strength": strength if mode in {"img2img", "inpaint"} else None,
        "quantization": QUANTIZATION,
        "offload": OFFLOAD,
        "torch_compile": TORCH_COMPILE,
        "model_loaded_this_job": loaded_now,
        "generation_seconds": generation_seconds,
        "gpu": _gpu_info(),
        "gpu_peak_allocated_gb": (
            round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            if torch.cuda.is_available()
            else None
        ),
        "images": published,
    }

    if len(published) == 1:
        payload["image_base64"] = published[0].get("base64")
        payload["image_path"] = published[0].get("path")

    return payload


if __name__ == "__main__":
    log.info("%s iniciado family=%s gpu=%s", SERVICE_VERSION, FAMILY, _gpu_info())
    runpod.serverless.start({"handler": handler})
