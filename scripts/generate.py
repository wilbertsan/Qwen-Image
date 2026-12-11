#!/usr/bin/env python3
"""Cliente do endpoint Qwen-Image no RunPod: gera e salva a imagem localmente.

Uso:
    export RUNPOD_API_KEY=...
    python scripts/generate.py "a red apple on a wooden table" -o ./outputs

    # edição com imagem local (vai como data URI)
    python scripts/generate.py "turn it into a watercolor" --image foto.jpg

    # várias imagens / outro endpoint
    python scripts/generate.py "cyberpunk city" --num-images 2 --endpoint ikwdodyyj8wgta

O RunPod devolve a imagem em base64 no campo `output`; este script decodifica e
grava o PNG no seu computador. O `image_path` do retorno é do worker e não é
acessível por fora.

Requer: pip install requests
"""

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

DEFAULT_ENDPOINT = os.getenv("RUNPOD_ENDPOINT_ID", "ikwdodyyj8wgta")
BASE_URL = "https://api.runpod.ai/v2/{endpoint}"

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}


def _headers(api_key: str) -> dict:
    return {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}


def build_payload(args) -> dict:
    payload = {
        "prompt": args.prompt,
        "seed": args.seed,
        "num_images_per_prompt": args.num_images,
    }
    # Só envia o que foi pedido: o servidor aplica o default da família.
    for key, value in (
        ("resolution", args.resolution),
        ("true_cfg_scale", args.cfg),
        ("num_inference_steps", args.steps),
        ("aspect_ratio", args.aspect_ratio),
        ("negative_prompt", args.negative_prompt),
    ):
        if value is not None:
            payload[key] = value

    if args.image:
        refs = [_image_to_data_uri(path) for path in args.image]
        payload["images"] = refs
        payload["mode"] = "edit"
    return {"input": payload}


def _image_to_data_uri(path: str) -> str:
    file = Path(path)
    if not file.is_file():
        raise SystemExit(f"imagem nao encontrada: {path}")
    mime = mimetypes.guess_type(file.name)[0] or "image/png"
    encoded = base64.b64encode(file.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _request(method: str, url: str, api_key: str, **kwargs) -> dict:
    response = requests.request(method, url, headers=_headers(api_key), timeout=60, **kwargs)
    if response.status_code == 401:
        raise SystemExit("401: RUNPOD_API_KEY invalida")
    if response.status_code == 404:
        raise SystemExit(f"404: endpoint nao encontrado ({url})")
    response.raise_for_status()
    return response.json()


def submit(base_url: str, api_key: str, payload: dict, mode: str) -> dict:
    """runsync tenta esperar; se o RunPod devolver IN_QUEUE, seguimos no polling."""
    if mode == "async":
        return _request("POST", f"{base_url}/run", api_key, json=payload)
    return _request("POST", f"{base_url}/runsync", api_key, json=payload)


def wait(base_url: str, api_key: str, job: dict, timeout: float, interval: float = 2.0) -> dict:
    deadline = time.time() + timeout
    while job.get("status") not in TERMINAL:
        if time.time() > deadline:
            raise SystemExit(f"timeout de {timeout:.0f}s; job {job.get('id')} ainda {job.get('status')}")
        time.sleep(interval)
        job = _request("GET", f"{base_url}/status/{job['id']}", api_key)
    return job


def save_images(output: dict, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    entries = output.get("images") or []
    if not entries and output.get("image_base64"):
        entries = [{"index": 0, "base64": output["image_base64"]}]

    for i, entry in enumerate(entries):
        encoded = entry.get("base64")
        if not encoded:
            print(
                f"  imagem {i}: sem base64 (RETURN_BASE64=0?); caminho no worker: "
                f"{entry.get('path') or output.get('image_path')}",
                file=sys.stderr,
            )
            continue
        suffix = "" if len(entries) == 1 else f"-{i}"
        path = out_dir / f"{stem}{suffix}.png"
        path.write_bytes(base64.b64decode(encoded))
        saved.append(path)

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Gera imagens no endpoint Qwen-Image do RunPod.")
    parser.add_argument("prompt", help="texto do prompt")
    parser.add_argument("-o", "--out", default="outputs", help="pasta de saída (default: outputs)")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="endpoint id")
    parser.add_argument("--api-key", default=os.getenv("RUNPOD_API_KEY"), help="default: $RUNPOD_API_KEY")
    parser.add_argument("--resolution", type=int, default=None, help="lado menor (só família 2.1)")
    parser.add_argument("--aspect-ratio", default=None, help="1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3")
    parser.add_argument("--steps", type=int, default=None, help="default do servidor: 50 (2.0) / 8 (2.1)")
    parser.add_argument("--num-images", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42, help="-1 para aleatório")
    parser.add_argument("--cfg", type=float, default=None, help="default do servidor: 4.0 (2.0) / 1.0 (2.1)")
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--image", action="append", help="referência para edição (repetível)")
    parser.add_argument("--mode", choices=["sync", "async"], default="sync")
    parser.add_argument("--timeout", type=float, default=600, help="segundos no total")
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("defina RUNPOD_API_KEY ou passe --api-key")

    base_url = BASE_URL.format(endpoint=args.endpoint)
    payload = build_payload(args)

    started = time.time()
    job = submit(base_url, args.api_key, payload, args.mode)
    job = wait(base_url, args.api_key, job, args.timeout)

    if job.get("status") != "COMPLETED":
        print(json.dumps(job, indent=2, ensure_ascii=False)[:2000], file=sys.stderr)
        raise SystemExit(f"job {job.get('status')}")

    output = job.get("output") or {}
    if output.get("status") == "error":
        raise SystemExit(f"erro do worker: {output.get('message')}")

    seed = output.get("seed", args.seed)
    stem = f"qwen-{datetime.now():%Y%m%d-%H%M%S}-s{seed}"
    saved = save_images(output, Path(args.out), stem)

    elapsed = time.time() - started
    print(
        f"{len(saved)} imagem(ns) em {args.out} | "
        f"{output.get('width')}x{output.get('height')} | "
        f"{output.get('num_inference_steps')} steps | seed {seed} | "
        f"worker {output.get('generation_seconds')}s | total {elapsed:.1f}s"
    )
    for path in saved:
        print(f"  {path}  ({path.stat().st_size / 1024:.0f} KB)")

    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
