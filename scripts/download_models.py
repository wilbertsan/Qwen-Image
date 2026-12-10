#!/usr/bin/env python3
"""Baixa os modelos do Qwen-Image para o network volume do RunPod.

    python scripts/download_models.py --which turbo   # 2.1-Turbo (30 GB) — default
    python scripts/download_models.py --which all     # 2.1 + 2.0 texto + edição (138 GB)

O layout final é o de um repo diffusers, pronto para o handler:

    /runpod-volume/models/Qwen-Image-2.1-Turbo/model_index.json
    /runpod-volume/models/Qwen-Image/model_index.json
    /runpod-volume/models/Qwen-Image-Edit-2509/model_index.json
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPOS = {
    "turbo": "Qwen/Qwen-Image-2.1-Turbo",   # ~30 GB, 7B
    "text": "Qwen/Qwen-Image",              # ~54 GB, 20B
    "edit": "Qwen/Qwen-Image-Edit-2509",    # ~54 GB, 20B
}

SIZES = {"turbo": 31, "text": 54, "edit": 54}

IGNORE = ["*.md", "*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp", ".gitattributes"]


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024**3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=os.getenv("MODEL_ROOT", "/runpod-volume/models"),
        help="diretório de destino (default: MODEL_ROOT ou /runpod-volume/models)",
    )
    parser.add_argument(
        "--which",
        choices=["turbo", "text", "edit", "all"],
        default="turbo",
        help="quais modelos baixar (default: turbo)",
    )
    parser.add_argument("--token", default=os.getenv("HF_TOKEN"), help="token do Hugging Face")
    parser.add_argument("--workers", type=int, default=8, help="downloads paralelos")
    args = parser.parse_args()

    root = Path(args.root)
    keys = list(REPOS) if args.which == "all" else [args.which]
    needed = sum(SIZES[k] for k in keys)

    root.mkdir(parents=True, exist_ok=True)
    available = free_gb(root)
    print(f"destino: {root}  (livre: {available:.1f} GB, necessario: ~{needed} GB)")
    if available < needed:
        print("AVISO: espaço pode ser insuficiente", file=sys.stderr)

    for key in keys:
        repo_id = REPOS[key]
        dest = root / repo_id.rsplit("/", 1)[-1]
        if (dest / "model_index.json").is_file():
            print(f"[{key}] já existe em {dest}, pulando")
            continue

        print(f"[{key}] baixando {repo_id} -> {dest}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(dest),
            token=args.token,
            max_workers=args.workers,
            ignore_patterns=IGNORE,
        )
        print(f"[{key}] concluído")

    print("modelos prontos:")
    for key in keys:
        dest = root / REPOS[key].rsplit("/", 1)[-1]
        if dest.is_dir():
            size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) / 1024**3
            print(f"  {dest}  ({size:.1f} GB)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
