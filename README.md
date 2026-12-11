# Qwen-Image — endpoint serverless no RunPod

Endpoint para RunPod Serverless no mesmo padrão do [LTX-2](../LTX-2): um
`handler.py` que carrega o modelo uma vez por worker, reaproveita entre jobs e
publica o resultado no disco do container (ou network volume).

**Modelo padrão: `Qwen/Qwen-Image` (20B, Apache 2.0)** — texto→imagem, com
`img2img` e `inpaint` usando os mesmos pesos. **Edição não está incluída**: o
`Qwen-Image-Edit-2509` é outro repo de 53,8 GB e não cabe junto no limite de
80 GB da imagem.

## Tamanhos (números reais dos repos)

| Modelo | transformer | text encoder | VAE | Total |
| ------ | ----------: | -----------: | --: | ----: |
| **Qwen-Image 20B (padrão)** | 38,05 GB | 15,45 GB | 0,24 GB | **53,7 GB** |
| Qwen-Image-Edit-2509 (edição) | 38,05 GB | 15,45 GB | 0,24 GB | 53,8 GB |
| Qwen-Image-2.1-Turbo (7B) | 13,25 GB | 16,33 GB | 0,63 GB | 30,3 GB |

| Configuração | Disco | VRAM |
| ------------ | ----: | ---: |
| **20B bf16 + `QWEN_OFFLOAD=cpu` (padrão)** | **53,7 GB** | ~40 GB → cabe em 48 GB |
| 20B bf16 tudo residente | 53,7 GB | ~54 GB → só 80 GB |
| 20B + `QWEN_QUANTIZATION=int8` | ~34 GB | ~35 GB |
| 2.1-Turbo bf16 (opcional) | 30,3 GB | ~33 GB, sem offload |

A imagem padrão tem ~66 GB (base ~12 GB + 53,7 GB de pesos), dentro do limite de
80 GB do RunPod → **container disk 80 GB**.

## Modos

`QWEN_MODEL=2.0` (padrão) — todos usam `Qwen/Qwen-Image`:

| `mode` | Pipeline | Disponível |
| ------ | -------- | ---------- |
| `text2image` | `QwenImagePipeline` | ✅ |
| `img2img` | `QwenImageImg2ImgPipeline` | ✅ |
| `inpaint` | `QwenImageInpaintPipeline` | ✅ (exige `mask`) |
| `edit` | `QwenImageEditPlusPipeline` | ❌ precisa do repo Edit-2509 |

`QWEN_ALLOWED_MODES=text2image,img2img,inpaint` já vem definido no Dockerfile:
se alguém pedir `edit`, o handler responde com erro claro em vez de tentar
baixar um modelo que não existe.

`QWEN_MODEL=2.1-turbo` (opcional) usa `Qwen/Qwen-Image-2.1-Turbo` (7B, 8 passos)
com `text2image` e `edit` no mesmo pipeline — mas aí os pesos são outros; use a
variante com volume/cache descrita abaixo.

## Estrutura

```
handler.py                  endpoint (famílias 2.0 e 2.1, health, warmup)
Dockerfile                  pesos 20B embutidos em /workspace/models (~66 GB)
Dockerfile.volume           variante slim (~12 GB) p/ volume ou cached model
requirements.txt            diffusers 0.43, transformers 5.27, runpod 2.4
scripts/download_models.py  baixa os pesos (build da imagem ou volume)
scripts/generate.py         cliente: chama o endpoint e salva o PNG local
examples/*.json             payloads prontos
tests/test_handler.py       19 testes offline (torch CPU, sem pesos)
tests/test_client.py        8 testes do cliente
test_input.json             health check do teste de build do RunPod
.github/workflows/docker.yml build + push p/ GHCR (precisa escopo `workflow`)
```

## Passo 1 — nada a preparar (pesos na imagem)

O `Dockerfile` da raiz baixa o `Qwen/Qwen-Image` durante o build para
`/workspace/models/Qwen-Image` (`MODEL_ROOT=/workspace/models`).
**Não usa network volume.**

- A camada dos modelos vem **antes** do `COPY . .`: mudar o código não baixa os
  54 GB de novo.
- **Atenção ao tempo**: são 54 GB. O builder do RunPod tem **limite de 30 min**
  de `docker build`. Se estourar, use o *cached model* (recomendado, abaixo).

Layout dentro da imagem:

```
/workspace/models/Qwen-Image/model_index.json
```

O handler também aceita `/models`, `/runpod-volume/models`, o cache do Hugging
Face e `QWEN_TEXT_DIR` (2.0) / `QWEN21_DIR` (2.1).

## Passo 2 — deploy pelo GitHub

O RunPod constrói a imagem a partir do `Dockerfile` do repositório e a guarda no
registry dele.

1. **Autorize o RunPod no GitHub**: console do RunPod → *Settings → Connections
   → GitHub → Connect* → escolha `wilbertsan/Qwen-Image`.
2. **Serverless → New Endpoint → Import Git Repository** → selecione o repo.
3. **Branch**: `main` · **Dockerfile Path**: `Dockerfile` → *Next*.
4. Preencha as configurações da seção abaixo e clique em **Deploy Endpoint**.
5. Acompanhe em **Builds** (Pending → Building → Uploading → Testing → Completed).

Limites do builder:

| Limite | Valor | Impacto aqui |
| ------ | ----- | ------------ |
| Docker build | **30 min** | 54 GB de pesos — risco real |
| Build total | 160 min | — |
| Tamanho da imagem | 80 GB | ~66 GB |
| Imagem base privada | não suportada | a nossa é pública |
| GPU durante o build | não suportada | não precisamos |

> **Atualizações exigem release**: um `git push` não atualiza o endpoint. Crie
> uma *Release* no GitHub para o RunPod reconstruir.

### Recomendado: cached model (sem volume, build de 12 GB)

Como agora só há **um** modelo (o limite do cached model é 1 por endpoint), este
é o caminho mais rápido e barato — sem baixar 54 GB em cada build:

1. **Dockerfile Path**: `Dockerfile.volume` (imagem slim, ~12 GB).
2. No campo **Model** do endpoint: `Qwen/Qwen-Image`.
3. Sem network volume. Container disk `30 GB`.

O RunPod monta o snapshot em
`/runpod-volume/huggingface-cache/hub/models--Qwen--Qwen-Image/snapshots/<hash>/`,
que o handler já detecta.

### Alternativa — network volume (os dois modelos)

Para ter texto **e** edição num endpoint só, use um volume de **160 GB**:

1. Crie o volume no mesmo datacenter da GPU.
2. Num pod temporário com o volume em `/runpod-volume`, rode
   `python scripts/download_models.py --which all`.
3. Import com **Dockerfile Path**: `Dockerfile.volume` e `QWEN_MODEL=2.0`.
4. Adicione o volume ao endpoint.

## Passo 3 — configuração do endpoint

| Campo | Valor |
| ----- | ----- |
| Endpoint type | **Queue** |
| GPU | **A40 48 GB** ou **L40S 48 GB** |
| Container disk | `80 GB` (imagem padrão) ou `30 GB` (cached model) |
| Network volume | nenhum (padrão) |
| Min / Max workers | `0 / 2` |
| Idle timeout | `5 s` |
| Execution timeout | `900 s` |
| FlashBoot | ligado |

Variáveis de ambiente:

| Variável | Valor | Para quê |
| -------- | ----- | -------- |
| `QWEN_MODEL` | `2.0` | família (20B) |
| `QWEN_ALLOWED_MODES` | `text2image,img2img,inpaint` | sem edição |
| `QWEN_OFFLOAD` | *(vazio)* → `cpu` no 2.0 | 53,7 GB não cabe residente em 48 GB |
| `QWEN_QUANTIZATION` | `none` (ou `int8`) | menos VRAM |
| `QWEN_TORCH_COMPILE` | `0` (ou `1` após validar) | +velocidade |
| `QWEN_ALLOW_DOWNLOAD` | `0` | falha rápido se faltar modelo |
| `QWEN_MAX_CACHED` | `1` | pipelines vivos |

Aqueça o worker depois de criar:

```bash
curl -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/runsync" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": {"health": true}}'
```

## Como chamar

```bash
export RUNPOD_API_KEY=...   # nunca versione
export ENDPOINT_ID=...

curl -s -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/runsync" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d @examples/text2image.json | jq .
```

Assíncrono (recomendado — 50 passos):

```bash
id=$(curl -s -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d @examples/text2image.json | jq -r .id)

curl -s "https://api.runpod.ai/v2/$ENDPOINT_ID/status/$id" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" | jq .
```

Resposta (resumida):

```json
{
  "status": "success",
  "family": "2.0",
  "mode": "text2image",
  "width": 1664, "height": 928,
  "num_inference_steps": 50,
  "generation_seconds": 42.1,
  "images": [{"index": 0, "base64": "iVBOR...", "path": "/workspace/outputs/x.png"}],
  "image_base64": "iVBOR...",
  "image_path": "/workspace/outputs/x.png"
}
```

## Cliente Python (gerar e salvar a imagem)

O RunPod **não devolve arquivo**: a imagem vem em base64 no `output`. O
`image_path` é do disco do worker. Use o cliente incluído:

```bash
export RUNPOD_API_KEY=...
python scripts/generate.py "a red apple on a wooden table" -o ./outputs
python scripts/generate.py "cyberpunk city" --aspect-ratio 16:9 --num-images 2
```

Saída: `outputs/qwen-20261210-193000-s42.png` e resumo de tempo/tamanho.

O mínimo, sem o script:

```python
import base64, requests

r = requests.post(
    "https://api.runpod.ai/v2/<ENDPOINT_ID>/runsync",
    headers={"Authorization": "Bearer <API_KEY>", "Content-Type": "application/json"},
    json={"input": {"prompt": "a red apple on a wooden table"}},
    timeout=600,
).json()

if r["status"] == "COMPLETED":
    out = r["output"]
    open("imagem.png", "wb").write(base64.b64decode(out["image_base64"]))
```

> O `/runsync` espera ~100 s; se o job continuar, ele responde `IN_QUEUE` com o
> `id`. Faça polling em `GET /v2/<ENDPOINT_ID>/status/<id>` até `COMPLETED`.

## Parâmetros

| Campo | Tipo | Default (2.0) | Observação |
| ----- | ---- | ------------- | ---------- |
| `mode` | str | `auto` | `text2image`, `img2img`, `inpaint` |
| `prompt` | str | — | obrigatório |
| `negative_prompt` | str | `" "` | `" "` desliga o CFG |
| `aspect_ratio` | str | `1:1` | `1:1`, `16:9`, `9:16`, `4:3`, `3:4`, `3:2`, `2:3` |
| `width` / `height` | int | 1328 | múltiplos de 16 |
| `num_inference_steps` | int | **50** | 1–100 |
| `true_cfg_scale` | float | **4.0** | 0–20 |
| `seed` | int | 42 | `-1` = aleatório |
| `num_images_per_prompt` | int | 1 | 1–4 |
| `image` | str | — | `img2img` / `inpaint` |
| `mask` | str | — | `inpaint` |
| `strength` | float | 0.6 | `img2img` / `inpaint` |
| `warmup` / `health` | bool | false | sem inferência |

No `QWEN_MODEL=2.1-turbo` valem `resolution`, `sigmas`, `use_kv_cache`, 8 passos
e CFG 1.0 (ver `examples/edit-2.1.json`).

> `test_input.json` na raiz é um `health` de propósito: o RunPod usa esse arquivo
> no teste automático do build, que roda sem GPU e sem o volume.

## Ajustes de memória

```bash
QWEN_QUANTIZATION=int8    # transformer 38 GB -> ~19 GB (qualquer GPU)
QWEN_QUANTIZATION=fp8     # idem, exige sm_89+ (L40S/4090/H100); A40 é sm_86
QWEN_OFFLOAD=cpu          # padrão no 2.0: pico ~40 GB
QWEN_OFFLOAD=sequential   # pico ~22 GB, bem mais lento
QWEN_TORCH_COMPILE=1      # +velocidade, primeiro job mais lento
```

## Testes

Sem GPU e sem baixar pesos:

```bash
python -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install -r requirements.txt numpy pytest
.venv/bin/python -m pytest -q
```

## Solução de problemas

| Sintoma | Correção |
| ------- | -------- |
| `Modelo do Qwen-Image (...) nao encontrado` | `python scripts/download_models.py --which text` |
| `mode 'edit' desativado neste endpoint` | esperado: edição exige o repo Edit-2509 (volume) ou `QWEN_MODEL=2.1-turbo` |
| `CUDA OOM` | `QWEN_QUANTIZATION=int8`, `QWEN_OFFLOAD=sequential` ou `width/height` menores |
| erro no `fp8` na A40 | A40 é sm_86; use `int8` |
| build passa dos 30 min | use `Dockerfile.volume` + cached model `Qwen/Qwen-Image` |
| primeiro job lento | carrega 54 GB; use `health`/`warmup` antes |
| resposta grande | `RETURN_BASE64=0` e leia `/workspace/outputs` |
| `401/403` no GHCR | registre a credencial do registry no RunPod |

## Licença

`Qwen/Qwen-Image` é **Apache 2.0**. (O `Qwen-Image-2.1-Turbo`, se usado, tem a
Qwen Research License.)

## Segurança

- Nunca versione `RUNPOD_API_KEY`, `HF_TOKEN` ou `.env`.
- Pesos ficam no disco do container (ou volume), não no Git.
