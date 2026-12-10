# Qwen-Image — endpoint serverless no RunPod

Endpoint para RunPod Serverless no mesmo padrão do [LTX-2](../LTX-2): um
`handler.py` que carrega o modelo uma vez por worker, reaproveita entre jobs e
publica o resultado no network volume.

**Modelo padrão: `Qwen/Qwen-Image-2.1-Turbo`** — 7B, 30 GB, 8 passos, um único
pipeline para texto→imagem **e** edição.

## Tamanhos (números reais dos repos)

| Modelo | transformer | text encoder | VAE | Total |
| ------ | ----------: | -----------: | --: | ----: |
| **Qwen-Image-2.1-Turbo (7B)** | 13,25 GB | 16,33 GB | 0,63 GB | **30,3 GB** |
| Qwen-Image (20B) | 38,05 GB | 15,45 GB | 0,24 GB | 53,7 GB |
| Qwen-Image-Edit-2509 (20B) | 38,05 GB | 15,45 GB | 0,24 GB | 53,8 GB |

Comparação com o projeto anterior (Qwen-Image 20B + Edit): **107,5 GB → 30,3 GB**.

| Configuração | Disco | VRAM |
| ------------ | ----: | ---: |
| **2.1-Turbo bf16 (padrão)** | **30 GB** | ~33 GB → cabe em 48 GB **sem offload** |
| 2.1-Turbo + `QWEN_QUANTIZATION=int8` | ~24 GB | ~24 GB (roda em 24–48 GB) |
| 2.0 texto+edição (legado) | 107 GB | ~40 GB com offload |

### Sobre o repo `abenzerps/Qwen-Image-2.1-Turbo-Quantized`

Ele **não é um checkpoint diffusers**: é um pacote de quantizações para
**ComfyUI** (tags `comfyui-gguf`, `mlx`). Conteúdo relevante:

| Arquivo | Tamanho | Carregável aqui? |
| ------- | ------: | ---------------- |
| `qwen-image-2.1-turbo-Q8_0.gguf` | 7,16 GB | só via ComfyUI-GGUF |
| `qwen-image-2.1-turbo-Q4_K_M.gguf` | 4,12 GB | só via ComfyUI-GGUF |
| `qwen-image-2.1-turbo-fp8.safetensors` | 6,64 GB | tensores com nomes do diffusers, mas layout **fp8 escalado** (`scale_weight`) do ComfyUI |
| `qwen-image-2.1-turbo-int8_convrot.safetensors` | 6,76 GB | formato `convrot` do ComfyUI |
| `text_encoders/qwen3vl_8b_int8_convrot.safetensors` | 8,71 GB | formato `convrot` do ComfyUI |
| `vae/qwen_image_2.1_vae_bf16.safetensors` | 0,63 GB | — |

Ou seja: o mínimo dele (~16,5 GB = Q8 + text encoder int8 + VAE) exige rodar
**ComfyUI**, não o `from_pretrained` do diffusers. E o ganho sobre o caminho
oficial é pequeno:

- usar o 2.1-Turbo oficial **já** corta 107 GB → **30 GB**;
- `QWEN_QUANTIZATION=int8` corta o transformer em tempo de carga (13,25 → ~7 GB)
  sem precisar desses arquivos, resultando em **~24 GB** — praticamente o mesmo
  que o pacote Q8 (23,8 GB com o text encoder bf16).

Se você quiser mesmo os ~13 GB do Q4_K_M, o caminho é um endpoint **ComfyUI**
(projeto separado). Para este handler, a rota recomendada é 2.1-Turbo oficial.

## Modos

`QWEN_MODEL=2.1-turbo` (default) — um pipeline, dois modos:

| `mode` | Uso |
| ------ | --- |
| `text2image` | texto → imagem |
| `edit` | 1 a 3 imagens de referência + prompt |

`QWEN_MODEL=2.0` (legado, 20B):

| `mode` | Pipeline |
| ------ | -------- |
| `text2image` | `QwenImagePipeline` |
| `img2img` | `QwenImageImg2ImgPipeline` |
| `inpaint` | `QwenImageInpaintPipeline` |
| `edit` | `QwenImageEditPlusPipeline` |

## Estrutura

```
handler.py                  endpoint (família 2.1 e 2.0, health, warmup)
Dockerfile                  pesos embutidos em /workspace/models (~42 GB)
Dockerfile.volume           variante slim p/ network volume (~12 GB)
requirements.txt            diffusers 0.43, transformers 5.27, runpod 2.4
scripts/download_models.py  baixa os pesos (build da imagem ou volume)
scripts/generate.py         cliente: chama o endpoint e salva o PNG local
examples/*.json             payloads prontos
tests/test_handler.py       18 testes offline (torch CPU, sem pesos)
.github/workflows/docker.yml build + push para o GHCR na main
```

## Passo 1 — nada a preparar (pesos na imagem)

Igual ao LTX-2, mas com os pesos no **disco do container**. O `Dockerfile` da
raiz baixa o `Qwen-Image-2.1-Turbo` durante o build para
`/workspace/models/Qwen-Image-2.1-Turbo` (`MODEL_ROOT=/workspace/models`).
**Não usa network volume.**

- A camada dos modelos vem **antes** do `COPY . .`: mudar `handler.py` não baixa
  os 30 GB de novo.
- Imagem final ~42 GB (limite do RunPod: 80 GB) → **container disk 60 GB**.
- O build precisa caber em **30 min**. Se estourar, use `Dockerfile.volume`
  (seção *Alternativa*) ou uma imagem própria num registry.

Layout dentro da imagem:

```
/workspace/models/Qwen-Image-2.1-Turbo/model_index.json
```

O handler também aceita `/models`, `/runpod-volume/models`, o cache do Hugging
Face e `QWEN21_DIR` (ou `QWEN_TEXT_DIR` / `QWEN_EDIT_DIR` no 2.0).

## Passo 2 — deploy pelo GitHub (recomendado)

O RunPod constrói a imagem a partir do `Dockerfile` do repositório e a guarda no
registry dele. Não precisa de GHCR nem de credencial de registry.

1. **Autorize o RunPod no GitHub**: console do RunPod → *Settings → Connections
   → GitHub → Connect* → escolha `wilbertsan/Qwen-Image`.
2. **Serverless → New Endpoint → Import Git Repository** → selecione o repo.
3. **Branch**: `main` · **Dockerfile Path**: `Dockerfile` → *Next*.
4. Preencha as configurações da seção abaixo e clique em **Deploy Endpoint**.
5. Acompanhe em **Builds** (Pending → Building → Uploading → Testing → Completed).

Limites do builder do RunPod:

| Limite | Valor | Impacto aqui |
| ------ | ----- | ------------ |
| Docker build | **30 min** | base + pip + 30 GB de pesos (~15 min estimado) |
| Build total | 160 min | — |
| Tamanho da imagem | 80 GB | a imagem tem ~42 GB com os pesos |
| Imagem base privada | não suportada | a nossa (`pytorch/pytorch`) é pública |
| GPU durante o build | não suportada | não precisamos |

> **Atualizações exigem release**: um `git push` não atualiza o endpoint. Crie
> uma *Release* no GitHub (tag `v1`, `v2`...) para o RunPod reconstruir. Também
> é possível reverter para um build anterior na aba **Builds**.

### Alternativa — network volume (imagem slim)

Se o build de 30 GB não couber no limite, use `Dockerfile.volume` e um network
volume:

1. Crie um volume de **50 GB** no mesmo datacenter da GPU.
2. Suba um pod temporário com o volume em `/runpod-volume` e rode
   `python scripts/download_models.py --which turbo`.
3. No import do GitHub, use **Dockerfile Path**: `Dockerfile.volume`.
4. Adicione o volume ao endpoint e suba o container disk para 50 GB.

### Alternativa — imagem própria

```bash
make build    # docker build -t ghcr.io/wilbertsan/qwen-image:main .
make push
```

Aí o template usa a imagem `ghcr.io/wilbertsan/qwen-image:main`; para pacote
privado, registre a credencial em *Settings → Container Registry Auth*.

## Passo 3 — configuração do endpoint

Variáveis de ambiente:

| Variável | Valor | Para quê |
| -------- | ----- | -------- |
| `QWEN_MODEL` | `2.1-turbo` | família do modelo |
| `QWEN_QUANTIZATION` | `none` (ou `int8` em 24 GB) | menos VRAM |
| `QWEN_OFFLOAD` | *(vazio)* → `none` no 2.1 | mantém tudo na GPU |
| `QWEN_TORCH_COMPILE` | `0` (ou `1` após validar) | +velocidade |
| `QWEN_ALLOW_DOWNLOAD` | `0` | falha rápido se faltar modelo |
| `QWEN_MAX_CACHED` | `1` | pipelines vivos no worker |

> Com 2.1 não há offload por padrão: 33 GB cabem em 48 GB. Em GPU de 24 GB use
> `QWEN_QUANTIZATION=int8` e `QWEN_OFFLOAD=cpu`.

Configurações no **New Endpoint**:

| Campo | Valor |
| ----- | ----- |
| Endpoint type | **Queue** |
| GPU | **A40 48 GB** ou **L40S 48 GB** |
| Container disk | `60 GB` (imagem ~42 GB + folga) |
| Network volume | **nenhum** |
| Min / Max workers | `0 / 2` |
| Idle timeout | `5 s` |
| Execution timeout | `900 s` |
| FlashBoot | ligado |

Aqueça o worker depois de criar:

```bash
curl -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/runsync" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": {"prompt": "warmup", "warmup": true}}'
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

Assíncrono:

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
  "family": "2.1",
  "mode": "text2image",
  "width": 1024, "height": 1024,
  "num_inference_steps": 8,
  "generation_seconds": 11.4,
  "images": [{"index": 0, "base64": "iVBOR...", "path": "/runpod-volume/outputs/x.png"}],
  "image_base64": "iVBOR...",
  "image_path": "/runpod-volume/outputs/x.png"
}
```

## Cliente Python (gerar e salvar a imagem)

O RunPod **não devolve arquivo**: o handler publica a imagem em base64 no
`output`. O `image_path` é do disco do worker (`/workspace/outputs/...`) e não é
acessível por fora. O cliente `scripts/generate.py` já faz tudo:

```bash
export RUNPOD_API_KEY=...
python scripts/generate.py "a red apple on a wooden table" -o ./outputs
python scripts/generate.py "turn it into a watercolor" --image foto.jpg --aspect-ratio 4:3
python scripts/generate.py "cyberpunk city" --num-images 2 --seed -1
```

Saída: `outputs/qwen-20261210-193000-s42.png` (ou `-0`, `-1` para várias) e um
resumo com tamanho, passos, seed e tempos.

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

> O `/runsync` espera só ~100 s; se o job continuar, ele responde `IN_QUEUE` com
> o `id`. Nesse caso faça polling em `GET /v2/<ENDPOINT_ID>/status/<id>` até
> `COMPLETED` — é o que o `generate.py` faz. Use `/run` para jobs longos.

## Parâmetros

| Campo | Tipo | Default (2.1) | Observação |
| ----- | ---- | ------------- | ---------- |
| `mode` | str | `auto` | `text2image`, `edit`; `auto` usa `edit` se vier imagem |
| `prompt` | str | — | obrigatório |
| `resolution` | int | 1024 | lado menor da imagem (2.1) |
| `aspect_ratio` | str | — | `1:1`, `16:9`, `9:16`, `4:3`, `3:4`, `3:2`, `2:3` |
| `width` / `height` | int | — | sobrescreve o preset (múltiplos de 16) |
| `output_resolution` | int | 1024 | resolução base da edição |
| `true_cfg_scale` | float | **1.0** | no 2.1 o padrão é sem CFG |
| `num_inference_steps` | int | **8** | no 2.1 o cronograma salvo manda; use `sigmas` para trocar |
| `sigmas` | list | — | cronograma customizado (avançado) |
| `use_kv_cache` | bool | true | cache de contexto do 2.1 |
| `seed` | int | 42 | `-1` = aleatório |
| `num_images_per_prompt` | int | 1 | 1–4 |
| `image` / `images` | str/list | — | URL, data URI ou base64 (1–3) |
| `warmup` / `health` | bool | false | sem inferência |

> `test_input.json` na raiz é um `health` de propósito: o RunPod usa esse arquivo
> no teste automático do build, que roda sem GPU e sem o volume. Para gerar de
> verdade use `examples/text2image.json`.

No 2.0 continuam valendo `num_inference_steps` (50), `true_cfg_scale` (4.0),
`strength` e `mask` para `img2img`/`inpaint`.

## Ajustes de memória

```bash
QWEN_QUANTIZATION=int8    # transformer 13 GB -> ~7 GB (qualquer GPU)
QWEN_QUANTIZATION=fp8     # idem, exige sm_89+ (L40S/4090/H100); A40 é sm_86
QWEN_OFFLOAD=cpu          # 33 GB -> ~17 GB de pico, mais lento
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
| `Modelo do Qwen-Image (...) nao encontrado` | `python scripts/download_models.py --which turbo` |
| `mode 'img2img' nao existe no Qwen-Image 2.1` | use `mode: edit` ou `QWEN_MODEL=2.0` |
| `CUDA OOM` | `QWEN_QUANTIZATION=int8`, `QWEN_OFFLOAD=cpu` ou `resolution: 768` |
| erro no `fp8` na A40 | A40 é sm_86; use `int8` |
| primeiro job lento | carrega 30 GB do volume; use `warmup` |
| resposta grande | `RETURN_BASE64=0` e leia `/runpod-volume/outputs` |
| `401/403` no GHCR | registre a credencial do registry no RunPod |

## Licença

O `Qwen-Image-2.1-Turbo` usa a **Qwen Research License** (não Apache 2.0).
Para uso comercial, confira os termos no repo do modelo. O Qwen-Image 2.0 é
Apache 2.0.

## Segurança

- Nunca versione `RUNPOD_API_KEY`, `HF_TOKEN` ou `.env` (cobertos pelo `.gitignore`).
- Pesos ficam no volume, não na imagem Docker.
