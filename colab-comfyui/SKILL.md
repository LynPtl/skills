---
name: colab-comfyui
description: "Run ComfyUI on a Google Colab GPU session via the Colab CLI and generate images through ComfyUI's HTTP API (install, model download, API-format workflow, output download)."
---

# ComfyUI on Google Colab via Colab CLI

Run ComfyUI headless on a Colab GPU session and generate images through its HTTP API.

## 0. Check CLI + session

```bash
colab sessions
colab usage
colab new -s comfy --gpu T4     # READY in ~5s on Pro; default to T4
colab status -s comfy
```

- T4 = 15 GB VRAM (~12.7 GB RAM); handles SDXL and quantized DiT models (e.g. Krea 2 Turbo / MOSS Image via ComfyUI dynamic VRAM staging).
- `colab new --gpu L4` may return 503 or hang indefinitely at `Creating session...`; default to `--gpu T4`, or put a 20-30 s timeout on L4 creation before falling back to T4.
- Colab CLI sessions are **not preemptible**; they consume compute units while open. Always `colab stop -s <name>` when done **or** whenever blocked waiting on user action (e.g. login/approval) — reinstalling ComfyUI + HF weights takes only ~1-2 min.
- Sessions are ephemeral: stopping deletes ComfyUI + downloaded models.

## 1. Shell access pitfalls

`colab exec` can hang with `RuntimeError: Connection was lost` (seen on Windows 0.8.1) after the first call. Use **`colab ssh`** instead:

```bash
# Needs ~/.ssh/id_ed25519.pub (or id_ecdsa.pub). If only the private key exists:
ssh-keygen -y -f ~/.ssh/id_ed25519 > ~/.ssh/id_ed25519.pub

colab ssh -s comfy -- bash -lc 'nvidia-smi'
colab ssh -s comfy -- bash -lc '...'
```

- **Single SSH connection limit (HTTP 429)**: a runtime allows only one active `colab ssh` session at a time. Do not open a second SSH call while a watcher is connected; if a stale client blocks reconnection, use `colab ssh --force -s <name>`.
- **Always redirect stdin on detached jobs**: write `nohup ... </dev/null > /content/foo.log 2>&1 &`. Without `</dev/null`, `colab ssh` frequently hangs waiting on the background job.
- **Idle SSH timeout (~7 min)**: silent `sleep` loops over SSH get dropped by Colab's proxy (`Connection to colab-runtime closed by remote host` / `Broken pipe`) after ~7 minutes. Either print a periodic keepalive line every 10-30 s (e.g. `echo "tick $i | $(tail -n 1 /content/gen.log)"`) or detach completely and reconnect later.
- SSH startup can take 3-45 s; batch work into one uploaded script instead of many small SSH calls.
- Do NOT use `pgrep -f "python main.py"` inside an inline SSH command: the bash command line itself matches. Check the port instead: `ss -ltn | grep ':8188 '`.
- File transfer is fast for small scripts/outputs: `colab upload -s comfy local.py /content/local.py`, `colab download -s comfy /content/out.png local.png`.

## 2. Install ComfyUI & download models

Community reference: https://github.com/CodeyNotFound/comfyui-Easy-Colab (notebook `ComfyUI_Search_And_Run_Colab.ipynb`, steps 5-7).

```bash
colab ssh -s comfy -- bash -lc 'set -e; cd /content; \
  [ -d ComfyUI ] || git clone --depth 1 https://github.com/comfyanonymous/ComfyUI /content/ComfyUI; \
  mkdir -p /content/ComfyUI/models/{checkpoints,diffusion_models,text_encoders,vae,loras}; \
  nohup bash -lc "(command -v uv >/dev/null || pip install -q uv) && uv pip install --system -r /content/ComfyUI/requirements.txt && echo UV_PIP_DONE" </dev/null > /content/pip.log 2>&1 & \
  echo CLONE_AND_UV_PIP_STARTED'
```

- Colab already has torch/torchvision (2.14.1+cu130 / 0.29.1) and `uv` preinstalled; `uv pip install --system` installs ComfyUI's ~27 remaining deps in ~35 s (vs ~1-3 min with `pip`).
- **SDXL single checkpoints**: download to `/content/ComfyUI/models/checkpoints/`.
- **Modern split-weight DiT models (Krea 2, MOSS Image, Flux, Qwen)**:
  - Place files in `models/diffusion_models/`, `models/text_encoders/`, `models/vae/`, and `models/loras/`.
  - `Comfy-Org/*` Hugging Face repos already mirror this directory layout, so `hf_hub_download(repo_id="Comfy-Org/Krea-2", filename="diffusion_models/...", local_dir="/content/ComfyUI/models")` drops each file into the exact subdirectory.
  - **On T4 (Turing sm_75, no native FP8 tensor cores)**: prefer `int8_convrot` weights over `fp8_scaled` when available (native int8 tensorwise ops rather than emulated fp8).
  - Run HF and LoRA downloads in parallel (`concurrent.futures.ThreadPoolExecutor`) while `pip install` runs in the background.

## 3. Auth-gated Civitai models / LoRAs

- NSFW and restricted Civitai models return `307 /login?reason=download-auth` or `401` when fetched anonymously from Colab. Do not assume Hugging Face mirrors of Civitai creators are open — many are gated (`401 GatedRepoError`).
- **Fast datacenter download pattern** using bundled `scripts/resolve_civitai.py`:
  1. Pipe cookies (raw `Cookie` header via `--cookie-stdin`, or cookie JSON array/wrapper via `--cookie-json-stdin`) or set `--api-key-env CIVITAI_API_KEY` into `scripts/resolve_civitai.py -v <versionId> --manifest manifest.json`. It infers the `models/<subdir>/` path from Civitai's model type (override with `-v <id>:<subdir>`), records the official SHA256, and resolves short-lived signed R2/B2 `Location` URLs without printing secrets.
  2. Upload `manifest.json` to Colab (`run_comfy.py` downloads them in parallel with `curl -fsSL`, verifies SHA256, and immediately deletes `/content/manifest.json`); delete the local `manifest.json` right after uploading.

## 4. Bundled reusable scripts (`scripts/`) & API workflow

All scripts under `scripts/` are workflow- and host-agnostic (stdlib-only locally; no hardcoded recipes, models, node IDs, or machine paths):

| Script | Where it runs | Purpose |
|---|---|---|
| `scripts/run_comfy.py` | Colab | Reads optional `/content/manifest.json` (`hf` + `urls`) and one or more `--workflow` JSONs; downloads in parallel (`HF_XET_HIGH_PERFORMANCE=1`) + verifies SHA256 + deletes signed-URL manifest → waits for `uv`/`pip` → starts ComfyUI (or reuses running server) → runs all workflows sequentially → prints `FILE: <relpath>` lines once all finish (supports images, gifs, videos, audio). |
| `scripts/watch_gen.sh` | Colab | PID-file-tracked detached launcher + 10 s keepalive loop (`</dev/null`), safe for single-line `colab ssh` on Windows `.cmd`/`cmd.exe` (which truncates multiline args). |
| `scripts/png_workflow.py` | Local | Extracts API-format workflow JSON from any ComfyUI PNG `tEXt` chunk (or JSON); `--inspect`, `--seed`/`--random-seed`, `--prefix`, repeatable `--set NODE.KEY=VAL` and `--set-file NODE.KEY=PATH`. |
| `scripts/sweep.py` | Local | Expands any ComfyUI PNG or workflow JSON into a Cartesian parameter/seed grid (`wf_01..wf_NN.json` + `grid.json`) via repeatable `--sweep NODE.KEY=V1,V2,...` and `--seeds N` or `--seed-list S1,S2`. |
| `scripts/recipe.py` | Local | Saves, lists, inspects, builds, and archives reusable recipes and their outputs (`--recipes-dir` / `COMFY_RECIPES_DIR` paired with `--outputs-dir` / `COMFY_OUTPUTS_DIR`); enforces kebab-case naming, never stores signed URLs or cookies, and tracks per-recipe works (`list`, `works`, `archive`). |
| `scripts/resolve_civitai.py` | Local | Resolves Civitai `modelVersionId`s to `{dest, sha256, url}` entries in `manifest.json` using `--cookie-stdin`, `--cookie-json-stdin`, or `--api-key-env`. |
| `scripts/civitai_inspect.py` | Local | Best-effort Civitai image inspector (tRPC with public REST fallback): prints prompt, params, linked resources, SHA256, and early-access/Buzz gating flags; optionally exports a `sources.json` skeleton (`--out-sources`) and prompt text (`--out-prompt`). |

Example `manifest.json` (works for both single-checkpoint SDXL via `"subdir": "checkpoints"` and split-weight `Comfy-Org/*` repos with empty `subdir`):

```json
{
  "hf": [
    {"repo": "Comfy-Org/Krea-2", "filename": "diffusion_models/krea2_turbo_int8_convrot.safetensors"},
    {"repo": "Comfy-Org/Krea-2", "filename": "text_encoders/qwen3vl_4b_int8_convrot.safetensors"},
    {"repo": "Comfy-Org/Krea-2", "filename": "vae/qwen_image_vae.safetensors"}
  ],
  "urls": [
    {"dest": "loras/example.safetensors", "sha256": "...", "url": "https://..."}
  ]
}
```

Typical local prep examples (all paths/names parameterized, zero hardcoding):

```bash
# 1. Inspect a Civitai reference image (optional cookies via stdin for full tRPC data)
python scripts/civitai_inspect.py <image-id-or-url> --out-sources sources.json --out-prompt prompt.txt

# 2. Save a proven workflow PNG + sources as a reusable recipe (no expired URLs stored)
python scripts/recipe.py --recipes-dir <recipes-dir> save <recipe-name> --from prev.png --sources sources.json --hf <repo>:<filename>

# 3. Expand a recipe into N random seeds or a parameter sweep + fresh manifest.json
python scripts/recipe.py --recipes-dir <recipes-dir> build <recipe-name> -o ./run --count 4 --set-file <node>.text=prompt.txt --resolve-civitai --cookie-json-stdin < cookies.json

# 4. Archive downloaded outputs under <outputs-dir>/<recipe-name>/ and inspect works
python scripts/recipe.py --recipes-dir <recipes-dir> --outputs-dir <outputs-dir> archive <recipe-name> out_1.png out_2.png
python scripts/recipe.py --recipes-dir <recipes-dir> --outputs-dir <outputs-dir> list
python scripts/recipe.py --recipes-dir <recipes-dir> --outputs-dir <outputs-dir> works <recipe-name>

# Or sweep any raw PNG/JSON directly without saving a recipe
python scripts/sweep.py prev.png -o ./run --sweep <node>.strength_model=0.3,0.5,0.7 --seed-list 101,202
```

### Recipes, naming, and output layout

Keep personal recipe data and outputs in your own workspace (never inside the skill repo), paired by matching `<recipe-name>` directories:

```text
<recipes-dir>/<recipe-name>/{workflow.json, sources.json, preview.png}
<outputs-dir>/<recipe-name>/*.png   (plus _unsorted/ for ad-hoc runs)
```

- **Naming convention**: `<base>-<style-or-purpose>[-variant]` in lowercase ASCII kebab-case (`a-z0-9-`, e.g. `sdxl-anime`, `flux-editorial-photo`, `krea2-painterly`).
  - Lead with the **base model family** so directories group by VRAM/architecture and show which recipes can share a warm session.
  - Name the second part after **visual style or capability**, not a one-off subject/character (so reusing the same style for new scenes stays clean).
  - Keep names pure ASCII kebab-case (safe across Windows PowerShell, Bash, and `filename_prefix`); put localized/human descriptions in `sources.json`'s `note` field.
- **Reuse vs. new recipe**: changing prompt, seed, or aspect ratio reuses the **same recipe** (outputs go into the same `<outputs-dir>/<recipe-name>/`); swapping the base model or adding/removing core style LoRAs gets a **new recipe** (add `-v2` / `-soft` for variants).

Upload and run in a single keepalive SSH session:

```bash
colab upload -s comfy manifest.json /content/manifest.json
rm -f manifest.json
colab upload -s comfy workflow.json /content/workflow.json
colab upload -s comfy scripts/run_comfy.py /content/run_comfy.py
colab upload -s comfy scripts/watch_gen.sh /content/watch_gen.sh
colab ssh -s comfy -- bash /content/watch_gen.sh
```

- **Batching & warm-session reuse**:
  - Pass multiple `--workflow` flags (e.g. `bash /content/watch_gen.sh --workflow /content/wf_1.json --workflow /content/wf_2.json ...`) to run several seeds or prompt variants in one warm session — skips cold downloads and model re-init (warm images run ~2x faster than the cold first image).
  - For interactive prompt iteration, keep `comfy` running between turns and submit new workflows without `manifest.json` (`run_comfy.py` skips downloads and reuses the listening server). Always pair a kept-warm session with a 10-15 min auto-stop reminder/safety timer so an idle runtime is never left burning compute units.

- Use `/api/system_stats` and `/api/history/<prompt_id>` (unprefixed `/system_stats` and `/history/...` emit deprecation warnings in ComfyUI 0.50+).
- A naive `grep -q node_errors` false-triggers on `"node_errors": {}` in the queued response; `run_comfy.py` checks `bool(resp.get("node_errors"))`.
- **Finding exact nodes for new architectures**: check `Comfy-Org/workflow_templates` on GitHub (`templates/*.json`; modern templates store the actual node graph inside `definitions.subgraphs`) to confirm exact `CLIPLoader` `type` (e.g. `krea2`, `moss_image`), latent node, and conditioning/guidance nodes without trial and error.
- **Re-running with a new seed or prompt from an existing ComfyUI PNG**:
  ```bash
  python scripts/png_workflow.py prev.png --inspect
  python scripts/png_workflow.py prev.png --random-seed --prefix my_run --set-file 8.text=prompt.txt -o workflow.json
  ```
- UI-exported workflow JSON (`nodes`/`links`) is NOT API format; ask for "Save (API Format)".
- ComfyUI writes `SaveImage` output to `/content/ComfyUI/output/<filename>`; download with `colab download -s comfy /content/ComfyUI/output/<filename> <local>`.
- Optional public UI: cloudflared `tunnel --url http://127.0.0.1:8188` (Easy-Colab step 8); not needed for CLI API work.

Standard SDXL txt2img API graph:

```json
{
  "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "animagine-xl-3.1.safetensors"}},
  "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
  "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "POSITIVE", "clip": ["4", 1]}},
  "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "NEGATIVE", "clip": ["4", 1]}},
  "3": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 28, "cfg": 7.0, "sampler_name": "euler_ancestral", "scheduler": "normal", "denoise": 1.0, "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
  "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
  "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "colab_anime", "images": ["8", 0]}}
}
```

## 5. Tested examples (T4)

**Animagine XL 3.1 (SDXL):**
- 832x1216, 28 steps, CFG 7, `euler_ancestral`/`normal`, seed `20261228`.
- T4 timing: first image 54 s (22 s init + 32 s sampling/VAE), total from zero ~7-8 min; PNG ~1.4 MB.

**Krea 2 Turbo (`int8_convrot`) + 4 Civitai LoRAs:**
- `UNETLoader` (`krea2_turbo_int8_convrot.safetensors`, 13.5 GB) + `CLIPLoader` (`qwen3vl_4b_int8_convrot.safetensors`, `type: "krea2"`, 4.9 GB) + `VAELoader` (`qwen_image_vae.safetensors`, 254 MB) + 4 chained `LoraLoaderModelOnly` + `ConditioningZeroOut`.
- 928x1152, 14 steps, CFG 1, `euler`/`simple`.
- T4 timing (single image): 4 LoRAs ~9-14 s, `uv pip` ~36 s, 19.7 GB parallel downloads ~1.6-2 min, first image ~168 s, total from zero **4.8-5.5 min**; PNG ~1.5 MB.
- T4 timing (4-seed batch in one warm session): image 1 = 168.5 s (cold), images 2-4 = **84.1-84.3 s each** (2x faster warm); all 4 from zero = **9m 23s** (2m 21s amortized per image).

## 6. Cleanup

```bash
colab stop -s comfy
colab sessions
```

Keep the local output; delete temporary signed-URL files and throwaway scripts.
