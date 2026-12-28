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
  nohup pip install -r /content/ComfyUI/requirements.txt </dev/null > /content/pip.log 2>&1 & \
  echo CLONE_AND_PIP_STARTED'
```

- Colab already has torch/torchvision (2.14.1+cu130 / 0.29.1); unpinned `torch`/`torchvision` requirements are left alone. `pip install` takes ~1-4 min.
- **SDXL single checkpoints**: download to `/content/ComfyUI/models/checkpoints/`.
- **Modern split-weight DiT models (Krea 2, MOSS Image, Flux, Qwen)**:
  - Place files in `models/diffusion_models/`, `models/text_encoders/`, `models/vae/`, and `models/loras/`.
  - `Comfy-Org/*` Hugging Face repos already mirror this directory layout, so `hf_hub_download(repo_id="Comfy-Org/Krea-2", filename="diffusion_models/...", local_dir="/content/ComfyUI/models")` drops each file into the exact subdirectory.
  - **On T4 (Turing sm_75, no native FP8 tensor cores)**: prefer `int8_convrot` weights over `fp8_scaled` when available (native int8 tensorwise ops rather than emulated fp8).
  - Run HF and LoRA downloads in parallel (`concurrent.futures.ThreadPoolExecutor`) while `pip install` runs in the background.

## 3. Auth-gated Civitai models / LoRAs

- NSFW and restricted Civitai models return `307 /login?reason=download-auth` or `401` when fetched anonymously from Colab. Do not assume Hugging Face mirrors of Civitai creators are open — many are gated (`401 GatedRepoError`).
- **Fast datacenter download pattern**:
  1. Using a logged-in browser session, request `https://civitai.red/api/download/models/<versionId>?fileId=<fileId>` with redirects disabled (`allow_redirects=False`) to capture the short-lived signed R2/B2 `Location` URL.
  2. Upload the signed URLs in a temporary JSON file to Colab, `curl -fsSL` directly inside Colab (100-500 MB LoRAs finish in seconds, avoiding local upload bottlenecks), and immediately delete the temporary URL file both locally and on Colab.
  3. Verify each downloaded file's SHA256 against `GET https://civitai.red/api/v1/model-versions/<versionId>` (`files[0].hashes.SHA256`).

## 4. Single end-to-end runner & API workflow

Rather than 5-6 separate `colab ssh` round trips, upload one Python runner (`/content/run_all.py`) that:
1. Downloads models & LoRAs in parallel (and verifies SHA256).
2. Waits until `/content/pip.log` shows completion and `pip` has exited.
3. Starts ComfyUI (`python main.py --listen 127.0.0.1 --port 8188`, `stdin=DEVNULL`, `start_new_session=True`) if port `:8188` is not listening, and polls `GET http://127.0.0.1:8188/api/system_stats`.
4. Submits `POST http://127.0.0.1:8188/prompt` with `{"prompt": <API-format nodes>, "client_id": "..."}`.
5. Polls `GET http://127.0.0.1:8188/api/history/<prompt_id>` until `status.status_str == "success"`, then prints `FILE: <filename>`.

Launch detached and watch with a keepalive loop by uploading a small script (`watch_gen.sh`) and invoking it as a single-line SSH call (avoid multiline inline `colab ssh` arguments — Windows `.cmd` wrappers and `cmd.exe` truncate arguments at the first newline):

```bash
# watch_gen.sh (upload via: colab upload -s comfy watch_gen.sh /content/watch_gen.sh)
#!/bin/bash
if ! pgrep -f "/content/run_all.py" >/dev/null 2>&1; then
  nohup python /content/run_all.py </dev/null > /content/gen.log 2>&1 &
  PID=$!
else
  PID=$(pgrep -f "/content/run_all.py" | head -n 1)
fi
for i in $(seq 1 90); do
  if grep -q "^FILE:" /content/gen.log 2>/dev/null; then cat /content/gen.log; exit 0; fi
  if ! kill -0 "$PID" 2>/dev/null; then cat /content/gen.log; tail -n 30 /content/comfy.log; exit 1; fi
  echo "tick $i | $(tail -n 1 /content/gen.log 2>/dev/null)"
  sleep 10
done
exit 2
```

```bash
colab upload -s comfy watch_gen.sh /content/watch_gen.sh
colab ssh -s comfy -- bash /content/watch_gen.sh
```

- Use `/api/system_stats` and `/api/history/<prompt_id>` (unprefixed `/system_stats` and `/history/...` emit deprecation warnings in ComfyUI 0.50+).
- A naive `grep -q node_errors` false-triggers on `"node_errors": {}` in the queued response; check `bool(resp.get("node_errors"))` in Python instead.
- **Finding exact nodes for new architectures**: check `Comfy-Org/workflow_templates` on GitHub (`templates/*.json`; modern templates store the actual node graph inside `definitions.subgraphs`) to confirm exact `CLIPLoader` `type` (e.g. `krea2`, `moss_image`), latent node, and conditioning/guidance nodes without trial and error.
- **Re-running with a new seed from an existing ComfyUI PNG**: ComfyUI embeds the full API-format workflow JSON in the PNG `tEXt` chunk (`prompt` key). Extract it with Python `struct` + `json` and mutate only `seed` and `filename_prefix`.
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
- T4 timing with parallel downloads + single runner + keepalive watcher: 4 LoRAs ~11-14 s, all 19.7 GB + pip ~1.6-3.8 min, inference ~2m 45s, total from zero **4.8-7.5 min** with zero SSH drops; PNG ~1.5 MB.

## 6. Cleanup

```bash
colab stop -s comfy
colab sessions
```

Keep the local output; delete temporary signed-URL files and throwaway scripts.
