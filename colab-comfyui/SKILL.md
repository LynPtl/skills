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
colab new -s comfy --gpu T4     # READY in ~5s on Pro; L4 may 503 (capacity), fallback T4
colab status -s comfy
```

- T4 = 15 GB; enough for SDXL. Colab CLI sessions are **not preemptible**; they consume compute units while open. Always `colab stop -s <name>` when done.
- Sessions are ephemeral: stopping deletes ComfyUI + downloaded models.

## 1. Shell access pitfall

`colab exec` can hang with `RuntimeError: Connection was lost` (seen on Windows 0.8.1) after the first call. Use **`colab ssh`** instead:

```bash
# Needs ~/.ssh/id_ed25519.pub (or id_ecdsa.pub). If only the private key exists:
ssh-keygen -y -f ~/.ssh/id_ed25519 > ~/.ssh/id_ed25519.pub

colab ssh -s comfy -- bash -lc 'nvidia-smi'
colab ssh -s comfy -- bash -lc '...'
```

- SSH call startup can take 3-45 s; batch work into one call / run long jobs detached with `nohup ... &` and poll logs.
- Do NOT use `pgrep -f "python main.py"` inside the SSH command: the bash command line itself matches. Check the port instead: `ss -ltn | grep ':8188 '`. Better: upload a script file and run `bash /content/script.sh`.
- File transfer is fast: `colab upload -s comfy local.py /content/local.py`, `colab download -s comfy /content/out.png local.png`.

## 2. Install ComfyUI (community-Easy-Colab flow, tested 2026-12)

Community reference: https://github.com/CodeyNotFound/comfyui-Easy-Colab (notebook `ComfyUI_Search_And_Run_Colab.ipynb`, steps 5-7).

```bash
colab ssh -s comfy -- bash -lc 'set -e; cd /content; \
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI /content/ComfyUI; \
  mkdir -p /content/ComfyUI/models/checkpoints; \
  nohup pip install -r /content/ComfyUI/requirements.txt > /content/pip.log 2>&1 & \
  nohup python -c "from huggingface_hub import hf_hub_download; p=hf_hub_download(repo_id=\"cagliostrolab/animagine-xl-3.1\", filename=\"animagine-xl-3.1.safetensors\", local_dir=\"/content/ComfyUI/models/checkpoints\"); print(\"DONE\", p)" > /content/dl.log 2>&1 &'
```

- Colab already has torch/torchvision (2.14.1+cu130 / 0.29.1); unpinned `torch`/`torchvision` requirements are left alone.
- Model 6.94 GB downloads in ~1-2 min; pip install ~4-5 min on first run.
- Poll logs to confirm `Successfully installed ...` and `DONE ...`.

## 3. Start server

```bash
# script avoids pgrep self-match
cat > /content/start_comfy.sh <<'SH'
#!/bin/bash
cd /content/ComfyUI
if ss -ltn 2>/dev/null | grep -q ':8188 '; then echo ALREADY_LISTENING; exit 0; fi
nohup python main.py --listen 127.0.0.1 --port 8188 > /content/comfy.log 2>&1 &
echo $! > /content/comfy.pid
echo STARTED $(cat /content/comfy.pid)
SH
# upload then: colab ssh -s comfy -- bash /content/start_comfy.sh
```

Wait for `curl -s http://127.0.0.1:8188/system_stats` to return JSON (log line `To see the GUI go to`).

## 4. Submit workflow via API

`POST http://127.0.0.1:8188/prompt` with `{"prompt": <API-format nodes>, "client_id": "..."}`.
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

- Poll `GET /history/<prompt_id>` until the id appears; check `status.status_str == "success"`; image info in `outputs["9"]["images"]` → `filename`.
- ComfyUI writes `SaveImage` output to `/content/ComfyUI/output/<filename>`; download with `colab download -s comfy /content/ComfyUI/output/<filename> <local>`.
- UI-exported workflow JSON (`nodes`/`links`) is NOT API format; ask for "Save (API Format)".
- Optional public UI: cloudflared `tunnel --url http://127.0.0.1:8188` (Easy-Colab step 8); not needed for CLI API work.
- Run generation detached: `nohup python /content/gen.py > /content/gen.log 2>&1 &`, poll log for `FILE:` / `Traceback`. A simple `grep -q node_errors` false-triggers on `"node_errors": {}` in the queued response.

## 5. Tested example (Animagine XL 3.1)

- Prompt from HF model card: `masterpiece, best quality, very aesthetic, absurdres, 1girl, souryuu asuka langley, neon genesis evangelion, solo, upper body, v, smile, looking at viewer, outdoors, night`
- Negative: model card recommended (`nsfw, lowres, (bad), text, error, ...`)
- 832x1216, 28 steps, CFG 7, euler_ancestral/normal, seed 20261228.
- T4 timing: first image 54.0s (22s model init + 32s sampling/VAE), total from zero ~7-8 min.
- Output 832x1216 PNG ~1.4 MB.

## 6. Cleanup

```bash
colab stop -s comfy
colab sessions
```
Keep the local output; remove throwaway scripts/uploaded temp files.
