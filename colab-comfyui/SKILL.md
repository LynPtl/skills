---
name: colab-comfyui
description: "Run ComfyUI on a Google Colab GPU session via the Colab CLI and generate images through ComfyUI's HTTP API (install, model download, API-format workflow, output download)."
---

# ComfyUI on Google Colab via Colab CLI

Run ComfyUI headless on a Colab GPU session and generate images through its HTTP API. All bundled scripts in `scripts/` are host-agnostic (stdlib-only locally; zero dependency on any specific agent harness or scheduler).

## 0. Session lifecycle, isolation, and cost visibility

Use `scripts/colab_session.py` to manage sessions cleanly without relying on external host schedulers:

```bash
# Start (or reuse) a named session, optionally trying L4 with a 20s fallback to T4
python scripts/colab_session.py start -s comfy --gpu T4 --try-l4 20

# Check live burn rate, balance, and any armed auto-stop TTL
python scripts/colab_session.py status -s comfy

# Arm a self-contained background auto-stop watchdog (5 min default warm window)
python scripts/colab_session.py ttl -s comfy --minutes 5

# Stop ONLY this session and print duration + actual CU spent (use --all only if user asks)
python scripts/colab_session.py stop -s comfy
```

- **Session-name isolation**: always scope image generation to a dedicated session name (e.g. `-s comfy`). Never stop unrelated sessions (e.g. `-s bench`, `-s train`) unless the user explicitly asks to stop all sessions.
- **Ask post-run shutdown policy upfront**: when confirming or starting a generation task (unless the user already specified keepalive or immediate stop), proactively ask once whether they want to **stop immediately** after outputs download or keep a **5-minute warm window** (`colab_session.py ttl -s comfy --minutes 5`, ~0.11 CU on T4) for follow-up tweaks. Do not block starting an already-clear generation waiting on this choice — start the run and apply their answer when it finishes (defaulting to immediate stop if they don't opt in, or short 5-min TTL when they are actively iterating).
- **Mandatory TTL & stop-on-block**: T4 is 15 GB VRAM (~12.7 GB RAM) and ~1.3–2.0 CU/hr. Sessions are **not preemptible** and burn CU whenever active (even idle). Never leave a runtime running without a finite `colab_session.py ttl`; whenever blocked waiting on user input (login/payment), stop immediately first.
- **Keep instance state & outputs tangible**: end every Colab-related reply with the single-line status strip printed by `colab_session.py` (showing `🟢`/`⚪`, session name, GPU, live `CU/hr`, remaining balance, and auto-stop time), report actual CU spent when stopping, and include a clickable `file:///` link to the local output directory when delivering finished files so the user can open the folder directly.

## 1. Shell access pitfalls

`colab exec` can hang with `RuntimeError: Connection was lost` (seen on Windows 0.8.1). Always use **`colab ssh`** (or `colab_session.py attach`):

```bash
# Needs ~/.ssh/id_ed25519.pub (or id_ecdsa.pub). If only the private key exists:
ssh-keygen -y -f ~/.ssh/id_ed25519 > ~/.ssh/id_ed25519.pub
```

- **Single SSH connection limit (HTTP 429)**: a runtime allows only one active `colab ssh` session at a time. Never open a second SSH call while a watcher is connected; never use `ssh -L` port forwarding while running jobs (it holds the sole SSH slot). Use `colab ssh --force -s <name>` if a stale client blocks reconnection.
- **Single-line SSH only**: upload scripts and invoke `bash /content/watch_gen.sh ...` on one line — Windows `.cmd` wrappers and `cmd.exe` truncate multiline arguments at the first newline.
- **Always redirect stdin on detached jobs**: `nohup ... </dev/null > /content/foo.log 2>&1 &`.
- **Idle SSH timeout (~7 min) & idempotent re-attach**: `watch_gen.sh` emits a 10 s keepalive line and tracks the runner via a PID file; `colab_session.py attach` automatically retries with `--force` if the proxy still disconnects mid-run.

## 2. Single-SSH bootstrap & model layout

`scripts/run_comfy.py` handles the entire Colab bootstrap in **one SSH call**: it clones ComfyUI (if missing), runs `uv pip install --system -r requirements.txt` (~35 s on Colab's preinstalled `uv`, falling back to `pip`) **in parallel** with downloading all Hugging Face models (`HF_XET_HIGH_PERFORMANCE=1`) and signed-URL assets, then starts (or reuses) ComfyUI on `127.0.0.1:8188`.

- **SDXL single checkpoints**: set `"subdir": "checkpoints"` in `manifest.json` so files land in `/content/ComfyUI/models/checkpoints/`.
- **Modern split-weight DiT models (Krea 2, MOSS Image, Flux, Qwen)**:
  - `Comfy-Org/*` HF repos already mirror `diffusion_models/`, `text_encoders/`, `vae/`, and `loras/`; omit `subdir` so `hf_hub_download(..., local_dir="/content/ComfyUI/models")` drops each file into the exact folder.
  - **On T4 (Turing sm_75, no native FP8 tensor cores)**: prefer `int8_convrot` weights over `fp8_scaled` when available (native int8 tensorwise ops).

## 3. Auth-gated Civitai models / LoRAs

- NSFW and restricted Civitai models return `307 /login?reason=download-auth` or `401` anonymously. Do not assume HF mirrors of Civitai creators are open — many are gated (`401 GatedRepoError`).
- **Fast datacenter download pattern**:
  1. Pipe cookies (`--cookie-stdin` or `--cookie-json-stdin`) or set `--api-key-env CIVITAI_API_KEY` into `scripts/resolve_civitai.py -v <versionId> --manifest manifest.json` (or `recipe.py build --resolve-civitai`). It infers `models/<subdir>/`, records the official SHA256, and resolves short-lived signed R2/B2 redirect URLs without printing secrets.
  2. Upload `manifest.json` to Colab and immediately delete the local copy. `run_comfy.py` deletes `/content/manifest.json` right after reading it, downloads all URLs in parallel via `curl -fsSL`, and verifies SHA256.

## 4. Bundled reusable scripts (`scripts/`) & API workflow

All scripts under `scripts/` are workflow- and host-agnostic (stdlib-only locally; no hardcoded recipes, models, node IDs, or machine paths):

| Script | Where it runs | Purpose |
|---|---|---|
| `scripts/colab_session.py` | Local | Host-independent session `start` (L4→T4 fallback), `status` strip, `attach` (auto `--force` re-attach), `ttl` (detached background auto-stop watchdog), and `stop` (with elapsed time + actual CU bill). |
| `scripts/run_comfy.py` | Colab | Single-SSH runner: clones ComfyUI + runs `uv pip` in parallel with HF (`HF_XET_HIGH_PERFORMANCE=1`) & signed-URL downloads (+ SHA256 verify & manifest delete) → starts/reuses ComfyUI → optional `--webui` cloudflared tunnel → runs all `--workflow` JSONs sequentially → prints `FILE: <relpath>`. |
| `scripts/watch_gen.sh` | Colab | PID-file-tracked detached launcher + 10 s keepalive loop (`</dev/null`), safe for single-line `colab ssh`. |
| `scripts/png_workflow.py` | Local | Extracts API-format workflow JSON from any ComfyUI PNG `tEXt` chunk (or JSON); `--inspect`, `--seed`/`--random-seed`, `--prefix`, repeatable `--set NODE.KEY=VAL` and `--set-file NODE.KEY=PATH`. |
| `scripts/sweep.py` | Local | Expands any ComfyUI PNG or workflow JSON into a Cartesian parameter/seed grid (`wf_01..wf_NN.json` + `grid.json`) via repeatable `--sweep NODE.KEY=V1,V2,...` and `--seeds N` or `--seed-list S1,S2`. |
| `scripts/recipe.py` | Local | Saves, lists, inspects, builds, archives, and records timings (`record-timing`) for reusable recipes and their outputs (`--recipes-dir` / `COMFY_RECIPES_DIR` paired with `--outputs-dir` / `COMFY_OUTPUTS_DIR`); enforces kebab-case naming, estimates cold/warm ETA & CU cost on `build`, and never stores signed URLs or cookies. |
| `scripts/resolve_civitai.py` | Local | Resolves Civitai `modelVersionId`s to `{dest, sha256, url}` entries in `manifest.json` via stdin cookies or API key env. |
| `scripts/civitai_inspect.py` | Local | Best-effort Civitai image inspector (tRPC with REST fallback): prints prompt, params, linked resources, SHA256, and early-access/Buzz gating flags; optionally exports `sources.json` and `prompt.txt`. |

End-to-end single-SSH launch:

```bash
# 1. Start session (or reuse warm session) + prep workflows & manifest in parallel
python scripts/colab_session.py start -s comfy --gpu T4 --try-l4 20
python scripts/recipe.py --recipes-dir <recipes-dir> build <recipe-name> -o ./run --count 4 --resolve-civitai --cookie-json-stdin < cookies.json

# 2. Upload runner, watcher, manifest (delete local copy immediately), and workflows
colab upload -s comfy scripts/run_comfy.py /content/run_comfy.py
colab upload -s comfy scripts/watch_gen.sh /content/watch_gen.sh
colab upload -s comfy ./run/manifest.json /content/manifest.json && rm -f ./run/manifest.json
colab upload -s comfy ./run/wf_01.json /content/wf_01.json   # repeat for wf_02..wf_NN

# 3. Single SSH call (add --webui only when user wants live browser progress/masking)
python scripts/colab_session.py attach -s comfy -- bash /content/watch_gen.sh --manifest /content/manifest.json --workflow /content/wf_01.json

# 4. Download outputs, archive under recipe, record observed timings, then stop or arm a short TTL
colab download -s comfy /content/ComfyUI/output/<file> ./out/<file>
python scripts/recipe.py --recipes-dir <recipes-dir> --outputs-dir <outputs-dir> archive <recipe-name> ./out/<file>
python scripts/recipe.py --recipes-dir <recipes-dir> record-timing <recipe-name> --from-log ./run.log --gpu T4 --cu-rate 1.32
python scripts/colab_session.py ttl -s comfy --minutes 5   # or `stop -s comfy`
```

- **Batching, 1+N prototyping, and warm reuse**:
  - For brand-new prompts, run **1 image first** to verify composition/style before queuing a 4-image batch on the same warm session (warm images run ~2x faster than the cold first image, and follow-up calls pass `--skip-deps --manifest /content/none.json` to queue in <1 s).
- **On-demand WebUI (`--webui`)**: default OFF (fast, no public tunnel). Pass `--webui` to `watch_gen.sh` / `run_comfy.py` for long jobs (50-step / video) or manual node/inpaint edits; it prints a temporary `WEBUI_URL: https://...trycloudflare.com` (unauthenticated, destroyed on `colab stop`) without occupying the SSH channel.
- **Finding exact nodes for new architectures**: inspect `Comfy-Org/workflow_templates` on GitHub (`templates/*.json`; modern templates store nodes in `definitions.subgraphs`) to confirm exact `CLIPLoader` `type`, latent node, and conditioning/guidance nodes.
- **API notes**: use `/api/system_stats` and `/api/history/<prompt_id>` (unprefixed paths warn in ComfyUI 0.50+); check `bool(resp.get("node_errors"))` rather than grepping `"node_errors"`; UI-exported JSON (`nodes`/`links`) is not API format.

### Recipes, naming, and output layout

Keep personal recipe data and outputs in your own workspace (never inside the skill repo), paired by matching `<recipe-name>` directories:

```text
<recipes-dir>/<recipe-name>/{workflow.json, sources.json, preview.png}
<outputs-dir>/<recipe-name>/*.png   (plus _unsorted/ for ad-hoc runs)
```

- **Naming convention**: `<base>-<style-or-purpose>[-variant]` in lowercase ASCII kebab-case (`a-z0-9-`, e.g. `sdxl-anime`, `flux-editorial-photo`, `krea2-painterly`).
  - Lead with the **base model family** so directories group by VRAM/architecture and show which recipes can share a warm session.
  - Name the second part after **visual style or capability**, not a one-off subject/character.
  - Keep names pure ASCII kebab-case; put localized/human descriptions in `sources.json`'s `note` field.
- **Reuse vs. new recipe**: prompt, seed, or aspect-ratio changes reuse the **same recipe**; swapping the base model or adding/removing core style LoRAs gets a **new recipe**.
- **Per-recipe timing & cost benchmarks**: after running a recipe, call `recipe.py record-timing <recipe-name> --from-log <run.log> --gpu <GPU> --cu-rate <rate>` to record `bootstrap_s`, `first_image_s`, and `warm_image_s` inside that recipe's local `sources.json`. Future `recipe.py list` and `recipe.py build` calls automatically print cold/warm ETA and estimated CU cost for the requested batch size so users know what to expect before spending compute units.

## 5. Tested benchmarks (T4, ~1.32 CU/hr)

- **Animagine XL 3.1 (SDXL)**: 832x1216, 28 steps, CFG 7, `euler_ancestral`/`normal`; first image 54 s, PNG ~1.4 MB.
- **Krea 2 Turbo (`int8_convrot`) + 4 Civitai LoRAs**: 928x1152, 14 steps, CFG 1, `euler`/`simple`; 4 LoRAs ~9-14 s, `uv pip` ~36 s, 19.7 GB parallel downloads ~1.6-2 min; 4-seed batch in one warm session = 168.5 s (cold #1) + **84.1-84.3 s each** (warm #2-4), 9m 23s total from zero (~0.21 CU).

## 6. Cleanup

```bash
python scripts/colab_session.py stop -s comfy
```

Delete any local temporary signed-URL `manifest.json` files and throwaway batch folders after archiving outputs.
