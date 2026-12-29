---
name: colab-comfyui
description: "Run headless ComfyUI on a Google Colab GPU session via the Colab CLI and ComfyUI's HTTP API: install, HF/Civitai LoRA downloads, SDXL/Flux/Krea/MOSS API workflows, batch sweeps, recipes, and Colab CU cost/TTL management. Not for local ComfyUI installs or general model training."
---

# ComfyUI on Google Colab via Colab CLI

Run ComfyUI headless on a Colab GPU session and generate images through its HTTP API. All bundled scripts in `scripts/` are host-agnostic (stdlib-only locally; zero dependency on any specific agent harness or scheduler).

## Host prerequisites (one-time initialization)

Run these once on each new host or account before the first generation:

1. **Colab CLI** — install with `uv tool install google-colab-cli` (or `pip install google-colab-cli`) and verify `colab --help` works. The first `colab sessions` / `colab usage` prints an authorization URL and waits at `input()` for you to **paste the authorization code back in the terminal** (human TTY copy-paste flow; agents without a TTY will hit EOF); the token is cached afterward. Never run `colab drivemount`, `colab auth`, or `colab repl` non-interactively from an agent — they require a human at a TTY.
2. **SSH key for `colab ssh`** — ensure `~/.ssh/id_ed25519.pub` (or `~/.ssh/id_ecdsa.pub`) exists. If only the private key is present, derive the public key:
   `ssh-keygen -y -f ~/.ssh/id_ed25519 > ~/.ssh/id_ed25519.pub`
   A runtime allows only one active `colab ssh` connection at a time.
3. **Working directories** — keep personal recipes/outputs outside the skill repo and pass them explicitly (or set env vars): `mkdir -p <recipes-dir> <outputs-dir>`, `COMFY_RECIPES_DIR=<recipes-dir>`, `COMFY_OUTPUTS_DIR=<outputs-dir>`. Session state defaults to `~/.cache/colab-comfyui/sessions.json` (`COLAB_COMFY_STATE_DIR` overrides).
4. **Civitai API key (for auth-gated/NSFW models and LoRAs)** — create one at https://civitai.red/user/account/security and export it locally (never commit it or store it in recipes/sources):
   ```bash
   export CIVITAI_API_KEY=...          # bash/zsh
   $env:CIVITAI_API_KEY = "..."        # PowerShell
   ```
   On Windows, persist it for future processes with:
   `[Environment]::SetEnvironmentVariable('CIVITAI_API_KEY', '<key>', 'User')`
   Use `--api-key-env CIVITAI_API_KEY` with `resolve_civitai.py`, `civitai_inspect.py`, or `recipe.py build --resolve-civitai`. If no key is available or an endpoint needs a web session (Early Access / Supporter-only), fall back to cookies from a logged-in browser:
   `orca browser cookie get --json --url https://civitai.red | python scripts/resolve_civitai.py --cookie-json-stdin -v <versionId>[:subdir] --manifest manifest.json`
   Pipe cookies via stdin; never write them to disk or commit them.
5. **Hugging Face token (`HF_TOKEN`, optional but recommended)** — avoids HF anonymous rate limits (`429`) on multi-10 GB model pulls, improves download reliability/speed, and unlocks gated HF repos (e.g. Flux or gated creator mirrors that otherwise return `401 GatedRepoError`). Anonymous downloads still work when unset. Create a Read (or fine-grained read) token at https://huggingface.co/settings/tokens/ and export it locally:
   ```bash
   export HF_TOKEN=...                 # bash/zsh
   $env:HF_TOKEN = "..."               # PowerShell
   ```
   On Windows, persist it for future processes with:
   `[Environment]::SetEnvironmentVariable('HF_TOKEN', '<token>', 'User')`
   When set, `colab_session.py upload-manifest` automatically forwards `HF_TOKEN` (fallback `HUGGING_FACE_HUB_TOKEN`; override with `--hf-token-env NAME` or disable with `--no-hf-token`) via a transient `0600` upload copy and deletes both local and Colab copies in `try/finally`. Never commit `HF_TOKEN`, store it in `sources.json`/recipes, or pass it in SSH/CLI arguments.
6. **Smoke check** — `python scripts/colab_session.py status -s comfy` should print the status strip with no active session; every script's `--help` should run.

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
- **Post-run keepalive policy (default: 5-minute warm window)**: after outputs download, keep the session warm for 5 minutes (`colab_session.py ttl -s comfy --minutes 5`) for follow-up tweaks, unless the user explicitly asks to stop immediately or already said they want immediate stop. Arm the 5-minute TTL as soon as the run finishes (use a longer finite TTL during a cold run so the job cannot be killed mid-generation, then reset it to 5 minutes after outputs download); if the user says stop, run `colab_session.py stop -s comfy`. Never leave the runtime without a finite TTL.
- **Stop-before-download guard**: `colab_session.py attach` automatically records every emitted `FILE:` output as pending download for that session, and `colab_session.py stop` **refuses** (exit code `2`) while any pending output has not been verified via `colab_session.py download -s <session> -o ./out` (use `stop --force` only if you already downloaded them manually via `colab download` or intentionally want to discard them). TTL watchdogs remain unblocked for cost safety and note any unverified pending files in `last_autostop.txt`.
- **Mandatory TTL, cost, and watchdog caveat**: T4 is 15 GB VRAM (~12.7 GB RAM, typically ~1.3–2.0 CU/hr; e.g. 5 min ≈ 0.11 CU at an observed 1.32 CU/hr rate); L4 is 24 GB VRAM (typically ~4–5 CU/hr, faster but pricier — check `colab_session.py status` for live rates). Sessions are **not preemptible** and burn CU whenever active (even idle). Never leave a runtime running without a finite `colab_session.py ttl`, and stop immediately before waiting on user input (login/payment). **Watchdog & Windows/sandbox caveat**: `colab_session.py ttl` runs as a detached local process because only the client holds Colab OAuth; if the host sleeps, reboots, or runs inside a Windows/sandboxed host that reaps detached children (verify the printed `pid` is still alive), the watchdog will not fire — use an explicit `colab_session.py stop -s comfy` or a host-managed timer there.
- **Keep instance state & outputs tangible**: whenever a Colab session is active or was just started/stopped, end the reply with the single-line status strip printed by `colab_session.py` (`🟢`/`⚪`, session name, GPU, live `CU/hr`, remaining balance, and auto-stop time), report actual CU spent when stopping, and include a clickable `file:///` link to the local output directory (use forward slashes, e.g. `file:///F:/path/to/dir` on Windows; URL-encode spaces or non-ASCII characters if present) when delivering finished files.

## 1. Shell access pitfalls

`colab exec` can hang with `RuntimeError: Connection was lost` (seen on Windows 0.8.1). Always use **`colab ssh`** (or `colab_session.py attach`):

```bash
# Needs ~/.ssh/id_ed25519.pub (or id_ecdsa.pub). If only the private key exists:
ssh-keygen -y -f ~/.ssh/id_ed25519 > ~/.ssh/id_ed25519.pub
```

- **Single SSH connection limit (HTTP 429)**: a runtime allows only one active `colab ssh` session at a time. Never open a second SSH call while a watcher is connected; never use `ssh -L` port forwarding while running jobs (it holds the sole SSH slot). Use `colab ssh --force -s <name>` if a stale client blocks reconnection.
- **Single-line SSH only**: upload scripts and invoke `bash /content/watch_gen.sh ...` on one line — Windows `.cmd` wrappers and `cmd.exe` truncate multiline arguments at the first newline.
- **Always redirect stdin on detached jobs**: `nohup ... </dev/null > /content/foo.log 2>&1 &`.
- **Idle SSH timeout (~7 min) & idempotent re-attach**: `watch_gen.sh` emits a 10 s keepalive line and tracks the runner via a PID file; `colab_session.py attach` automatically retries with `--force` if the proxy disconnects mid-run.

## 2. Single-SSH bootstrap, model layout, and scope boundaries

`scripts/run_comfy.py` handles the entire Colab bootstrap in **one SSH call**: it clones ComfyUI (if missing), runs `uv pip install --system -r requirements.txt` (~35–52 s on Colab's preinstalled `uv`, falling back to `pip`) **in parallel** with downloading all Hugging Face models (`HF_XET_HIGH_PERFORMANCE=1`, automatically using a transiently forwarded `HF_TOKEN` or existing env var when set, or anonymous downloads when unset) and signed-URL assets, then starts (or reuses) ComfyUI on `127.0.0.1:8188`.

- **SDXL single checkpoints**: set `"subdir": "checkpoints"` in `manifest.json` so files land in `/content/ComfyUI/models/checkpoints/`.
- **Modern split-weight DiT models (Krea 2, MOSS Image, Flux, Qwen)**:
  - `Comfy-Org/*` HF repos already mirror `diffusion_models/`, `text_encoders/`, `vae/`, and `loras/`; omit `subdir` so `hf_hub_download(..., local_dir="/content/ComfyUI/models")` drops each file into the exact folder.
  - **Quantization on T4 vs L4**: T4 (Turing `sm_75`) lacks native FP8 tensor cores — prefer `int8_convrot` over `fp8_scaled` when available (native int8 ops). `int8_convrot` also runs cleanly on L4 without editing the workflow when `--try-l4` succeeds or falls back.
- **Warm-session base-model switching**: reusing a warm session is ideal for the **same base model**. When switching to a different multi-10 GB base model on the same runtime, either call `POST http://127.0.0.1:8188/api/free` (`{"unload_models": true, "free_memory": true}`) and check free disk on `/content`, or start a fresh session to avoid VRAM/disk exhaustion.
- **Built-in nodes scope**: bundled scripts automate **built-in ComfyUI nodes** (such as official `Comfy-Org/workflow_templates`). If a workflow requires third-party custom nodes, `run_comfy.py` will fail fast on `node_errors` — report the missing node types (or explicitly install those custom nodes) rather than retrying blindly.

## 3. Auth-gated Civitai models / LoRAs

- NSFW and restricted Civitai models return `307 /login?reason=download-auth` or `401` anonymously. Do not assume HF mirrors of Civitai creators are open — many are gated (`401 GatedRepoError`; export `HF_TOKEN` locally after accepting the repo terms to access them).
- **Fast datacenter download pattern**:
  1. Create the API key at https://civitai.red/user/account/security (one-time; see Host prerequisites) and pass `--api-key-env CIVITAI_API_KEY` (recommended), or pipe browser cookies directly via stdout into `--cookie-stdin` / `--cookie-json-stdin` (avoid writing cookies to disk; if a temp file is unavoidable, delete it immediately and never commit it) when running `scripts/resolve_civitai.py` or `recipe.py build --resolve-civitai`.
  2. Upload `manifest.json` via `colab_session.py upload-manifest` (cross-platform: attaches local `HF_TOKEN` transiently via a `0600` temp copy if set, uploads to `/content/manifest.json`, and deletes the temp copy in `try/finally` plus the local manifest on exit 0). On Colab, `run_comfy.py` deletes `/content/manifest.json` in a `try/finally` block right after reading it, passes any `HF_TOKEN` into `hf_hub_download` (scrubbing env right after downloads), downloads all URLs in parallel via `curl -fsSL`, and verifies SHA256.

## 4. Bundled reusable scripts (`scripts/`) & API workflow

All scripts under `scripts/` are workflow- and host-agnostic (stdlib-only locally; no hardcoded recipes, models, node IDs, or machine paths):

| Script | Where it runs | Purpose |
|---|---|---|
| `scripts/colab_session.py` | Local | Host-independent `start` (L4→T4 fallback), `status` strip (including WebUI tunnel state & pending downloads), `upload-manifest` (transiently forwards local `HF_TOKEN` via `0600` temp copy if set; `--hf-token-env` / `--no-hf-token`; deletes temp copy in `try/finally` and local manifest on exit 0), `attach` (auto `--force` re-attach + `--log-out` appending across retries + records `FILE:` outputs as pending downloads), `download` (fetches & verifies non-empty outputs from `/content/ComfyUI/output/`, clearing the stop guard), `webui` (loopback-only `127.0.0.1` SSH tunnel + `--setup` no-model preview + `--workflow` upload), `ttl` (detached local watchdog), and `stop` (refuses if pending downloads remain unless `--force`; auto-stops local WebUI tunnel + prints duration & CU bill). |
| `scripts/webui_tunnel.py` | Local | Helper imported by `colab_session.py`: manages `127.0.0.1`-only SSH port-forwarding tunnels over `colab ssh --proxy-mode`, Windows-safe PID liveness (`ctypes`), port auto-selection, and per-session state/log cleanup. |
| `scripts/api_to_ui.py` | Local | Converts ComfyUI API-format workflow JSON into valid UI graph format (`nodes`, `links`, `version: 0.4`) via live `/api/object_info` (or offline `--object-info`), with topological left-to-right layout and `control_after_generate` widget handling; `--upload` POSTs directly to `/api/userdata/workflows%2F...`. |
| `scripts/run_comfy.py` | Colab | Single-SSH runner: reads & deletes manifest / optional `--hf-token-file` in `try/finally` → clones ComfyUI + runs `uv pip` in parallel with HF (`HF_XET_HIGH_PERFORMANCE=1`, authenticated when `HF_TOKEN` is forwarded or present in env, anonymous otherwise) & signed-URL downloads (+ SHA256 verify) → starts/reuses ComfyUI → `--preview-only` / `--no-run` exits cleanly after server ready (no workflows/models) → otherwise runs all `--workflow` JSONs sequentially and prints `FILE: <relpath>`. |
| `scripts/watch_gen.sh` | Colab | PID-file-tracked detached launcher + 10 s keepalive loop (`</dev/null`), safe for single-line `colab ssh`. |
| `scripts/png_workflow.py` | Local | Extracts API-format workflow JSON from any ComfyUI PNG `tEXt` chunk (or JSON); `--inspect`, `--seed`/`--random-seed`, `--prefix`, repeatable `--set NODE.KEY=VAL` and `--set-file NODE.KEY=PATH`. |
| `scripts/sweep.py` | Local | Expands any ComfyUI PNG or workflow JSON into a Cartesian parameter/seed grid (`wf_01..wf_NN.json` + `grid.json`) via repeatable `--sweep NODE.KEY=V1,V2,...` and `--seeds N` or `--seed-list S1,S2`. |
| `scripts/recipe.py` | Local | Saves, lists, inspects, builds (`--prompt-file` / `--prompt-from-draft` / `--prompt-target` without echoing prompt text), archives, and records timings (`record-timing`) for reusable recipes and their outputs (`--recipes-dir` / `COMFY_RECIPES_DIR` paired with `--outputs-dir` / `COMFY_OUTPUTS_DIR`); enforces kebab-case naming, estimates cold/warm ETA & CU cost on `build`, and never stores signed URLs or cookies. |
| `scripts/resolve_civitai.py` | Local | Resolves Civitai `modelVersionId`s to `{dest, sha256, url}` entries in `manifest.json` via API key env or piped stdin cookies. |
| `scripts/civitai_inspect.py` | Local | Best-effort Civitai image inspector (tRPC with REST fallback): prints prompt, params, linked resources, SHA256, and early-access/Buzz gating flags; optionally exports `sources.json` and `prompt.txt`. |

Minimal schemas (for manual or ad-hoc runs without `recipe.py`):

`manifest.json` (temporary, auto-deleted locally by `upload-manifest` and on Colab by `run_comfy.py`):

```json
{
  "hf": [
    {"repo": "Comfy-Org/Krea-2", "filename": "diffusion_models/krea2_turbo_int8_convrot.safetensors"},
    {"repo": "cagliostrolab/animagine-xl-3.1", "filename": "animagine-xl-3.1.safetensors", "subdir": "checkpoints"}
  ],
  "urls": [
    {"dest": "loras/example.safetensors", "sha256": "<lowercase-sha256>", "url": "https://..."}
  ]
}
```

`sources.json` (persisted inside `<recipes-dir>/<recipe-name>/`, never contains signed URLs, cookies, or `HF_TOKEN`):

```json
{
  "hf": [{"repo": "Comfy-Org/Krea-2", "filename": "vae/qwen_image_vae.safetensors"}],
  "civitai": [{"versionId": 123456, "subdir": "loras"}],
  "note": "Human-readable description",
  "benchmarks": {
    "T4": {"bootstrap_s": 142.0, "first_image_s": 168.5, "warm_image_s": 84.2, "cu_rate_per_hr": 1.32}
  }
}
```

End-to-end single-SSH launch (cross-platform commands):

```bash
# 1. Start session (or reuse warm session) + build workflows & manifest in parallel
python scripts/colab_session.py start -s comfy --gpu T4 --try-l4 20
python scripts/recipe.py --recipes-dir <recipes-dir> build <recipe-name> -o ./run --count 2 --resolve-civitai --api-key-env CIVITAI_API_KEY
# (Or pipe browser cookies directly into `--cookie-json-stdin` without writing a file)

# 2. Upload runner, watcher, manifest (auto-forwards HF_TOKEN if set; deletes local copy on exit 0), and workflows
colab upload -s comfy scripts/run_comfy.py /content/run_comfy.py
colab upload -s comfy scripts/watch_gen.sh /content/watch_gen.sh
python scripts/colab_session.py upload-manifest -s comfy ./run/manifest.json
colab upload -s comfy ./run/wf_01.json /content/wf_01.json
colab upload -s comfy ./run/wf_02.json /content/wf_02.json

# 3. Single SSH call (--log-out appends across retries; watch_gen.sh dumps full /content/gen.log on DONE)
python scripts/colab_session.py attach -s comfy --log-out ./run.log -- bash /content/watch_gen.sh --manifest /content/manifest.json --workflow /content/wf_01.json --workflow /content/wf_02.json

# 4. Download & verify all recorded `FILE:` outputs (required before `stop` will proceed), archive them, record observed timings (use actual GPU & live rate from start/status), then stop or arm TTL
python scripts/colab_session.py download -s comfy -o ./out
python scripts/recipe.py --recipes-dir <recipes-dir> --outputs-dir <outputs-dir> archive <recipe-name> ./out/<file1> ./out/<file2>
python scripts/recipe.py --recipes-dir <recipes-dir> record-timing <recipe-name> --from-log ./run.log --gpu <actual-gpu> --cu-rate <live-cu-rate>
python scripts/colab_session.py stop -s comfy   # or `ttl -s comfy --minutes 5` if user opted into warm keepalive
```

- **Prompt input modes (file, draft ID, or inline)**:
  - **Preferred for privacy or sensitive/long creative prompts — pass a local file path or draft ID**: ask/let the user provide a local UTF-8 `prompt.txt` path (or a `colab-prompt-refiner` draft ID with `COLAB_VLM_DRAFTS_DIR` / `--drafts-dir`), and inject it with `recipe.py build --prompt-file <path>` (or `--prompt-from-draft <id>`, using `sources.json`'s `prompt_target`, explicit `--prompt-target NODE.KEY`, or `--set-file NODE.KEY=<path>`).
  - **No-read / no-echo rule for file & draft inputs**: when the user supplies a prompt file or draft ID, **do not** open/read/print its contents (`read_file`, `cat`, `type`, `Get-Content`, `recipe.py works`, etc.). Verify generated PNG metadata using only non-content signals (character count, SHA256 hash, seed, dimensions, step count).
  - **Direct inline prompts**: when the prompt needs no privacy/review separation, support the user pasting it directly in chat as usual (save to a temporary `prompt.txt` and pass via `--prompt-file` / `--set-file`).
- **Batching, 1+N prototyping, and warm reuse**:
  - For brand-new prompts, run **1 image first** to verify composition/style before queuing a multi-seed batch on the same warm session (warm images run ~2x faster than the cold first image).
  - On warm-session follow-up runs, omit `--manifest` and pass `--skip-deps` (e.g. `bash /content/watch_gen.sh --skip-deps --workflow /content/wf_new.json`) to skip downloads and queue in <1 s.
- **Interactive WebUI via loopback SSH (recommended)** — **OFF by default**; start only when the user asks to inspect or edit a workflow visually:
  ```bash
  # Start ComfyUI (no model downloads / no generation) + open 127.0.0.1 tunnel + load a recipe workflow
  python scripts/colab_session.py webui -s comfy --setup --workflow <path-to-workflow.json>

  # Close ONLY the local WebUI tunnel when done (or before running another SSH job)
  python scripts/colab_session.py webui -s comfy --stop
  ```
  - **Why loopback SSH replaces `trycloudflare.com`**: Cloudflare Quick Tunnels (`run_comfy.py --webui`, kept only as a legacy fallback) frequently HTTP 429 modern ComfyUI v0.50+ Vite JS/CSS asset bursts, stalling the browser on `Loading ComfyUI`. Loopback SSH (`ssh -N -L 127.0.0.1:<port>:127.0.0.1:8188` via `colab ssh --proxy-mode`) has zero 429s and exposes no public unauthenticated URL.
  - **Loopback-only security rule**: always bind strictly to `127.0.0.1` (never `0.0.0.0` or LAN).
  - **Single SSH slot caveat**: the `webui` tunnel holds the runtime's single SSH connection. Do **not** run `colab ssh --force` or `colab_session.py attach` while the tunnel is active — run `colab_session.py webui -s comfy --stop` first (`colab_session.py stop -s comfy` automatically stops the tunnel first).
  - **API-format vs. UI-format workflows**: ComfyUI's Workflows sidebar (`user/default/workflows/`) requires UI graph format (`nodes`/`links`, `version: 0.4`); placing an API-format `workflow.json` there crashes the sidebar (`TypeError: e is not iterable`). Passing `--workflow <path>` (or running `scripts/api_to_ui.py --url http://127.0.0.1:<port> --upload`) detects the format automatically and converts API workflows via live `/api/object_info` before uploading.
  - **Exporting edited workflows back for headless runs**: after customizing nodes in the WebUI, use ComfyUI's **Export (API)** / **Save (API Format)** menu to save an API-format JSON for `run_comfy.py` / `recipe.py save`.
- **Finding exact nodes & PNG metadata caveats**:
  - Inspect `Comfy-Org/workflow_templates` on GitHub (`templates/*.json`; modern templates store nodes in `definitions.subgraphs`) to confirm exact `CLIPLoader` `type`, latent node, and conditioning/guidance nodes.
  - `png_workflow.py` reads the API-format `prompt` `tEXt` chunk; PNGs containing only UI-format `workflow` (`nodes`/`links`) or re-encoded by social media platforms (which strip `tEXt`) cannot be extracted directly — ask for "Save (API Format)".
- **API notes**: use `/api/system_stats` and `/api/history/<prompt_id>` (unprefixed paths warn in ComfyUI 0.50+); check `bool(resp.get("node_errors"))` rather than grepping `"node_errors"`.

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
- **Per-recipe timing & cost benchmarks**: after running a recipe, call `recipe.py record-timing <recipe-name> --from-log ./run.log --gpu <GPU> --cu-rate <rate>` to store per-GPU `bootstrap_s`, `first_image_s`, and `warm_image_s` under `benchmarks.<GPU>` in that recipe's local `sources.json` (deduplicated after `=== DONE ===`; warm-session runs preserve `bootstrap_s` and `first_image_s` and update `warm_image_s` only). Future `recipe.py list` and `recipe.py build` calls automatically print cold/warm ETA and estimated CU cost per GPU before spending compute units.

## 5. Observed reference benchmarks (T4, sample rate ~1.32 CU/hr)

- **Animagine XL 3.1 (SDXL)**: 832x1216, 28 steps, CFG 7, `euler_ancestral`/`normal`; first image 54 s, PNG ~1.4 MB.
- **Krea 2 Turbo (`int8_convrot`) + 4 Civitai LoRAs**: 928x1152, 14 steps, CFG 1, `euler`/`simple`; 4 LoRAs ~9-15 s, `uv pip` ~36-52 s, 19.7 GB parallel downloads ~2-5 min (varies with HF CDN); 4-seed batch in one warm session = ~170 s (cold #1) + **~84-96 s each** (warm #2-4), ~0.21-0.33 CU total.

## 6. Cleanup

```bash
python scripts/colab_session.py stop -s comfy
```

Delete any local temporary batch folders after archiving outputs (manifest files uploaded via `upload-manifest` are already deleted automatically).
