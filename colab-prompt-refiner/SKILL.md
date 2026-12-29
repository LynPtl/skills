---
name: colab-prompt-refiner
description: Reverse-engineer reference images, refine ComfyUI (Flux/HunyuanVideo/Wan) English prompts in Chinese, brainstorm/mutate prompts into an offline drafts pool, or open a local 127.0.0.1 WebUI tunnel against a headless abliterated VLM on Google Colab via `colab` CLI. No Drive, no public tunnels.
---

# colab-prompt-refiner

Headless abliterated VLM (`llama-server` on VM-local `127.0.0.1:9931`) on Google Colab, using the agent chat as the default UI plus an optional loopback-only WebUI tunnel (`127.0.0.1`). Scripts under `scripts/` are host-agnostic, stdlib-only locally, and cwd-independent.

## Hard Guardrails (Do Not)

- **No Google Drive**: never run `colab drivemount` or write images/prompts/logs to cloud storage.
- **No public tunnels**: never use ngrok, cloudflared, gradio share, or LAN port forwarding.
- **Loopback WebUI only**: never bind `webui` to `0.0.0.0` (`llama-server` has no API key and open CORS).
- **No `colab ssh --force` during `webui`**: `--force` kills the remote `sshd` holding the single SSH slot and drops the tunnel; use `webui --stop` or `down`.
- **Always `down` when done**: Colab sessions bill CU continuously while active; treat the 25 min remote watchdog as a safety net only.
- **Legal & compliance boundary**: legal adult/artistic creative work with fictional or AI-generated references only; never illegal content (especially CSAM) or unauthorized deepfakes of real people.

## Host Prerequisites (One-Time Setup)

1. **`colab` CLI**:
   - Install with `uv tool install google-colab-cli` (or `pip install google-colab-cli`) and verify `colab --help`.
   - First `colab sessions` / `colab usage` prints an authorization URL and waits at `input()` for pasting the authorization code back in a terminal (human TTY required; agents without a TTY will hit EOF), then caches credentials.
   - Never invoke interactive `colab auth`, `colab drivemount`, or `colab repl` from an agent.
2. **OpenSSH `ssh` & key pair**:
   - Ensure `ssh` is on `PATH` and `~/.ssh/id_ed25519` + `.pub` (or `id_ecdsa`) exist.
   - Derive a missing `.pub`: `ssh-keygen -y -f ~/.ssh/id_ed25519 > ~/.ssh/id_ed25519.pub`.
3. **Python 3**:
   - Stdlib-only locally; optional `Pillow` (`pip install pillow`) enables local JPEG resizing/compression.
4. **Recommended: Hugging Face token (`HF_TOKEN`)**:
   - Avoids anonymous HF rate limits / HTTP 429 on 6–32 GB GGUF pulls, improves download reliability, and enables gated repos if swapping models.
   - Create a **Read** token at https://huggingface.co/settings/tokens/ (optional for default public repos; **never** commit or hardcode tokens in skill/repo files):
     ```bash
     export HF_TOKEN="hf_..."                                              # bash/zsh
     $env:HF_TOKEN = "hf_..."                                              # PowerShell (session)
     [Environment]::SetEnvironmentVariable('HF_TOKEN', '<token>', 'User')  # Windows persistent User env
     ```
   - `up` reads `HF_TOKEN` (fallback `HUGGING_FACE_HUB_TOKEN`; override `--hf-token-env NAME`), sends it via a transient `0600` file scrubbed immediately in `try/finally`, and never logs or persists it.

## Agent Workflow

1. Run `status` first when session state is unknown.
2. If stopped, inform the user a GPU will be requested (default `l4`, ~17.5 GB pull; auto-falls back to `t4` 9B on capacity error — accounts without L4 quota/entitlement can pass `--gpu t4` directly to skip the failed L4 probe) and run `up` after confirmation.
3. Call `ask` for image reverse-prompting or multi-turn Chinese edits (`--reset` when switching to an unrelated image); display the English prompt between `<<<PROMPT_START>>>` and `<<<PROMPT_END>>>`.
4. Call `idea` for brainstorming or mutating drafts ("没灵感 / 吐几条 / 基于第 N 条裂变"); after 8–15 ideas, suggest `down` and offline `draft` browsing.
5. For direct browser chat, run `webui` after `up` and return `http://127.0.0.1:<port>`; stop via `webui --stop` or `down`.
6. When the user finishes ("好了/够了/关机"), run `down` immediately and report session release + CU spent.

## Command Cheatsheet

Run from any cwd (`python <skill>/scripts/colab_vlm.py <subcommand>`):

```bash
python <skill>/scripts/colab_vlm.py status
python <skill>/scripts/colab_vlm.py up [--gpu l4|t4|a100] [--no-vision] [--hf-token-env <ENV>]
python <skill>/scripts/colab_vlm.py ask --image <PATH> "<instruction>"                 # reverse-prompt
python <skill>/scripts/colab_vlm.py ask --image <PATH> --remix "<instruction>"         # keep pose/comp, remix style
python <skill>/scripts/colab_vlm.py ask "<follow-up edit>"                             # multi-turn (omit --image)
python <skill>/scripts/colab_vlm.py ask --reset --image <PATH> "<instruction>"         # new unrelated image
python <skill>/scripts/colab_vlm.py idea [--count <N>] [--theme "<TEXT>"] [--from-draft <ID>] [--save|--no-save]  # default: count 8, --save
python <skill>/scripts/colab_vlm.py draft list | get <ID> | copy <ID>
python <skill>/scripts/colab_vlm.py webui [--port <PORT>] [--open] | --stop            # default port 9931
python <skill>/scripts/colab_vlm.py down
```

**stdout/stderr contract**:
- `stdout` emits pure results only: `ask` wraps prompts in `<<<PROMPT_START>>>` / `<<<PROMPT_END>>>`; `up` prints `VLM_UP_OK` summary; `webui` prints `http://127.0.0.1:<port>` or `WEBUI_STOPPED`/`WEBUI_NOT_RUNNING`; `down` prints release stats or `STOP_FAILED` (exit 1).
- All progress and diagnostics go to `stderr`.

## Model Routing & Sampling Summary

| GPU Tier | VRAM | HF Repo (`list_repo_files` dynamic match) | Quant + Vision |
|---|---|---|---|
| `l4` (default) | ~22.5 GiB | `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF` | `Q4_K_M` + `mmproj` (~17.5 GB) |
| `a100` (opt-in) | 40 GB | `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF` | `IQ4_XS` (2 shards, ~31.6 GB) + `mmproj` |
| `t4` (fallback) | ~15 GiB | `HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` | `Q4_K_M` + `mmproj-BF16` (~6.5 GB) |

- **Routing**: `l4` falls back to `t4` on failure/timeout (`a100` never downgrades); actual tier follows `nvidia-smi`. `--no-vision` skips `mmproj` for faster text-only `idea` runs.
- **`ask`**: `temp=0.35`, `top_p=0.85`, `min_p=0.05`, `max_tokens=1024`, `assets/reverse_prompt.txt`; `.runtime/history.json` caps at 12 messages (turn 1 + last 5 turns). Reference images convert to RGB JPEG (<=1536 px long edge, never upscaled, white alpha fill).
- **`idea` & dice**: `temp=1.0`, `top_p=0.94`, `min_p=0.06`, `presence_penalty=0.5`, `assets/brainstorm_prompt.txt`; JSON parser recovers fences/commas/control chars + 1 auto-retry. Draws 6 dimensions from `assets/dice.json`; `--from-draft ID` cycles 5 mutation directions + 2 twists; `ask --remix` randomizes setting/lighting/texture while keeping pose/composition.
- **`draft` (offline)**: writes `drafts/YYYY-MM-DD.jsonl` with global auto-increment IDs; `list`/`get`/`copy` (Unicode clipboard) work offline; `down` deletes `.runtime/` and keeps `drafts/`.

## Key Operational Gotchas

- **Session isolation**: manages only session `vlm` (`COLAB_VLM_SESSION` overrides); never touches other Colab sessions.
- **Single SSH slot (HTTP 429)**: while `webui` runs, `ask`/`idea`/`status` route over the local `127.0.0.1` tunnel (Strategy A); `down` stops the tunnel first.
- **Idle watchdog (25 min default)**: tracks `max(/tmp/last_activity, llama-server.log mtime)` so CLI and WebUI chat both reset idle time, releasing via `POST http://$TBE_RUNTIME_ADDR/unassign`.
- **Thinking suppression**: passes `enable_thinking: false`, adds `--reasoning-budget 0` when supported, and strips `<think>` blocks client-side.
- **No `colab exec`**: all remote work uses `colab ssh` + `colab upload` (`scripts/remote_bundle.py` -> `/content/cpr/remote_bundle.py`).
- **Curled WebUI needs gzip**: use `curl --compressed http://127.0.0.1:<port>/` (missing `Accept-Encoding: gzip` returns HTTP 415; browsers send it automatically).

## References

- [references/internals.md](references/internals.md) — WebUI tunnel mechanics, Strategy A single-SSH-slot routing, watchdog internals, secure `HF_TOKEN` transport, env var overrides, and platform caveats.
