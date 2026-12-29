# Technical Internals & Reference

Detailed implementation notes for `colab-prompt-refiner` (`scripts/colab_vlm.py`, `scripts/cpr/`, and `scripts/remote_bundle.py`).

## 1. WebUI Tunnel Mechanics (`webui`)

- **Transport**: Uses local OpenSSH `-L` port forwarding over `colab ssh --proxy-mode` (a WebSocket-to-stdio bridge, since `colab ssh` does not expose `-L` directly):
  ```text
  ssh -N -L 127.0.0.1:<port>:127.0.0.1:9931 \
    -o ProxyCommand="<colab> ssh --proxy-mode -s <session>" \
    -o ExitOnForwardFailure=yes -o BatchMode=yes -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=<nul|/dev/null> -o LogLevel=ERROR \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    [-i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes] root@colab-runtime
  ```
- **Loopback-only binding**: `-L 127.0.0.1:<port>:127.0.0.1:9931` restricts listeners strictly to `127.0.0.1`. Never change this to `0.0.0.0` (`llama-server` runs without an API key and with permissive CORS).
- **Port selection & reuse**:
  - Default local port is `9931`; if busy, an ephemeral free port on `127.0.0.1` is chosen automatically.
  - Explicit `--port N` fails fast if port `N` is already in use or differs from an already-running tunnel.
  - Re-running `webui` while a tunnel is healthy reuses it and prints the same URL.
- **Process lifecycle & state**:
  - Detached via `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP` on Windows and `start_new_session=True` on POSIX; stdout/stderr go to `.runtime/webui.log`.
  - Metadata is stored in `.runtime/webui.json` (`pid`, `port`, `url`, `remote_port`, `session`, `started_at`, `started_at_iso`, `log`).
  - Readiness polls `http://127.0.0.1:<port>/health` up to 45 s until HTTP 200; if `ssh` exits early, the log tail is surfaced and state files are cleaned up.
  - `webui --stop` (alias `webui stop`) kills the process tree (`taskkill /PID <pid> /T /F` on Windows; `os.killpg` on POSIX), waits for exit, and deletes `.runtime/webui.json` + `.runtime/webui.log`.
- **WebUI static gzip & capabilities**:
  - `llama-server`'s embedded Llama Chat frontend serves pre-compressed gzip assets; `curl` checks must pass `--compressed` (`Accept-Encoding: gzip`) or `GET /` returns HTTP 415 (`Error: gzip is not supported by this browser`). Browsers handle this automatically.
  - The WebUI supports vision image attachments (`image_url` data URIs) and SSE streaming (`"stream": true`).

## 2. Single SSH Slot (HTTP 429) & Strategy A Routing

A Colab runtime permits **only one active `colab ssh` connection at a time**:
- While the `webui` tunnel holds that slot, any direct `colab ssh` call returns HTTP 429 (`Already-active SSH session`, exit 255).
- Running `colab ssh --force` executes `pkill -P $(pgrep -o -x sshd)` on the VM, which terminates the tunnel's `sshd` immediately. **Never run `colab ssh --force` while the WebUI tunnel is active.**
- REST commands (`colab sessions`, `colab usage`, `colab ls`, `colab download`) do not use the SSH slot and remain unaffected.

**Strategy A (automatic local-tunnel routing)**:
- `ask`: POSTs directly to `http://127.0.0.1:<port>/v1/chat/completions`. When `--image` is given, the locally resized JPEG is inlined as a base64 `image_url` data URI instead of calling `colab upload` + `remote_bundle.py infer`.
- `idea`: POSTs directly to `http://127.0.0.1:<port>/v1/chat/completions`.
- `status`: Checks `http://127.0.0.1:<port>/health` locally and skips the SSH-based remote status probe (`remote_check: skipped ...`), while still querying `colab sessions` and `colab usage` via REST.
- `up`: If the session is already running and the local tunnel's `/health` returns 200, reuses it without SSH.
- `down`: Calls `stop_webui_tunnel()` first, sleeps 1 s to let remote `sshd` release the slot, then runs remote cleanup (`remote_bundle.py down`, with `--force` retry fallback in `ssh_json`) and `colab stop -s <session>`.

## 3. Remote Bootstrap & Idle Watchdog

- **Detached remote execution**: `up` uploads `scripts/remote_bundle.py` to `/content/cpr/remote_bundle.py` and invokes `up-launch`. `up`, `llama-server`, and `watchdog` all run detached (`start_new_session=True`, `SIGHUP` ignored, `stdin=DEVNULL`), so they survive short SSH disconnects. Local `up` polls `up-status` (`/content/cpr/up_status.json` + `up.log` tail) every 4 s.
- **Activity tracking**:
  - `remote_bundle.py infer` (and `up` readiness) updates `/tmp/last_activity`.
  - Direct WebUI traffic bypasses `remote_bundle.py infer`, but `llama-server` appends per-request timing/slot lines to `/content/cpr/llama-server.log` (and `--log-requests` is added automatically on builds whose `--help` advertises it).
  - Each watchdog cycle computes `last = max(/tmp/last_activity, mtime(/content/cpr/llama-server.log))`. Both CLI and WebUI requests reset the idle timer.
- **Runtime release mechanism (`POST /unassign`)**:
  - Detached SSH processes do not inherit Colab's `TBE_RUNTIME_ADDR` environment variable. Calling `google.colab.runtime.unassign()` without it fails.
  - Falling back directly to `shutdown -h now` halts the guest OS without releasing the Colab assignment, leaving the runtime stuck in `IDLE` and still billing CU.
  - Therefore `remote_bundle.py watchdog` scans `/proc/1/environ` (then `/proc/[0-9]*/environ`) to discover `TBE_RUNTIME_ADDR` and sends `POST http://<TBE_RUNTIME_ADDR>/unassign` (followed by `google.colab.runtime.unassign()` and OS halt fallbacks only if `/unassign` fails).
  - If the watchdog releases the VM while a local `webui.json` record exists, `status` reports `webui: stopped (stale record, pid ...)` and `down` cleans up local state idempotently.

## 4. Secure `HF_TOKEN` Lifecycle

- Local `up` resolves the token from `--hf-token-env` (default `HF_TOKEN`, falling back to `HUGGING_FACE_HUB_TOKEN` when the default name is unset).
- **Never logged or persisted**:
  - Only presence and source env var name are logged or saved (`hf_token: set (from HF_TOKEN)` vs `hf_token: unset (anonymous)`).
  - Never passed via CLI arguments (`colab ssh` or `llama-server`), `up_config.json`, `up_status.json`, `server_config.json`, or `.runtime/state.json`.
- **Transient transport & scrubbing**:
  1. Local `upload_transient_secret()` writes a `0600` temp file, runs `colab upload` to `/tmp/cpr_hf_token`, then overwrites with null bytes and unlinks the local temp file in `try/finally`.
  2. Remote `up-launch` sets `0600` on `/tmp/cpr_hf_token` (and scrubs it if spawning `up` fails). If local upload/launch fails, local `up` runs a best-effort `rm -f /tmp/cpr_hf_token`.
  3. Remote `up` immediately reads `/tmp/cpr_hf_token` into memory, overwrites it with null bytes, and unlinks it in `consume_hf_token_file()` before running any package install or download (plus an outer `finally` scrub).
  4. `HF_TOKEN` is passed to `HfApi(token=...)` / `hf_hub_download(..., token=...)` and temporarily bound in `os.environ` strictly within the HF resolve/download `try/finally` block, then popped before launching `llama-server` and `watchdog` so long-lived child processes do not inherit it.
  5. Any exception string or traceback in remote `up` is redacted against the token value before writing logs or `up_status.json`.
  6. `down` removes `/tmp/cpr_*` as an extra safeguard.

## 5. Environment Variable Overrides

| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | *(unset)* | Recommended Hugging Face Read token for faster/rate-limit-free GGUF pulls & gated repos. |
| `HUGGING_FACE_HUB_TOKEN` | *(unset)* | Automatic fallback when `--hf-token-env` is `HF_TOKEN` and `HF_TOKEN` is unset. |
| `COLAB_VLM_SESSION` | `vlm` | Named Colab session managed by this skill. |
| `COLAB_VLM_DRAFTS_DIR` | `<skill>/drafts` | Override directory for offline `YYYY-MM-DD.jsonl` draft files. |
| `COLAB_VLM_RUNTIME_DIR` | `<skill>/.runtime` | Override directory for local `state.json`, `history.json`, `webui.json`, `webui.log`. |
| `COLAB_VLM_IDLE_TIMEOUT` | `1500` | Remote watchdog idle timeout in seconds (25 min; keep default in normal use). |
| `COLAB_VLM_WATCHDOG_INTERVAL` | `60` | Remote watchdog polling interval in seconds. |
| `COLAB_VLM_NEW_TIMEOUT` | `90` | Timeout in seconds per `colab new` attempt before L4→T4 fallback. |
| `COLAB_VLM_UP_TIMEOUT` | `2400` | Overall local timeout in seconds for remote bootstrap polling. |
| `COLAB_VLM_HEALTH_TIMEOUT` | `900` | Remote wait timeout in seconds for `llama-server /health` HTTP 200. |
| `COLAB_VLM_COLAB` / `COLAB_CLI` | `colab` on `PATH` | Explicit path to the `colab` CLI executable. |

## 6. Platform & Runtime Caveats

- **L4 capacity fallback**: Colab backends can return HTTP 503 when L4 capacity is scarce; `up` (default `--gpu l4`) automatically falls back to `t4` after failure or `COLAB_VLM_NEW_TIMEOUT`.
- **Prebuilt `llama-server`**: Installed on the VM via `keypaa/llamaup` (`--no-rc`) to `/root/.local/bin/llama-server`. Launched with `-ngl 99 -c 8192 --jinja` plus `--reasoning-budget 0` and `--log-requests` when advertised by `--help`.
- **`colab exec` avoided**: `colab exec` can hang on Windows; all remote execution uses `colab ssh` + `colab upload` (`scripts/remote_bundle.py`).
- **Windows PID liveness**: `os.kill(pid, 0)` on Windows maps to `TerminateProcess` in Python; `scripts/cpr/tunnel.py` uses `ctypes` `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` + `GetExitCodeProcess` instead.
- **Windows SSH quirks**: `_ssh_null_device()` detects MSYS/Cygwin OpenSSH (`msys-2.0.dll` / `cygwin1.dll`) and passes `/dev/null` instead of `nul` (which MSYS treats as a regular file); `_proxy_command_string()` converts backslashes to forward slashes so Git-for-Windows bash does not eat path separators.
- **SSH key selection & passphrases**: `webui` checks `~/.ssh/id_ed25519` then `~/.ssh/id_ecdsa` (matching `colab ssh`). Because the tunnel runs with `BatchMode=yes`, passphrase-protected keys must be loaded into `ssh-agent` beforehand.
- **Image preparation**: With `Pillow` installed, images are converted to RGB JPEG (alpha composited onto white, long edge capped at 1536 px, smaller images never upscaled). Without `Pillow`, the original file is uploaded unchanged.
