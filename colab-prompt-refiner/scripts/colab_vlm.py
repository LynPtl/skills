#!/usr/bin/env python3
"""colab-prompt-refiner CLI: headless llama-server VLM on Google Colab via Colab CLI.

Subcommands:
  up     [--gpu l4|t4|a100] [--no-vision]
  ask    [--image PATH] [--reset] [--remix] "<instruction>"
  idea   [--count N] [--theme TEXT] [--from-draft ID] [--save|--no-save]
  draft  list | get <ID> | copy <ID>
  webui  [--port N] [--open] | --stop (alias: webui stop)
  status
  down

stdout carries only pure results (prompt wrapped in <<<PROMPT_START>>>/<<<PROMPT_END>>>
or human-readable summaries); all progress and diagnostics go to stderr.
Everything is resolved relative to the skill root (parent of this script's dir).
"""

from __future__ import annotations

import argparse
import base64
import copy
import datetime
import glob
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(SKILL_ROOT, "assets")
DRAFTS_DIR = os.path.join(SKILL_ROOT, "drafts")
RUNTIME_DIR = os.path.join(SKILL_ROOT, ".runtime")
STATE_PATH = os.path.join(RUNTIME_DIR, "state.json")
HISTORY_PATH = os.path.join(RUNTIME_DIR, "history.json")
WEBUI_PATH = os.path.join(RUNTIME_DIR, "webui.json")
WEBUI_LOG_PATH = os.path.join(RUNTIME_DIR, "webui.log")

DEFAULT_SESSION = os.environ.get("COLAB_VLM_SESSION", "vlm")
DEFAULT_PORT = 9931
DEFAULT_WEBUI_PORT = 9931
DEFAULT_IDLE_TIMEOUT = 1500          # 25 minutes
DEFAULT_WATCHDOG_INTERVAL = 60       # seconds
DEFAULT_HEALTH_TIMEOUT = 900         # seconds to wait for llama-server /health
DEFAULT_UP_TIMEOUT = 2400            # seconds for whole remote bootstrap
DEFAULT_NEW_TIMEOUT = 90             # seconds per `colab new` attempt
DEFAULT_MAX_HISTORY_MESSAGES = 12    # 6 turns, first turn always preserved
MAX_IMAGE_EDGE = 1536
REMOTE_DIR = "/content/cpr"
REMOTE_BUNDLE_PATH = REMOTE_DIR + "/remote_bundle.py"
MARK_START = "<<<CPR_JSON_START>>>"
MARK_END = "<<<CPR_JSON_END>>>"

MODEL_SPECS = {
    # gpu tier -> HF repo + quant keyword; filenames are resolved dynamically via list_repo_files()
    "l4": {"repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF", "quant": "Q4_K_M"},
    "a100": {"repo": "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF", "quant": "IQ4_XS"},
    "t4": {"repo": "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive", "quant": "Q4_K_M"},
}
DICE_DIMS = ["framing", "setting", "lighting", "texture_state", "action_mood", "medium"]
IDEA_MUTATION_DIRECTIONS = [
    "换机位 (change camera framing / angle / lens perspective while keeping the subject)",
    "换材质服饰 (change wardrobe, fabric, materials and surface textures)",
    "拉高情绪张力 (heighten emotional tension, gaze and body language)",
    "改环境光影 (change environment, time of day and lighting design)",
    "转视频运镜 (turn into a cinematic video-still with a dynamic camera move)",
]

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[colab_vlm] {msg}", file=sys.stderr, flush=True)


def die(msg: str, code: int = 2) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def iso_now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path: str, obj) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))


def tail_text(text: str, n: int = 400) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else "..." + text[-n:]


# ---------------------------------------------------------------------------
# Colab CLI wrapper
# ---------------------------------------------------------------------------

def resolve_colab_cmd() -> list[str]:
    cand = os.environ.get("COLAB_VLM_COLAB") or os.environ.get("COLAB_CLI") or shutil.which("colab") or "colab"
    if os.name == "nt" and cand.lower().endswith((".cmd", ".bat")):
        return ["cmd.exe", "/c", cand]
    return [cand]


def kill_tree(pid: int) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(pid, 9)
    except Exception:
        try:
            os.kill(pid, 9)
        except Exception:
            pass


def run_colab(args: list[str], timeout: float | None = None, stdin_text: str | None = None) -> subprocess.CompletedProcess:
    cmd = resolve_colab_cmd() + args
    if timeout is None:
        return subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            input=stdin_text, timeout=600,
        )
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace",
    )
    try:
        out, err = proc.communicate(input=stdin_text, timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        try:
            proc.communicate(timeout=3)
        except Exception:
            pass
        raise


def ssh_run(session: str, remote_args: list[str], timeout: float = 120, force: bool = False) -> subprocess.CompletedProcess:
    args = ["ssh"]
    if force:
        args.append("--force")
    args += ["-s", session, "--"] + list(remote_args)
    return run_colab(args, timeout=timeout)


def extract_sentinel_json(text: str):
    if not text:
        return None
    m = re.search(
        re.escape(MARK_START) + r"\s*(\{.*\})\s*" + re.escape(MARK_END),
        text, re.S,
    )
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except Exception:
        return None


def ssh_json(session: str, remote_args: list[str], timeout: float = 120, retries: int = 2) -> dict:
    last_err = ""
    for attempt in range(retries + 1):
        try:
            res = ssh_run(session, remote_args, timeout=timeout, force=attempt > 0)
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout}s"
            res = None
        if res is not None:
            obj = extract_sentinel_json((res.stdout or "") + "\n" + (res.stderr or ""))
            if obj is not None:
                return obj
            last_err = f"rc={res.returncode} stdout={tail_text(res.stdout, 300)!r} stderr={tail_text(res.stderr, 300)!r}"
        if attempt < retries:
            log(f"ssh retry {attempt + 1}/{retries} with --force: {tail_text(last_err, 200)}")
            time.sleep(3)
    raise RuntimeError(f"remote command failed ({' '.join(remote_args)}): {last_err}")


def upload_file(session: str, local_path: str, remote_path: str) -> None:
    res = run_colab(["upload", "-s", session, local_path, remote_path], timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"colab upload failed rc={res.returncode}: {tail_text(res.stdout + res.stderr, 400)}")


def parse_sessions(text: str) -> list[dict]:
    text = strip_ansi(text or "")
    items = []
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*([^|]+)", line)
        if m:
            items.append({"name": m.group(1), "id": m.group(2), "hardware": m.group(3).strip()})
    return items


def parse_usage(text: str) -> dict:
    text = strip_ansi(text or "")
    out = {"balance": None, "rate": None, "active": None}
    m = re.search(r"Current balance:\s*([0-9.]+)", text)
    if m:
        out["balance"] = float(m.group(1))
    m = re.search(r"Usage rate:\s*([0-9.]+)/hr", text)
    if m:
        out["rate"] = float(m.group(1))
    m = re.search(r"Active assignments:\s*(\d+)", text)
    if m:
        out["active"] = int(m.group(1))
    return out


def list_sessions() -> list[dict]:
    try:
        res = run_colab(["sessions"], timeout=90)
    except subprocess.TimeoutExpired:
        log("`colab sessions` timed out")
        return []
    return parse_sessions((res.stdout or "") + "\n" + (res.stderr or ""))


def get_usage() -> dict:
    try:
        res = run_colab(["usage"], timeout=90)
    except subprocess.TimeoutExpired:
        return {}
    return parse_usage((res.stdout or "") + "\n" + (res.stderr or ""))


def get_balance() -> float | None:
    return get_usage().get("balance")


def load_state() -> dict | None:
    st = read_json(STATE_PATH)
    return st if isinstance(st, dict) else None


def require_state() -> dict:
    st = load_state()
    if not st or not st.get("session"):
        die("未发现运行中的 Colab VLM 会话（.runtime/state.json 不存在）。请先运行 `python scripts/colab_vlm.py up`。")
    return st


# ---------------------------------------------------------------------------
# Local WebUI tunnel (ssh -L over `colab ssh --proxy-mode`)
# ---------------------------------------------------------------------------

def local_pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except Exception:
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        # NEVER use os.kill(pid, 0) on Windows: Python maps it to TerminateProcess.
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def http_get(url: str, timeout: float = 3) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        return e.code, body
    except Exception as e:
        return 0, repr(e)


def port_in_use(host: str, port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        s.connect((host, int(port)))
        return True
    except OSError:
        return False
    finally:
        s.close()


def choose_webui_port(requested: int | None) -> int:
    if requested is not None:
        requested = int(requested)
        if not (1 <= requested <= 65535):
            die("--port must be between 1 and 65535")
        if port_in_use("127.0.0.1", requested):
            die(f"本地端口 {requested} 已被占用；换一个端口或省略 --port 自动选择空闲端口。")
        return requested
    if not port_in_use("127.0.0.1", DEFAULT_WEBUI_PORT):
        return DEFAULT_WEBUI_PORT
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def _colab_ssh_key_args() -> list[str]:
    ssh_dir = os.path.join(os.path.expanduser("~"), ".ssh")
    for name in ("id_ed25519", "id_ecdsa"):
        priv = os.path.join(ssh_dir, name)
        if os.path.isfile(priv):
            return ["-i", priv]
    return []


def _ssh_null_device() -> str:
    # Native Windows OpenSSH wants `nul`, but MSYS/Cygwin ssh (Git for
    # Windows) treats `nul` as a regular file and writes ./nul. Same detection
    # the colab CLI uses in _ssh_null_device().
    if os.name != "nt":
        return os.devnull
    ssh_path = shutil.which("ssh")
    if ssh_path:
        bin_dir = os.path.dirname(ssh_path)
        if any(os.path.exists(os.path.join(bin_dir, d)) for d in ("msys-2.0.dll", "cygwin1.dll")):
            return "/dev/null"
    return os.devnull


def _proxy_command_string(session: str) -> str:
    argv = resolve_colab_cmd() + ["ssh", "--proxy-mode", "-s", session]
    if os.name == "nt":
        # Git for Windows' ssh runs ProxyCommand through bash, which eats
        # unquoted backslashes; forward slashes work for cmd.exe too.
        parts = []
        for a in argv:
            a = a.replace("\\", "/")
            if not a or any(ch in a for ch in ' \t"'):
                a = '"' + a.replace('"', '\\"') + '"'
            parts.append(a)
        return " ".join(parts)
    return shlex.join(argv)


def build_tunnel_cmd(session: str, local_port: int) -> list[str]:
    proxy = _proxy_command_string(session)
    cmd = [
        "ssh", "-N",
        "-L", f"127.0.0.1:{local_port}:127.0.0.1:{DEFAULT_PORT}",
        "-o", f"ProxyCommand={proxy}",
        "-o", "StrictHostKeyChecking=no",
        "-o", f"UserKnownHostsFile={_ssh_null_device()}",
        "-o", "LogLevel=ERROR",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
    ]
    key_args = _colab_ssh_key_args()
    if key_args:
        cmd += key_args + ["-o", "IdentitiesOnly=yes"]
    cmd.append("root@colab-runtime")
    return cmd


def wait_tunnel_ready(pid: int, port: int, timeout: float = 45) -> tuple[bool, str]:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        if not local_pid_alive(pid):
            return False, "ssh exited"
        code, body = http_get(f"http://127.0.0.1:{port}/health", timeout=2)
        if code == 200:
            return True, body
        if code:
            last = f"HTTP {code}: {tail_text(body, 160)}"
        else:
            last = body
        time.sleep(0.5)
    return False, last or "timeout"


def active_webui_tunnel() -> dict | None:
    rec = read_json(WEBUI_PATH)
    if not isinstance(rec, dict):
        return None
    try:
        pid = int(rec.get("pid") or 0)
        port = int(rec.get("port") or 0)
    except Exception:
        return None
    if not pid or not port or not local_pid_alive(pid):
        return None
    rec["pid"] = pid
    rec["port"] = port
    return rec


def stop_webui_tunnel() -> dict | None:
    rec = read_json(WEBUI_PATH)
    if not isinstance(rec, dict):
        rec = None
    if rec:
        try:
            pid = int(rec.get("pid") or 0)
        except Exception:
            pid = 0
        if pid and local_pid_alive(pid):
            kill_tree(pid)
            deadline = time.time() + 5
            while time.time() < deadline and local_pid_alive(pid):
                time.sleep(0.2)
            if local_pid_alive(pid):
                kill_tree(pid)
                time.sleep(0.5)
    for path in (WEBUI_PATH, WEBUI_LOG_PATH):
        try:
            os.remove(path)
        except OSError:
            pass
    return rec


def call_infer_tunnel(port: int, messages: list[dict], params: dict, image_path: str | None = None, timeout: int = 900) -> dict:
    msgs = copy.deepcopy(messages)
    if image_path:
        with open(image_path, "rb") as f:
            raw = f.read()
        mime = "image/png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
        data_uri = "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii"))
        for m in reversed(msgs):
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                m["content"] = [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": m["content"]},
                ]
                break
    body = {
        "model": "local",
        "messages": msgs,
        "stream": False,
        "temperature": params.get("temperature", 0.35),
        "top_p": params.get("top_p", 0.85),
        "min_p": params.get("min_p", 0.05),
        "max_tokens": int(params.get("max_tokens", 1024)),
    }
    for k in ("presence_penalty", "frequency_penalty", "repeat_penalty", "seed"):
        if params.get(k) is not None:
            body[k] = params[k]
    if params.get("no_think", True):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw_resp = r.read().decode("utf-8", "replace")
            status = r.status
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", "replace")
        except Exception:
            pass
        raise RuntimeError(f"webui tunnel inference failed HTTP {e.code}: {tail_text(err_body, 1000)}")
    elapsed = time.time() - t0
    data = json.loads(raw_resp)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        raw_content = "".join(p.get("text", "") for p in raw_content if isinstance(p, dict))
    reasoning = msg.get("reasoning_content") or ""
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, ensure_ascii=False)
    return {
        "ok": True,
        "status": status,
        "content": strip_thinking(raw_content or ""),
        "content_raw_len": len(raw_content or ""),
        "reasoning_len": len(reasoning),
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage"),
        "timings": data.get("timings"),
        "elapsed_s": round(elapsed, 2),
        "via": "webui-tunnel",
    }


def _open_browser(url: str) -> None:
    try:
        import webbrowser
        if not webbrowser.open(url):
            log(f"could not open a browser automatically; open {url} manually")
    except Exception as e:
        log(f"browser open failed: {e}; open {url} manually")


def cmd_webui(args: argparse.Namespace) -> None:
    action = "stop" if getattr(args, "stop", False) or getattr(args, "action", None) == "stop" else "start"
    if action == "stop":
        rec = stop_webui_tunnel()
        if rec and rec.get("pid"):
            print(f"WEBUI_STOPPED pid={rec.get('pid')} port={rec.get('port')}")
        else:
            print("WEBUI_NOT_RUNNING")
        return
    state = require_state()
    session = state.get("session") or DEFAULT_SESSION
    sessions = list_sessions()
    if not any(s["name"] == session for s in sessions):
        die(f"Colab 会话 '{session}' 不在活动会话列表中（可能已被看门狗释放）；请先运行 `up`。")
    rec = read_json(WEBUI_PATH)
    if isinstance(rec, dict) and rec.get("pid") and local_pid_alive(rec.get("pid")):
        port = int(rec.get("port") or DEFAULT_WEBUI_PORT)
        if args.port is not None and int(args.port) != port:
            die(f"webui 隧道已在端口 {port} 运行（pid {rec['pid']}）；如需换端口请先运行 `webui --stop`。")
        url = f"http://127.0.0.1:{port}"
        log(f"reusing existing webui tunnel pid={rec['pid']} port={port}")
        print(url)
        if args.open:
            _open_browser(url)
        return
    if os.path.exists(WEBUI_PATH):
        stop_webui_tunnel()
    port = choose_webui_port(args.port)
    cmd = build_tunnel_cmd(session, port)
    log(f"starting ssh local forward 127.0.0.1:{port} -> 127.0.0.1:{DEFAULT_PORT} (session={session})")
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    log_fh = open(WEBUI_LOG_PATH, "wb")
    kwargs = dict(stdin=subprocess.DEVNULL, stdout=log_fh, stderr=subprocess.STDOUT, close_fds=True)
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **kwargs)
    except FileNotFoundError:
        log_fh.close()
        die("未找到 `ssh` 客户端（OpenSSH）。请先安装 OpenSSH 并确保 `ssh` 在 PATH 中。")
    log_fh.close()
    rec = {
        "pid": proc.pid,
        "port": port,
        "url": f"http://127.0.0.1:{port}",
        "remote_port": DEFAULT_PORT,
        "session": session,
        "started_at": time.time(),
        "started_at_iso": iso_now(),
        "log": WEBUI_LOG_PATH,
    }
    atomic_write_json(WEBUI_PATH, rec)
    ok, detail = wait_tunnel_ready(proc.pid, port, timeout=45)
    if not ok:
        try:
            log_tail = tail_text(read_text(WEBUI_LOG_PATH), 600)
        except Exception:
            log_tail = ""
        kill_tree(proc.pid)
        for path in (WEBUI_PATH, WEBUI_LOG_PATH):
            try:
                os.remove(path)
            except OSError:
                pass
        die(f"webui 隧道启动失败（pid {proc.pid}: {detail}）；ssh 日志: {log_tail or '(empty)'}")
    log(f"webui tunnel ready pid={proc.pid} port={port} health={tail_text(detail, 120)}")
    print(rec["url"])
    if args.open:
        _open_browser(rec["url"])


# ---------------------------------------------------------------------------
# Embedded remote bundle (uploaded to /content/cpr/remote_bundle.py on the Colab VM)
# ---------------------------------------------------------------------------

REMOTE_BUNDLE = r'''#!/usr/bin/env python3
# Remote helper for colab-prompt-refiner. Modes: up-launch, up, up-status, infer, watchdog, status, down
import argparse
import base64
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request

CPR_DIR = "/content/cpr"
BUNDLE_PATH = os.path.abspath(__file__)
LAST_ACTIVITY = "/tmp/last_activity"
FIFO_MARKER = "/tmp/cpr_watchdog_fired.json"
PORT = 9931
MARK_START = "<<<CPR_JSON_START>>>"
MARK_END = "<<<CPR_JSON_END>>>"


def emit_json(obj):
    sys.stdout.write(MARK_START + "\n" + json.dumps(obj, ensure_ascii=False) + "\n" + MARK_END + "\n")
    sys.stdout.flush()


def atomic_write(path, text):
    tmp = path + ".%d.tmp" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def tail_lines(path, n=8, max_len=240):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except Exception:
        return []
    return [ln[:max_len] for ln in lines[-n:]]


def touch_activity():
    atomic_write(LAST_ACTIVITY, "%.3f\n" % time.time())


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def read_pid(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except Exception:
        return None


def scan_procs():
    procs = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid():
            continue
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                raw = f.read()
            args = [a.decode("utf-8", "replace") for a in raw.split(b"\x00") if a]
            if args:
                procs.append((pid, args))
        except Exception:
            pass
    return procs


def kill_proc(pid, sig, timeout=3.0):
    try:
        os.kill(pid, sig)
    except Exception:
        return False
    end = time.time() + timeout
    while time.time() < end:
        if not pid_alive(pid):
            return True
        time.sleep(0.2)
    try:
        os.kill(pid, signal.SIGKILL)
    except Exception:
        pass
    time.sleep(0.2)
    return not pid_alive(pid)


def kill_matching(pred, label):
    killed = []
    for pid, args in scan_procs():
        try:
            if pred(pid, args):
                if kill_proc(pid, signal.SIGTERM):
                    killed.append(pid)
        except Exception:
            pass
    return killed


def detach_kwargs():
    def _ignore_hup():
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    return {
        "stdin": subprocess.DEVNULL,
        "start_new_session": True,
        "close_fds": True,
        "preexec_fn": _ignore_hup,
    }


# ---------------- up ----------------

def write_status(stage, ok=False, error=None, summary=None):
    data = {"stage": stage, "ok": bool(ok), "ts": time.time()}
    if error:
        data["error"] = error
    if summary is not None:
        data["summary"] = summary
    try:
        atomic_write(os.path.join(CPR_DIR, "up_status.json"), json.dumps(data, ensure_ascii=False))
    except Exception:
        pass


def cmd_up_launch(args):
    os.makedirs(CPR_DIR, exist_ok=True)
    try:
        os.remove(os.path.join(CPR_DIR, "up_status.json"))
    except FileNotFoundError:
        pass
    log_path = os.path.join(CPR_DIR, "up.log")
    log_fh = open(log_path, "ab", buffering=0)
    env = os.environ.copy()
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    proc = subprocess.Popen(
        [sys.executable, BUNDLE_PATH, "up", "--config", args.config],
        stdout=log_fh, stderr=subprocess.STDOUT, env=env, **detach_kwargs()
    )
    emit_json({"ok": True, "pid": proc.pid, "log": log_path})


def cmd_up_status(args):
    st = read_json(os.path.join(CPR_DIR, "up_status.json"), {"stage": "starting", "ok": False, "ts": time.time()})
    if not isinstance(st, dict):
        st = {"stage": "starting", "ok": False}
    st["log_tail"] = tail_lines(os.path.join(CPR_DIR, "up.log"), 8, 240)
    emit_json(st)


def select_model_files(files, sizes, quant, need_mmproj):
    # files: list of repo paths (from HfApi.list_repo_files); sizes: dict path->bytes (may be empty)
    quant_l = quant.lower()
    ggufs = [p for p in files if p.lower().endswith(".gguf")]
    split_re = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)

    def base_name(p):
        return os.path.basename(p)

    main_cands = [p for p in ggufs if "mmproj" not in p.lower() and quant_l in base_name(p).lower()]
    groups = {}
    for p in main_cands:
        m = split_re.search(p)
        if m:
            base = p[:m.start()]
            idx, total = int(m.group(1)), int(m.group(2))
            g = groups.setdefault(base, {"parts": {}, "total": total})
            g["parts"][idx] = p
        else:
            groups.setdefault(p, {"single": p})
    valid = []
    for base, g in groups.items():
        if "single" in g:
            valid.append(([g["single"]], base))
        else:
            total = g.get("total", 0)
            if total and all(i in g["parts"] for i in range(1, total + 1)):
                valid.append(([g["parts"][i] for i in range(1, total + 1)], base))
    if not valid:
        raise RuntimeError("no complete GGUF matching quant %r (mmproj candidates ignored) in files: %s" % (quant, [base_name(p) for p in ggufs][:40]))
    valid.sort(key=lambda x: (len(x[0]), len(base_name(x[0][0])), x[1].lower()))
    main_parts = valid[0][0]

    mmproj = None
    if need_mmproj:
        cands = [p for p in ggufs if "mmproj" in p.lower()]
        if not cands:
            raise RuntimeError("no mmproj*.gguf found in repo; use --no-vision to run text-only")

        def mm_score(p):
            name = base_name(p).lower()
            is_split = 1 if split_re.search(p) else 0
            if "bf16" in name or "f16" in name or "fp16" in name:
                pref = 0
            elif "q8" in name:
                pref = 1
            elif "q6" in name or "q5" in name or "q4" in name:
                pref = 2
            else:
                pref = 3
            # prefer single-file f16/bf16, shorter path, then larger
            return (is_split, pref, len(p), -int(sizes.get(p, 0)), p.lower())

        cands.sort(key=mm_score)
        mmproj = cands[0]
    return main_parts, mmproj


def ensure_hf():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        log_up("installing huggingface_hub")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    import huggingface_hub
    return huggingface_hub


def log_up(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)


def ensure_llama_server():
    home = os.path.expanduser("~")
    lp = os.path.join(home, ".local", "bin", "llama-server")
    if os.path.isfile(lp) and os.access(lp, os.X_OK):
        log_up("llama-server already installed: " + lp)
        return lp
    log_up("installing prebuilt llama.cpp CUDA binary via keypaa/llamaup (~1.2 GB)")
    for tool in ("curl", "bash", "tar"):
        if shutil.which(tool) is None:
            raise RuntimeError("required tool missing on VM: " + tool)
    if shutil.which("jq") is None:
        log_up("jq missing; installing via apt-get")
        subprocess.run(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq jq"], timeout=300)
    cmd = "set -o pipefail; curl -fsSL https://raw.githubusercontent.com/keypaa/llamaup/main/install.sh | bash -s -- --no-rc"
    t0 = time.time()
    res = subprocess.run(["bash", "-lc", cmd], timeout=900)
    if res.returncode != 0 or not (os.path.isfile(lp) and os.access(lp, os.X_OK)):
        raise RuntimeError("llamaup install failed rc=%s; binary %s present=%s" % (res.returncode, lp, os.path.isfile(lp)))
    log_up("llamaup installed in %.1fs -> %s" % (time.time() - t0, lp))
    return lp


def check_health():
    url = "http://127.0.0.1:%d/health" % PORT
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        return e.code, body
    except Exception as e:
        return 0, repr(e)


def nvidia_smi():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20
        )
        return (r.stdout or r.stderr or "").strip()
    except Exception as e:
        return "nvidia-smi failed: %r" % e


def cmd_up(args):
    cfg = read_json(args.config)
    if not isinstance(cfg, dict):
        raise RuntimeError("cannot read up config: " + args.config)
    t_start = time.time()
    timings = {}
    try:
        write_status("prep")
        log_up("remote up started; cfg=" + json.dumps(cfg, ensure_ascii=False))
        os.makedirs(CPR_DIR, exist_ok=True)
        model_root = "/content/models"
        os.makedirs(model_root, exist_ok=True)
        for old in glob.glob("/tmp/cpr_*"):
            try:
                os.remove(old)
            except Exception:
                pass
        # stop any leftover server/watchdog from an earlier run on this VM
        kill_matching(lambda pid, a: any("llama-server" in x for x in a[:2]), "llama-server")
        kill_matching(lambda pid, a: any("remote_bundle.py" in x for x in a) and "watchdog" in a, "watchdog")

        write_status("deps")
        t0 = time.time()
        hf = ensure_hf()
        log_up("huggingface_hub %s ready" % getattr(hf, "__version__", "?"))
        timings["deps_s"] = round(time.time() - t0, 1)

        write_status("llamaup")
        t0 = time.time()
        server_bin = ensure_llama_server()
        timings["llamaup_s"] = round(time.time() - t0, 1)
        try:
            vr = subprocess.run([server_bin, "--version"], capture_output=True, text=True, timeout=30)
            version_line = ((vr.stdout or "") + " " + (vr.stderr or "")).strip().splitlines()[0] if (vr.stdout or vr.stderr) else "?"
        except Exception as e:
            version_line = "version check failed: %r" % e
        log_up("llama-server version: " + version_line)

        write_status("resolve")
        repo = cfg["repo"]
        quant = cfg["quant"]
        need_mmproj = not bool(cfg.get("no_vision"))
        api = hf.HfApi()
        log_up("listing repo files: " + repo)
        files = api.list_repo_files(repo_id=repo)
        sizes = {}
        try:
            for item in api.list_repo_tree(repo_id=repo, recursive=True):
                p = getattr(item, "path", None)
                s = getattr(item, "size", None)
                if p is not None and s is not None:
                    sizes[p] = int(s)
        except Exception as e:
            log_up("size listing unavailable (%r); continuing without sizes" % e)
        main_parts, mmproj = select_model_files(files, sizes, quant, need_mmproj)
        log_up("selected model files: %s" % ", ".join(main_parts))
        if mmproj:
            log_up("selected mmproj: %s" % mmproj)
        else:
            log_up("no mmproj (text-only mode)")

        write_status("download")
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", repo.split("/")[-1])
        model_dir = os.path.join(model_root, slug)
        os.makedirs(model_dir, exist_ok=True)
        t0 = time.time()
        local_paths = []
        for rel in main_parts + ([mmproj] if mmproj else []):
            expected = sizes.get(rel, 0)
            target = os.path.join(model_dir, rel)
            if os.path.isfile(target) and (expected == 0 or os.path.getsize(target) == expected):
                log_up("reuse existing %s (%.2f GB)" % (rel, os.path.getsize(target) / 1e9))
                local_paths.append(target)
                continue
            write_status("download:" + os.path.basename(rel))
            log_up("download start %s (%.2f GB)" % (rel, expected / 1e9 if expected else 0))
            try:
                os.remove(target)
            except FileNotFoundError:
                pass
            tf = time.time()
            got = hf.hf_hub_download(repo_id=repo, filename=rel, local_dir=model_dir)
            actual = os.path.getsize(got) if os.path.isfile(got) else 0
            if expected and actual != expected:
                raise RuntimeError("size mismatch for %s: got %d expected %d" % (rel, actual, expected))
            log_up("download done %s in %.1fs (%.2f GB)" % (rel, time.time() - tf, actual / 1e9))
            local_paths.append(got)
        timings["download_s"] = round(time.time() - t0, 1)
        main_local = local_paths[0]
        mmproj_local = local_paths[-1] if mmproj else None
        if mmproj and len(local_paths) < 2:
            raise RuntimeError("internal error: mmproj path missing")

        write_status("start_server")
        idle_timeout = int(cfg.get("idle_timeout", 1500))
        watchdog_interval = int(cfg.get("watchdog_interval", 60))
        server_cfg = {
            "repo": repo, "quant": quant, "model_path": main_local, "model_files": local_paths[:len(main_parts)],
            "mmproj_path": mmproj_local, "vision": bool(mmproj_local), "port": PORT,
            "idle_timeout": idle_timeout, "watchdog_interval": watchdog_interval, "server_bin": server_bin,
            "started_at": time.time(),
        }
        atomic_write(os.path.join(CPR_DIR, "server_config.json"), json.dumps(server_cfg, ensure_ascii=False, indent=2))

        # kill leftovers again right before start
        kill_matching(lambda pid, a: any("llama-server" in x for x in a[:2]), "llama-server")
        kill_matching(lambda pid, a: any("remote_bundle.py" in x for x in a) and "watchdog" in a, "watchdog")
        for pidf in ("llama-server.pid", "watchdog.pid"):
            try:
                os.remove(os.path.join(CPR_DIR, pidf))
            except FileNotFoundError:
                pass

        # detect optional flags in this llama-server build
        try:
            hr = subprocess.run([server_bin, "--help"], capture_output=True, text=True, timeout=30)
            help_text = (hr.stdout or "") + (hr.stderr or "")
        except Exception:
            help_text = ""
        extra_flags = []
        if "--reasoning-budget" in help_text:
            extra_flags += ["--reasoning-budget", "0"]
        if "--log-requests" in help_text:
            # llama-server only logs per-request lines when this flag is on;
            # the watchdog uses llama-server.log mtime to count WebUI traffic.
            extra_flags += ["--log-requests"]
        cmd = [server_bin, "-m", main_local]
        if mmproj_local:
            cmd += ["--mmproj", mmproj_local]
        cmd += ["--host", "127.0.0.1", "--port", str(PORT), "-ngl", "99", "-c", "8192", "--jinja"] + extra_flags
        log_up("starting llama-server: " + " ".join(cmd))
        server_log = os.path.join(CPR_DIR, "llama-server.log")
        with open(server_log, "wb"):
            pass
        server_log_fh = open(server_log, "ab", buffering=0)
        t0 = time.time()
        srv = subprocess.Popen(
            cmd, stdout=server_log_fh, stderr=subprocess.STDOUT,
            env=dict(os.environ, HF_XET_HIGH_PERFORMANCE="1"), **detach_kwargs()
        )
        atomic_write(os.path.join(CPR_DIR, "llama-server.pid"), str(srv.pid))
        touch_activity()

        # detached remote idle watchdog
        wd_env = os.environ.copy()
        wd_env["COLAB_VLM_WATCHDOG_LOCK"] = "1"
        wd = subprocess.Popen(
            [sys.executable, BUNDLE_PATH, "watchdog", "--idle-timeout", str(idle_timeout), "--interval", str(watchdog_interval)],
            env=wd_env, **detach_kwargs()
        )
        atomic_write(os.path.join(CPR_DIR, "watchdog.pid"), str(wd.pid))
        log_up("llama-server pid=%d; watchdog pid=%d (idle_timeout=%ds interval=%ds)" % (srv.pid, wd.pid, idle_timeout, watchdog_interval))

        write_status("health")
        health_timeout = float(cfg.get("health_timeout", 900))
        deadline = time.time() + health_timeout
        last_report = 0.0
        health_body = ""
        while time.time() < deadline:
            if not pid_alive(srv.pid):
                raise RuntimeError("llama-server exited during startup (rc=%s); log tail:\n%s" % (
                    srv.poll(), "\n".join(tail_lines(server_log, 20, 300))))
            code, body = check_health()
            if code == 200:
                health_body = body
                break
            now = time.time()
            if now - last_report >= 10:
                last_report = now
                log_up("waiting for /health (elapsed=%.0fs, last_code=%s, body=%s)" % (now - t0, code, tail_lines_text(body, 120)))
            time.sleep(3)
        else:
            raise RuntimeError("llama-server /health not ready within %.0fs; log tail:\n%s" % (
                health_timeout, "\n".join(tail_lines(server_log, 20, 300))))
        timings["load_s"] = round(time.time() - t0, 1)
        touch_activity()

        try:
            log_lines = open(server_log, "r", encoding="utf-8", errors="replace").read().splitlines()
        except Exception:
            log_lines = []
        offload = [ln for ln in log_lines if ("offload" in ln.lower() or "cuda0" in ln.lower() or "using device" in ln.lower())]
        offload = [ln[:240] for ln in offload[:12]]
        smi = nvidia_smi()
        log_up("GPU: " + smi)
        log_up("health OK: " + health_body[:200])
        timings["total_s"] = round(time.time() - t_start, 1)
        summary = {
            "gpu_name": smi.split(",")[0].strip() if smi else "?",
            "nvidia_smi": smi,
            "repo": repo,
            "quant": quant,
            "model_files": local_paths[:len(main_parts)],
            "model_path": main_local,
            "mmproj_path": mmproj_local,
            "vision": bool(mmproj_local),
            "llama_pid": srv.pid,
            "watchdog_pid": wd.pid,
            "idle_timeout": idle_timeout,
            "watchdog_interval": watchdog_interval,
            "server_bin": server_bin,
            "llama_server_version": version_line,
            "extra_flags": extra_flags,
            "health": health_body[:300],
            "offload_lines": offload,
            "server_log_tail": tail_lines(server_log, 15, 240),
            "timings": timings,
        }
        write_status("done", ok=True, summary=summary)
        log_up("UP_DONE")
    except Exception as e:
        tb = traceback.format_exc()
        log_up("UP_FAILED: %s\n%s" % (e, tb))
        write_status("error", ok=False, error=str(e) + "\n" + "\n".join(tail_lines(os.path.join(CPR_DIR, "llama-server.log"), 8, 240)))
        sys.exit(1)


def tail_lines_text(s, n=120):
    s = (s or "").replace("\n", " ").strip()
    return s[:n]


# ---------------- infer ----------------

def clean_llm_text(text):
    if not isinstance(text, str):
        return ""
    t = re.sub(r"<\s*think\s*>.*?<\s*/\s*think\s*>", " ", text, flags=re.S | re.I)
    t = re.sub(r"<\s*/?\s*think\s*>", " ", t, flags=re.I)
    t = re.sub(r"<\|[^|>]*\|>", " ", t)
    return t.strip()


def cmd_infer(args):
    payload = read_json(args.payload)
    if not isinstance(payload, dict):
        emit_json({"ok": False, "error": "cannot read payload file: %s" % args.payload})
        return
    messages = payload.get("messages") or []
    params = payload.get("params") or {}
    image_path = payload.get("image_path")
    try:
        if image_path:
            with open(image_path, "rb") as f:
                raw = f.read()
            mime = "image/png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
            data_uri = "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii"))
            for m in reversed(messages):
                if m.get("role") == "user":
                    text = m.get("content") or ""
                    if isinstance(text, str):
                        m["content"] = [
                            {"type": "image_url", "image_url": {"url": data_uri}},
                            {"type": "text", "text": text},
                        ]
                    break
        body = {
            "model": "local",
            "messages": messages,
            "stream": False,
            "temperature": params.get("temperature", 0.35),
            "top_p": params.get("top_p", 0.85),
            "min_p": params.get("min_p", 0.05),
            "max_tokens": int(params.get("max_tokens", 1024)),
        }
        for k in ("presence_penalty", "frequency_penalty", "repeat_penalty", "seed"):
            if params.get(k) is not None:
                body[k] = params[k]
        if params.get("no_think", True):
            body["chat_template_kwargs"] = {"enable_thinking": False}
        touch_activity()
        req = urllib.request.Request(
            "http://127.0.0.1:%d/v1/chat/completions" % PORT,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                raw_resp = r.read().decode("utf-8", "replace")
                status = r.status
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", "replace")
            except Exception:
                pass
            touch_activity()
            emit_json({"ok": False, "status": e.code, "error": tail_lines_text(err_body, 2000), "elapsed_s": round(time.time() - t0, 2)})
            return
        elapsed = time.time() - t0
        touch_activity()
        data = json.loads(raw_resp)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            raw_content = "".join(p.get("text", "") for p in raw_content if isinstance(p, dict))
        reasoning = msg.get("reasoning_content") or ""
        if not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning, ensure_ascii=False)
        content = clean_llm_text(raw_content or "")
        out = {
            "ok": True,
            "status": status,
            "content": content,
            "content_raw_len": len(raw_content or ""),
            "reasoning_len": len(reasoning),
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage"),
            "timings": data.get("timings"),
            "elapsed_s": round(elapsed, 2),
        }
        emit_json(out)
    except Exception as e:
        emit_json({"ok": False, "error": "%s\n%s" % (e, traceback.format_exc()[-1200:])})


# ---------------- watchdog ----------------

def find_tbe_runtime_addr():
    # Detached ssh processes do NOT inherit TBE_RUNTIME_ADDR (it lives in the
    # kernel/VM init environment), so read it from /proc/1/environ or another
    # process environment before calling the VM-local runtime management API.
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if addr:
        return addr.strip()
    candidates = ["/proc/1/environ"]
    try:
        candidates += sorted(glob.glob("/proc/[0-9]*/environ"))
    except Exception:
        pass
    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except Exception:
            continue
        for kv in raw.split(b"\x00"):
            if kv.startswith(b"TBE_RUNTIME_ADDR="):
                return kv.split(b"=", 1)[1].decode("utf-8", "replace").strip()
    return None


def release_runtime(wlog):
    # The official release endpoint is a VM-local HTTP API:
    #   POST http://$TBE_RUNTIME_ADDR/unassign
    # (this is exactly what google.colab.runtime.unassign() calls internally).
    addr = find_tbe_runtime_addr()
    wlog("TBE_RUNTIME_ADDR=%r" % (addr,))
    if addr:
        url = "http://%s/unassign" % addr
        try:
            req = urllib.request.Request(url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=10) as r:
                body = r.read().decode("utf-8", "replace")[:200]
                wlog("POST %s -> status=%s body=%r" % (url, r.status, body))
                if r.status == 200:
                    time.sleep(20)
                    wlog("still alive 20s after /unassign; continuing fallback")
        except Exception as e:
            wlog("direct POST /unassign failed: %r" % (e,))
        try:
            os.environ["TBE_RUNTIME_ADDR"] = addr
            from google.colab import runtime  # type: ignore
            runtime.unassign()
            time.sleep(20)
        except Exception as e:
            wlog("google.colab.runtime.unassign() failed: %r" % (e,))
    # Last resort only: halting the VM without /unassign can leave the Colab
    # assignment burning CU in IDLE state (verified experimentally), so log it.
    for cmd in (["shutdown", "-h", "now"], ["poweroff"], ["systemctl", "poweroff"]):
        try:
            wlog("fallback trying " + " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            wlog("%s rc=%s out=%r err=%r" % (cmd[0], r.returncode, (r.stdout or "").strip()[:200], (r.stderr or "").strip()[:200]))
            if r.returncode == 0:
                return
        except Exception as e:
            wlog("%s failed: %r" % (cmd[0], e))
    try:
        wlog("fallback trying SIGTERM to PID 1")
        os.kill(1, signal.SIGTERM)
    except Exception as e:
        wlog("kill pid 1 failed: %r" % (e,))


def cmd_watchdog(args):
    idle_timeout = float(args.idle_timeout)
    interval = max(1.0, float(args.interval))
    log_path = os.path.join(CPR_DIR, "watchdog.log")

    def wlog(m):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + m
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    server_log = os.path.join(CPR_DIR, "llama-server.log")
    wlog("watchdog started pid=%d idle_timeout=%.0fs interval=%.0fs TBE_RUNTIME_ADDR=%r" % (os.getpid(), idle_timeout, interval, find_tbe_runtime_addr()))
    if not os.path.exists(LAST_ACTIVITY):
        touch_activity()
    while True:
        time.sleep(interval)
        now = time.time()
        try:
            with open(LAST_ACTIVITY, "r", encoding="utf-8") as f:
                last = float(f.read().strip())
        except Exception:
            try:
                last = os.path.getmtime(LAST_ACTIVITY)
            except Exception:
                last = now
                touch_activity()
        # WebUI chats hit llama-server directly and never touch /tmp/last_activity.
        # llama-server appends per-request timing lines to llama-server.log (by
        # default in build 13368; --log-requests is added on builds that gate it),
        # so the log's mtime is a reliable proxy for "someone is chatting in the WebUI".
        try:
            log_mtime = os.path.getmtime(server_log)
            if log_mtime > last:
                last = log_mtime
        except Exception:
            pass
        idle = now - last
        wlog("check idle=%.0fs timeout=%.0fs" % (idle, idle_timeout))
        if idle >= idle_timeout:
            wlog("IDLE_TIMEOUT_REACHED idle=%.0fs timeout=%.0fs -> releasing runtime" % (idle, idle_timeout))
            try:
                atomic_write(FIFO_MARKER, json.dumps({"ts": now, "idle": idle, "timeout": idle_timeout}))
            except Exception:
                pass
            release_runtime(wlog)
            wlog("release attempts finished; sleeping before retry")
            time.sleep(20)


# ---------------- status ----------------

def cmd_status(args):
    cfg = read_json(os.path.join(CPR_DIR, "server_config.json"), {}) or {}
    llama_pid = read_pid(os.path.join(CPR_DIR, "llama-server.pid"))
    wd_pid = read_pid(os.path.join(CPR_DIR, "watchdog.pid"))
    code, body = check_health()
    last = None
    try:
        with open(LAST_ACTIVITY, "r", encoding="utf-8") as f:
            last = float(f.read().strip())
    except Exception:
        pass
    out = {
        "ok": True,
        "health_code": code,
        "health_body": (body or "")[:400],
        "llama_pid": llama_pid,
        "llama_alive": pid_alive(llama_pid),
        "watchdog_pid": wd_pid,
        "watchdog_alive": pid_alive(wd_pid),
        "last_activity": last,
        "idle_seconds": round(time.time() - last, 1) if last else None,
        "gpu": nvidia_smi(),
        "server_config": {k: cfg.get(k) for k in ("repo", "quant", "model_path", "mmproj_path", "vision", "idle_timeout", "watchdog_interval", "started_at")},
        "server_log_tail": tail_lines(os.path.join(CPR_DIR, "llama-server.log"), 6, 240),
        "watchdog_log_tail": tail_lines(os.path.join(CPR_DIR, "watchdog.log"), 6, 240),
    }
    emit_json(out)


# ---------------- down ----------------

def cmd_down(args):
    killed = []
    removed = []
    llama_pid = read_pid(os.path.join(CPR_DIR, "llama-server.pid"))
    wd_pid = read_pid(os.path.join(CPR_DIR, "watchdog.pid"))
    # watchdog first so it cannot fire during shutdown
    for pid in ([wd_pid] if wd_pid else []):
        if pid_alive(pid) and kill_proc(pid, signal.SIGTERM):
            killed.append(pid)
    killed += kill_matching(lambda pid, a: any("remote_bundle.py" in x for x in a) and "watchdog" in a, "watchdog")
    for pid in ([llama_pid] if llama_pid else []):
        if pid_alive(pid) and kill_proc(pid, signal.SIGTERM):
            killed.append(pid)
    killed += kill_matching(lambda pid, a: any("llama-server" in x for x in a[:2]) and any("9931" in x for x in a), "llama-server")
    for path in glob.glob("/tmp/cpr_*"):
        try:
            os.remove(path)
            removed.append(path)
        except Exception:
            pass
    if os.path.isdir(CPR_DIR):
        try:
            shutil.rmtree(CPR_DIR, ignore_errors=True)
            removed.append(CPR_DIR)
        except Exception:
            pass
    emit_json({"ok": True, "killed": sorted(set(killed)), "removed": removed})


def main():
    ap = argparse.ArgumentParser(description="remote helper for colab-prompt-refiner")
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("up-launch")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_up_launch)
    p = sub.add_parser("up")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_up)
    p = sub.add_parser("up-status")
    p.set_defaults(func=cmd_up_status)
    p = sub.add_parser("infer")
    p.add_argument("--payload", required=True)
    p.set_defaults(func=cmd_infer)
    p = sub.add_parser("watchdog")
    p.add_argument("--idle-timeout", required=True)
    p.add_argument("--interval", required=True)
    p.set_defaults(func=cmd_watchdog)
    p = sub.add_parser("status")
    p.set_defaults(func=cmd_status)
    p = sub.add_parser("down")
    p.set_defaults(func=cmd_down)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Local prompt / text post-processing
# ---------------------------------------------------------------------------

def strip_thinking(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = re.sub(r"<\s*think\s*>.*?<\s*/\s*think\s*>", " ", text, flags=re.S | re.I)
    t = re.sub(r"<\s*/?\s*think\s*>", " ", t, flags=re.I)
    t = re.sub(r"<\|[^|>]*\|>", " ", t)
    return t.strip()


def clean_prompt_output(text: str) -> str:
    t = strip_thinking(text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    for _ in range(2):
        if len(t) >= 2 and t[0] == t[-1] and t[0] in ("'", '"'):
            t = t[1:-1].strip()
        if len(t) >= 2 and t[0] == "\u201c" and t[-1] == "\u201d":
            t = t[1:-1].strip()
    t = re.sub(r"^(?:(?:final\s+)?(?:english\s+)?prompt|answer)\s*:\s*", "", t, flags=re.I | re.M)
    t = re.sub(r"\s*\n+\s*", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def sanitize_json_controls(s: str) -> str:
    out = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
                out.append(ch)
            elif ch == "\\":
                esc = True
                out.append(ch)
            elif ch == '"':
                in_str = False
                out.append(ch)
            elif ch in "\n\r\t":
                out.append(" ")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def fix_trailing_commas(s: str) -> str:
    prev = None
    cur = s
    while cur != prev:
        prev = cur
        cur = re.sub(r",(\s*[\]}])", r"\1", cur)
    return cur


def normalize_idea_items(arr) -> list[dict]:
    out = []
    if not isinstance(arr, list):
        return out
    for x in arr:
        if not isinstance(x, dict):
            continue
        prompt = x.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        prompt = re.sub(r"\s*\n+\s*", " ", prompt.strip())
        prompt = strip_thinking(prompt)
        if not prompt:
            continue
        title = x.get("title_zh") or x.get("title") or ""
        title = str(title).strip().strip("\"'")
        if not title:
            title = prompt[:14]
        tags = x.get("tags") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in re.split(r"[,，;；]", tags) if t.strip()]
        if not isinstance(tags, list):
            tags = []
        tags = [str(t).strip() for t in tags if str(t).strip()][:5]
        out.append({"title_zh": title[:30], "tags": tags, "prompt": prompt})
    return out


def parse_idea_json(text: str) -> list[dict]:
    t = strip_thinking(text or "").strip()
    if not t:
        return []
    # strip markdown fences
    t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()

    candidates: list[str] = []
    start = t.find("[")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        candidates.append(t[start:i + 1])
                        break
        if not candidates:
            candidates.append(t[start:])
    if t.startswith("{"):
        candidates.append(t)
    if not candidates:
        candidates.append(t)

    for cand in candidates:
        tries = [cand, fix_trailing_commas(cand)]
        tries.append(sanitize_json_controls(fix_trailing_commas(cand)))
        for trial in tries:
            try:
                data = json.loads(trial)
            except Exception:
                continue
            if isinstance(data, dict):
                for key in ("ideas", "items", "results", "data"):
                    if isinstance(data.get(key), list):
                        items = normalize_idea_items(data[key])
                        if items:
                            return items
                if "title_zh" in data and "prompt" in data:
                    items = normalize_idea_items([data])
                    if items:
                        return items
            elif isinstance(data, list):
                items = normalize_idea_items(data)
                if items:
                    return items
    return []


# ---------------------------------------------------------------------------
# Remote bundle management
# ---------------------------------------------------------------------------

def ensure_remote_dir(session: str) -> None:
    res = ssh_run(session, ["mkdir", "-p", REMOTE_DIR], timeout=45)
    if res.returncode != 0:
        raise RuntimeError(f"cannot create {REMOTE_DIR}: {tail_text(res.stdout + res.stderr, 300)}")


def upload_remote_bundle(session: str) -> None:
    ensure_remote_dir(session)
    fd, tmp = tempfile.mkstemp(prefix="cpr_bundle_", suffix=".py")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(REMOTE_BUNDLE)
        upload_file(session, tmp, REMOTE_BUNDLE_PATH)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Image compression
# ---------------------------------------------------------------------------

def prepare_local_image(src: str) -> str:
    if not os.path.isfile(src):
        die(f"image not found: {src}")
    try:
        from PIL import Image
    except ImportError:
        log("Pillow not installed locally; uploading original image without compression")
        return src
    try:
        img = Image.open(src)
        img.load()
    except Exception as e:
        die(f"cannot open image {src}: {e}")
    if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    w, h = img.size
    long_edge = max(w, h)
    if long_edge > MAX_IMAGE_EDGE:
        scale = MAX_IMAGE_EDGE / float(long_edge)
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
    fd, tmp = tempfile.mkstemp(prefix="cpr_img_", suffix=".jpg")
    os.close(fd)
    img.save(tmp, "JPEG", quality=85, optimize=True)
    return tmp


# ---------------------------------------------------------------------------
# Remote inference call
# ---------------------------------------------------------------------------

def call_infer(session: str, messages: list[dict], params: dict, image_path: str | None = None, timeout: int = 900) -> dict:
    payload = {"messages": messages, "params": params}
    if image_path:
        payload["image_path"] = image_path
    fd, tmp = tempfile.mkstemp(prefix="cpr_payload_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        remote_payload = "/tmp/cpr_payload.json"
        upload_file(session, tmp, remote_payload)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    res = ssh_json(
        session,
        ["python3", REMOTE_BUNDLE_PATH, "infer", "--payload", remote_payload],
        timeout=timeout, retries=1,
    )
    if not res.get("ok"):
        err = res.get("error") or res
        raise RuntimeError(f"remote inference failed: {err}")
    return res


# ---------------------------------------------------------------------------
# Drafts / inspiration pool
# ---------------------------------------------------------------------------

def load_all_drafts() -> list[dict]:
    entries = []
    for path in sorted(glob.glob(os.path.join(DRAFTS_DIR, "*.jsonl"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception as e:
                        log(f"skip corrupt draft line {os.path.basename(path)}:{lineno}: {e}")
                        continue
                    if isinstance(obj, dict) and "id" in obj:
                        entries.append(obj)
        except Exception as e:
            log(f"cannot read drafts file {path}: {e}")
    entries.sort(key=lambda x: int(x.get("id", 0)))
    return entries


def find_draft(draft_id: int) -> dict:
    for e in load_all_drafts():
        if int(e.get("id", -1)) == draft_id:
            return e
    die(f"draft ID {draft_id} not found in {DRAFTS_DIR}")


def next_draft_id() -> int:
    ids = []
    for e in load_all_drafts():
        try:
            ids.append(int(e.get("id")))
        except Exception:
            pass
    return (max(ids) + 1) if ids else 1


def append_drafts(items: list[dict]) -> list[dict]:
    os.makedirs(DRAFTS_DIR, exist_ok=True)
    today = datetime.date.today().isoformat()
    path = os.path.join(DRAFTS_DIR, f"{today}.jsonl")
    start_id = next_draft_id()
    saved = []
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for i, item in enumerate(items):
            rec = {
                "id": start_id + i,
                "title_zh": item["title_zh"],
                "tags": item["tags"],
                "prompt": item["prompt"],
                "created_at": iso_now(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            saved.append(rec)
    return saved


def load_dice() -> dict:
    dice = read_json(os.path.join(ASSETS_DIR, "dice.json"))
    if not isinstance(dice, dict):
        die("assets/dice.json is missing or invalid JSON")
    for dim in DICE_DIMS:
        if not isinstance(dice.get(dim), list) or not dice[dim]:
            die(f"assets/dice.json missing non-empty dimension '{dim}'")
    return dice


def draw_random_seed(dice: dict) -> dict:
    return {dim: random.choice(dice[dim]) for dim in DICE_DIMS}


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def wait_ssh_ready(session: str, timeout: float = 240) -> None:
    t0 = time.time()
    attempt = 0
    while time.time() - t0 < timeout:
        attempt += 1
        try:
            res = ssh_run(session, ["echo", "CPR_READY"], timeout=45, force=attempt > 1)
        except subprocess.TimeoutExpired:
            res = None
        if res is not None and res.returncode == 0 and "CPR_READY" in (res.stdout or ""):
            log(f"SSH ready in {time.time() - t0:.1f}s")
            return
        time.sleep(5)
    raise RuntimeError(f"SSH not ready for session '{session}' within {timeout:.0f}s")


def create_session(session: str, requested_gpu: str) -> str:
    timeout = float(os.environ.get("COLAB_VLM_NEW_TIMEOUT", DEFAULT_NEW_TIMEOUT))
    attempts = [requested_gpu]
    if requested_gpu == "l4":
        attempts.append("t4")
    last_err = ""
    for gpu in attempts:
        log(f"requesting Colab session '{session}' with GPU {gpu.upper()} ...")
        t0 = time.time()
        try:
            res = run_colab(["new", "-s", session, "--gpu", gpu.upper()], timeout=timeout)
        except subprocess.TimeoutExpired:
            log(f"colab new --gpu {gpu.upper()} timed out after {timeout:.0f}s")
            if any(s["name"] == session for s in list_sessions()):
                log("session exists despite timeout; continuing")
                return gpu
            last_err = f"{gpu.upper()} create timeout"
            continue
        if res.returncode == 0:
            log(f"session created ({gpu.upper()}) in {time.time() - t0:.1f}s")
            return gpu
        msg = tail_text((res.stdout or "") + "\n" + (res.stderr or ""), 500)
        log(f"GPU {gpu.upper()} create failed rc={res.returncode}: {msg}")
        last_err = msg
        if any(s["name"] == session for s in list_sessions()):
            log("session exists after failed create; continuing")
            return gpu
        if gpu == "l4":
            log("L4 request failed; falling back to T4")
    raise RuntimeError(f"could not create Colab session '{session}': {last_err}")


def tier_from_gpu_name(gpu_name: str, fallback: str) -> str:
    up = (gpu_name or "").upper()
    if re.search(r"\bL4\b", up) and "L40" not in up:
        return "l4"
    if "A100" in up:
        return "a100"
    if re.search(r"\bT4\b", up):
        return "t4"
    return fallback


def print_up_summary(state: dict) -> None:
    print("VLM_UP_OK")
    print(f"session: {state.get('session')}")
    print(f"gpu: {state.get('gpu_name')} (requested={state.get('gpu_requested_cli') or state.get('gpu_requested')}, allocated={state.get('gpu_requested')}, tier={state.get('gpu_tier')})")
    print(f"repo: {state.get('repo')}")
    print(f"quant: {state.get('quant')}")
    print(f"model: {state.get('model_path')}")
    print(f"mmproj: {state.get('mmproj_path') or '-'}")
    print(f"vision: {bool(state.get('vision'))}")
    print(f"endpoint: http://127.0.0.1:{state.get('port', DEFAULT_PORT)} (VM-local only)")
    print(f"started_at: {state.get('started_at_iso')}")
    print(f"idle_timeout_s: {state.get('idle_timeout')}")
    print(f"watchdog_interval_s: {state.get('watchdog_interval')}")


def cmd_up(args: argparse.Namespace) -> None:
    session = DEFAULT_SESSION
    requested = (args.gpu or "l4").lower()
    requested_cli = requested
    if requested not in MODEL_SPECS:
        die(f"unsupported --gpu {requested!r}; choose l4, t4, or a100")
    idle_timeout = int(os.environ.get("COLAB_VLM_IDLE_TIMEOUT", DEFAULT_IDLE_TIMEOUT))
    watchdog_interval = int(os.environ.get("COLAB_VLM_WATCHDOG_INTERVAL", DEFAULT_WATCHDOG_INTERVAL))
    health_timeout = int(os.environ.get("COLAB_VLM_HEALTH_TIMEOUT", DEFAULT_HEALTH_TIMEOUT))
    up_timeout = float(os.environ.get("COLAB_VLM_UP_TIMEOUT", DEFAULT_UP_TIMEOUT))
    if idle_timeout < 30:
        log(f"warning: COLAB_VLM_IDLE_TIMEOUT={idle_timeout}s is very short")

    state = load_state()
    sessions = list_sessions()
    existing = next((s for s in sessions if s["name"] == session), None)

    if existing and state and state.get("session") == session:
        tun = active_webui_tunnel()
        if tun:
            code, _body = http_get(f"http://127.0.0.1:{int(tun['port'])}/health", timeout=3)
            if code == 200:
                log("reusing healthy running VLM runtime (via local webui tunnel)")
                print("VLM_UP_OK (already running)")
                print_up_summary(state)
                return
            log(f"webui tunnel health check failed (HTTP {code}); stopping tunnel before ssh check")
            stop_webui_tunnel()
        try:
            st = ssh_json(session, ["python3", REMOTE_BUNDLE_PATH, "status"], timeout=45, retries=0)
            if st.get("health_code") == 200 and st.get("llama_alive"):
                log("reusing healthy running VLM runtime")
                print("VLM_UP_OK (already running)")
                print_up_summary(state)
                return
        except Exception as e:
            log(f"existing session not healthy ({e}); re-bootstrapping on it")

    if os.path.exists(WEBUI_PATH):
        rec = stop_webui_tunnel()
        if rec and rec.get("pid"):
            log(f"stopped local webui tunnel (pid={rec.get('pid')}) before bootstrap/ssh checks")

    balance_before = get_balance()
    gpu_requested = requested
    if existing:
        log(f"reusing existing Colab session '{session}' (hardware={existing.get('hardware')})")
        if state and state.get("session") == session and state.get("balance_before") is not None:
            balance_before = state.get("balance_before")
    else:
        gpu_requested = create_session(session, requested)
        # record balance right after creation for decent CU accounting
        if balance_before is None:
            balance_before = get_balance()

    wait_ssh_ready(session)
    res = ssh_run(session, ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=30)
    gpu_name = ((res.stdout or "").strip().splitlines() or [""])[0].strip()
    if not gpu_name:
        log(f"warning: could not read GPU name from nvidia-smi: {tail_text(res.stderr, 200)}")
    gpu_tier = tier_from_gpu_name(gpu_name, requested)
    gpu_requested = gpu_tier
    spec = MODEL_SPECS[gpu_tier]
    log(f"GPU on VM: {gpu_name or '?'} -> using tier {gpu_tier} repo {spec['repo']} (quant {spec['quant']})")

    upload_remote_bundle(session)
    cfg = {
        "repo": spec["repo"],
        "quant": spec["quant"],
        "no_vision": bool(args.no_vision),
        "gpu_tier": gpu_tier,
        "idle_timeout": idle_timeout,
        "watchdog_interval": watchdog_interval,
        "health_timeout": health_timeout,
    }
    fd, tmp_cfg = tempfile.mkstemp(prefix="cpr_upcfg_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        upload_file(session, tmp_cfg, REMOTE_DIR + "/up_config.json")
    finally:
        try:
            os.remove(tmp_cfg)
        except OSError:
            pass

    launch = ssh_json(session, ["python3", REMOTE_BUNDLE_PATH, "up-launch", "--config", REMOTE_DIR + "/up_config.json"], timeout=60, retries=1)
    log(f"remote bootstrap launched pid={launch.get('pid')} log={launch.get('log')}")

    deadline = time.time() + up_timeout
    t0 = time.time()
    last_stage = None
    last_report = 0.0
    summary = None
    last_tail = []
    while time.time() < deadline:
        time.sleep(4)
        try:
            res = ssh_run(session, ["python3", REMOTE_BUNDLE_PATH, "up-status"], timeout=45)
        except subprocess.TimeoutExpired:
            log("up-status poll timed out; retrying")
            continue
        st = extract_sentinel_json((res.stdout or "") + "\n" + (res.stderr or ""))
        if st is None:
            log(f"up-status poll failed rc={res.returncode}: {tail_text(res.stderr, 200)}")
            continue
        stage = st.get("stage", "?")
        last_tail = st.get("log_tail") or last_tail
        now = time.time()
        if stage != last_stage or now - last_report >= 20:
            last_stage = stage
            last_report = now
            latest = last_tail[-1] if last_tail else ""
            log(f"remote stage={stage} elapsed={now - t0:.0f}s | {latest}")
        if stage == "error":
            raise RuntimeError("remote bootstrap failed: %s\nlog tail:\n%s" % (st.get("error"), "\n".join(last_tail)))
        if st.get("ok") and stage == "done":
            summary = st.get("summary") or {}
            break
    if summary is None:
        raise RuntimeError(f"remote bootstrap did not finish within {up_timeout:.0f}s; last stage={last_stage}; log tail:\n" + "\n".join(last_tail))

    state = {
        "session": session,
        "gpu_requested": gpu_requested,
        "gpu_requested_cli": requested_cli,
        "gpu_tier": gpu_tier,
        "gpu_name": summary.get("gpu_name") or gpu_name,
        "nvidia_smi": summary.get("nvidia_smi"),
        "repo": summary.get("repo") or spec["repo"],
        "quant": summary.get("quant") or spec["quant"],
        "model_path": summary.get("model_path"),
        "model_files": summary.get("model_files"),
        "mmproj_path": summary.get("mmproj_path"),
        "vision": bool(summary.get("vision")),
        "port": DEFAULT_PORT,
        "started_at": time.time(),
        "started_at_iso": iso_now(),
        "idle_timeout": idle_timeout,
        "watchdog_interval": watchdog_interval,
        "balance_before": balance_before,
        "llama_server_version": summary.get("llama_server_version"),
        "extra_flags": summary.get("extra_flags"),
        "timings": summary.get("timings"),
        "offload_lines": summary.get("offload_lines"),
    }
    atomic_write_json(STATE_PATH, state)
    log("state written to " + STATE_PATH)
    print_up_summary(state)


def cmd_ask(args: argparse.Namespace) -> None:
    state = require_state()
    session = state.get("session") or DEFAULT_SESSION
    instruction = " ".join(args.instruction).strip()
    if not instruction and not args.image:
        die("nothing to do: pass an instruction and/or --image PATH")

    if args.reset:
        try:
            os.remove(HISTORY_PATH)
        except FileNotFoundError:
            pass
        log("history reset")

    if not os.path.isfile(os.path.join(ASSETS_DIR, "reverse_prompt.txt")):
        die("missing assets/reverse_prompt.txt")
    system_prompt = read_text(os.path.join(ASSETS_DIR, "reverse_prompt.txt")).strip()

    hist_obj = read_json(HISTORY_PATH, {}) if not args.reset else {}
    history = hist_obj.get("messages", []) if isinstance(hist_obj, dict) else []
    if not isinstance(history, list):
        history = []

    tunnel = active_webui_tunnel()
    remote_image = None
    tunnel_image = None
    local_tmp_image = None
    if args.image:
        prepared = prepare_local_image(args.image)
        if prepared != args.image:
            local_tmp_image = prepared
        if tunnel:
            tunnel_image = prepared
            log(f"webui tunnel active: embedding reference image ({os.path.getsize(prepared) / 1024:.0f} KB) locally (no ssh/upload)")
        else:
            with open(prepared, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()[:10]
            remote_image = f"/tmp/cpr_ref_{digest}.jpg"
            log(f"uploading reference image ({os.path.getsize(prepared) / 1024:.0f} KB) -> {remote_image}")
            try:
                upload_file(session, prepared, remote_image)
            finally:
                if local_tmp_image:
                    try:
                        os.remove(local_tmp_image)
                    except OSError:
                        pass
                    local_tmp_image = None

    parts = []
    if args.remix:
        dice = load_dice()
        remix = [draw_random_seed(dice) for _ in range(1)][0]
        picks = {"setting": remix["setting"], "lighting": remix["lighting"], "texture_state": remix["texture_state"]}
        note = (
            "Remix directive: keep ONLY the original composition and pose from the reference image; "
            "reimagine everything else as an original hybrid using these randomized variations: "
            + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in picks.items())
            + "."
        )
        parts.append(note)
    if instruction:
        parts.append(instruction)
    elif args.image:
        parts.append("Reverse-engineer this image into a detailed English prompt.")
    user_text = "\n".join(parts)

    messages = [{"role": "system", "content": system_prompt}]
    for m in history:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_text})

    remember_user = ("[reference image attached]\n" + user_text) if args.image else user_text
    params = {"temperature": 0.35, "top_p": 0.85, "min_p": 0.05, "max_tokens": 1024, "no_think": True}

    log(f"requesting prompt ({'vision' if (remote_image or tunnel_image) else 'text'}, {len(history) // 2} history turns{', via webui tunnel' if tunnel else ''}) ...")
    t0 = time.time()
    try:
        if tunnel:
            res = call_infer_tunnel(int(tunnel["port"]), messages, params, image_path=tunnel_image)
        else:
            res = call_infer(session, messages, params, image_path=remote_image)
    finally:
        if local_tmp_image:
            try:
                os.remove(local_tmp_image)
            except OSError:
                pass
    prompt = clean_prompt_output(res.get("content") or "")
    if not prompt:
        raise RuntimeError(
            "model returned empty prompt (finish_reason=%r, reasoning_len=%s, content_len=%s)" % (
                res.get("finish_reason"), res.get("reasoning_len"), res.get("content_raw_len"))
        )
    elapsed = time.time() - t0
    log(f"inference done in {elapsed:.1f}s (finish={res.get('finish_reason')}, reasoning_len={res.get('reasoning_len')})")

    history.append({"role": "user", "content": remember_user})
    history.append({"role": "assistant", "content": prompt})
    if len(history) > DEFAULT_MAX_HISTORY_MESSAGES:
        keep = DEFAULT_MAX_HISTORY_MESSAGES - 2
        history = history[:2] + history[-keep:] if keep > 0 else history[-DEFAULT_MAX_HISTORY_MESSAGES:]
        log(f"history truncated to {len(history)} messages (first turn preserved)")
    atomic_write_json(HISTORY_PATH, {"session": session, "updated_at": iso_now(), "messages": history})

    print("<<<PROMPT_START>>>")
    print(prompt)
    print("<<<PROMPT_END>>>")


def _build_idea_seeds(dice: dict, count: int, theme: str | None) -> list[dict]:
    seeds = []
    for _ in range(count):
        seed = draw_random_seed(dice)
        if theme:
            seed = {"theme": theme, **seed}
        seeds.append(seed)
    return seeds


def _idea_user_prompt(seeds: list[dict], count: int, theme: str | None, from_draft: dict | None) -> str:
    lines = []
    if from_draft is not None:
        lines.append("Base prompt to mutate (keep the core subject recognizable):")
        lines.append(from_draft.get("prompt", ""))
        base_title = from_draft.get("title_zh")
        if base_title:
            lines.append(f"Base Chinese title (reference only): {base_title}")
        lines.append("")
        lines.append(
            f"Create exactly {count} variants. For variant i, apply seeds[i].direction "
            "(directions cycle if count > 5). Use seeds[i].twist as optional inspiration. "
            "Each variant must clearly differ from the base and from the other variants."
        )
    elif theme:
        lines.append(f"Mandatory theme for every entry: {theme}")
        lines.append("Use the randomized seed combinations below as complementary inspiration; resolve clashes naturally.")
    else:
        lines.append("Expand each randomized seed combination below into its own original prompt; resolve clashes naturally.")
    lines.append("")
    lines.append("Seeds (one output entry per seed, in the same order):")
    lines.append(json.dumps(seeds, ensure_ascii=False))
    lines.append("")
    lines.append(
        f"Return ONLY a valid JSON array of exactly {count} objects. Each object must have keys "
        '"title_zh" (<=15 Chinese characters), "tags" (3-5 short English strings), '
        '"prompt" (one cohesive English natural-language paragraph, 60-110 words). '
        "No markdown fences, no commentary, no trailing commas."
    )
    return "\n".join(lines)


def _idea_params(count: int) -> dict:
    return {
        "temperature": 1.0,
        "top_p": 0.94,
        "min_p": 0.06,
        "presence_penalty": 0.5,
        "max_tokens": min(6000, max(1024, 750 * count)),
        "no_think": True,
    }


def _idea_call_and_parse(session: str, system_prompt: str, user_prompt: str, count: int) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    tunnel = active_webui_tunnel()
    if tunnel:
        log("idea: webui tunnel active, calling llama-server via local forward (no ssh)")
        res = call_infer_tunnel(int(tunnel["port"]), messages, _idea_params(count))
    else:
        res = call_infer(session, messages, _idea_params(count))
    log(f"idea call done in {res.get('elapsed_s')}s finish={res.get('finish_reason')} reasoning_len={res.get('reasoning_len')} raw_len={res.get('content_raw_len')}")
    return parse_idea_json(res.get("content") or "")


def cmd_idea(args: argparse.Namespace) -> None:
    state = require_state()
    session = state.get("session") or DEFAULT_SESSION
    count = int(args.count)
    if count < 1:
        die("--count must be >= 1")
    if count > 15:
        log(f"warning: count={count} is large for an 8192-token context; results may be truncated")
    if not os.path.isfile(os.path.join(ASSETS_DIR, "brainstorm_prompt.txt")):
        die("missing assets/brainstorm_prompt.txt")
    system_prompt = read_text(os.path.join(ASSETS_DIR, "brainstorm_prompt.txt")).strip()
    dice = load_dice()

    base_draft = None
    if args.from_draft is not None:
        base_draft = find_draft(int(args.from_draft))

    def make_seeds(n: int, offset: int = 0) -> list[dict]:
        if base_draft is not None:
            out = []
            for i in range(n):
                direction = IDEA_MUTATION_DIRECTIONS[(offset + i) % len(IDEA_MUTATION_DIRECTIONS)]
                extras = random.sample(DICE_DIMS, 2)
                twist = {k: random.choice(dice[k]) for k in extras}
                out.append({"direction": direction, "twist": twist})
            return out
        if args.theme:
            return _build_idea_seeds(dice, n, args.theme)
        return _build_idea_seeds(dice, n, None)

    items: list[dict] = []
    seeds = make_seeds(count)
    prompt = _idea_user_prompt(seeds, count, args.theme, base_draft)
    items = _idea_call_and_parse(session, system_prompt, prompt, count)
    if len(items) > count:
        items = items[:count]

    if len(items) < count:
        missing = count - len(items)
        log(f"idea parse returned {len(items)}/{count}; retrying once for {missing} missing entries")
        retry_seeds = make_seeds(missing, offset=len(items))
        if not items:
            retry_prompt = prompt + (
                "\n\nIMPORTANT: Your previous response was not a valid JSON array. "
                f"Output ONLY raw JSON with exactly {count} objects, starting with '[' and ending with ']'."
            )
        else:
            retry_prompt = _idea_user_prompt(retry_seeds, missing, args.theme, base_draft)
        extra = _idea_call_and_parse(session, system_prompt, retry_prompt, missing)
        if items:
            items.extend(extra[:missing])
        else:
            items = extra[:count]

    if not items:
        raise RuntimeError("failed to obtain valid idea JSON after retry")
    if len(items) < count:
        log(f"warning: only {len(items)}/{count} valid entries obtained after retry")

    if args.save:
        saved = append_drafts(items)
        print(f"drafts_saved: {len(saved)} (ids {saved[0]['id']}-{saved[-1]['id']}) -> {os.path.join('drafts', datetime.date.today().isoformat() + '.jsonl')}")
        for rec in saved:
            tags = ", ".join(rec["tags"])
            print(f"#{rec['id']} | {rec['title_zh']} | tags: {tags}")
            print(rec["prompt"])
            print()
    else:
        print(f"drafts_saved: 0 (--no-save, {len(items)} entries)")
        for i, rec in enumerate(items, 1):
            tags = ", ".join(rec["tags"])
            print(f"#- ({i}/{len(items)}) | {rec['title_zh']} | tags: {tags}")
            print(rec["prompt"])
            print()


def _copy_windows_unicode(text: str) -> None:
    import ctypes

    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p

    data = (text + "\0").encode("utf-16-le")
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    if not handle:
        raise OSError("GlobalAlloc failed")
    ptr = kernel32.GlobalLock(handle)
    if not ptr:
        kernel32.GlobalFree(handle)
        raise OSError("GlobalLock failed")
    ctypes.memmove(ptr, data, len(data))
    kernel32.GlobalUnlock(handle)
    for _ in range(20):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        kernel32.GlobalFree(handle)
        raise OSError("OpenClipboard failed")
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            kernel32.GlobalFree(handle)
            raise OSError("SetClipboardData failed")
    finally:
        user32.CloseClipboard()


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    last_err = ""
    if sys.platform == "win32":
        try:
            _copy_windows_unicode(text)
            return True, "win32-clipboard"
        except Exception as e:
            last_err = f"win32 clipboard failed: {e}"
            # fallback to clip.exe (ASCII-safe only)
            try:
                res = subprocess.run(["clip"], input=text.encode("utf-8"), capture_output=True, timeout=15)
                if res.returncode == 0:
                    return True, "clip"
                last_err += f"; clip rc={res.returncode}"
            except Exception as e2:
                last_err += f"; clip failed: {e2}"
            return False, last_err
    candidates: list[list[str]] = []
    if sys.platform == "darwin":
        candidates = [["pbcopy"]]
    else:
        if shutil.which("wl-copy"):
            candidates.append(["wl-copy"])
        if shutil.which("xclip"):
            candidates.append(["xclip", "-selection", "clipboard"])
        if shutil.which("xsel"):
            candidates.append(["xsel", "--clipboard", "--input"])
    if not candidates:
        return False, "no clipboard command found (pbcopy/wl-copy/xclip/xsel)"
    for cmd in candidates:
        try:
            res = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, timeout=15)
            if res.returncode == 0:
                return True, cmd[0]
            last_err = f"{cmd[0]} rc={res.returncode}: {res.stderr.decode('utf-8', 'replace')[:200]}"
        except Exception as e:
            last_err = f"{cmd[0]} failed: {e}"
    return False, last_err


def cmd_draft(args: argparse.Namespace) -> None:
    action = args.draft_cmd
    if action == "list":
        entries = load_all_drafts()
        if not entries:
            print(f"(no drafts in {DRAFTS_DIR})")
            return
        for rec in entries:
            tags = ", ".join(rec.get("tags") or [])
            print(f"#{rec.get('id')} | {rec.get('title_zh', '')} | tags: {tags} | {rec.get('created_at', '')}")
            print(rec.get("prompt", ""))
        return
    draft_id = int(args.draft_id)
    rec = find_draft(draft_id)
    prompt = rec.get("prompt", "")
    if action == "get":
        print(prompt)
    elif action == "copy":
        ok, info = copy_to_clipboard(prompt)
        if not ok:
            die(f"clipboard copy failed: {info}")
        print(f"COPIED #{draft_id} via {info}")


def cmd_status(args: argparse.Namespace) -> None:
    state = load_state()
    sessions = list_sessions()
    usage = get_usage()
    webui_rec = read_json(WEBUI_PATH)
    if not isinstance(webui_rec, dict):
        webui_rec = None
    webui_alive = bool(webui_rec and webui_rec.get("pid") and local_pid_alive(webui_rec.get("pid")))
    print(f"local_state: {'present' if state else 'missing'}")
    if webui_alive:
        wport = int(webui_rec.get("port") or DEFAULT_WEBUI_PORT)
        print(f"webui: running (pid {webui_rec.get('pid')}, port {wport}, url http://127.0.0.1:{wport}, started_at {webui_rec.get('started_at_iso', '?')})")
    elif webui_rec:
        print(f"webui: stopped (stale record, pid {webui_rec.get('pid')})")
    else:
        print("webui: stopped")
    if state:
        session = state.get("session")
        print(f"session: {session}")
        print(f"gpu: {state.get('gpu_name')} (tier={state.get('gpu_tier')}, requested={state.get('gpu_requested_cli') or state.get('gpu_requested')}, allocated={state.get('gpu_requested')})")
        print(f"repo: {state.get('repo')}")
        print(f"quant: {state.get('quant')}")
        print(f"model: {os.path.basename(state.get('model_path') or '?')}")
        print(f"vision: {bool(state.get('vision'))}")
        started = state.get("started_at")
        if started:
            uptime = time.time() - float(started)
            start_iso = state.get("started_at_iso") or datetime.datetime.fromtimestamp(float(started)).astimezone().isoformat(timespec="seconds")
            print(f"started_at: {start_iso}")
            print(f"uptime: {fmt_duration(uptime)}")
        print(f"idle_timeout_s: {state.get('idle_timeout')}")
        sess = next((s for s in sessions if s["name"] == session), None)
        print(f"colab_session: {'active ' + sess['id'] + ' ' + sess['hardware'] if sess else 'not_found'}")
        if sess and webui_alive:
            wport = int(webui_rec.get("port") or DEFAULT_WEBUI_PORT)
            code, _body = http_get(f"http://127.0.0.1:{wport}/health", timeout=3)
            print(f"health: HTTP {code} (via local webui tunnel)")
            print("remote_check: skipped (webui tunnel holds the single ssh slot; run `webui --stop` for ssh-based status)")
        elif sess:
            try:
                st = ssh_json(session, ["python3", REMOTE_BUNDLE_PATH, "status"], timeout=60, retries=1)
                print(f"health: HTTP {st.get('health_code')}")
                print(f"llama_server: {'alive' if st.get('llama_alive') else 'dead'} (pid {st.get('llama_pid')})")
                print(f"watchdog: {'alive' if st.get('watchdog_alive') else 'dead'} (pid {st.get('watchdog_pid')})")
                if st.get("idle_seconds") is not None:
                    print(f"idle_seconds: {st.get('idle_seconds')}")
                print(f"gpu_remote: {st.get('gpu')}")
            except Exception as e:
                print(f"remote_check: error ({e})")
                log(f"remote status check failed: {e}")
    else:
        if sessions:
            for s in sessions:
                print(f"colab_session: [{s['name']}] {s['hardware']} {s['id']}")
        else:
            print("colab_sessions: none")
    if usage:
        bal = usage.get("balance")
        rate = usage.get("rate")
        print(f"colab_balance: {bal if bal is not None else '?'} CU (rate {rate if rate is not None else '?'}/hr)")


def cmd_down(args: argparse.Namespace) -> None:
    state = load_state()
    session = (state or {}).get("session") or DEFAULT_SESSION
    webui_rec = stop_webui_tunnel()
    if webui_rec:
        log(f"stopped local webui tunnel (pid={webui_rec.get('pid')} port={webui_rec.get('port')})")
        time.sleep(1)
    sessions_before = list_sessions()
    sess = next((s for s in sessions_before if s["name"] == session), None)
    remote_summary = None
    remote_failed = False

    if sess:
        try:
            remote_summary = ssh_json(session, ["python3", REMOTE_BUNDLE_PATH, "down"], timeout=60, retries=1)
            log(f"remote cleanup: killed={remote_summary.get('killed')} removed={len(remote_summary.get('removed') or [])} paths")
        except Exception as e:
            remote_failed = True
            log(f"remote cleanup failed (continuing to stop session): {e}")
        try:
            stop_res = run_colab(["stop", "-s", session], timeout=180)
            if stop_res.returncode != 0:
                log(f"colab stop rc={stop_res.returncode}: {tail_text((stop_res.stdout or '') + (stop_res.stderr or ''), 400)}")
        except subprocess.TimeoutExpired:
            log("colab stop timed out")
        sessions_after = list_sessions()
        for _ in range(4):
            if not any(s["name"] == session for s in sessions_after):
                break
            time.sleep(3)
            sessions_after = list_sessions()
    else:
        log(f"session '{session}' not in colab sessions; cleaning local state only")
        sessions_after = sessions_before

    still_present = any(s["name"] == session for s in sessions_after)
    if still_present:
        print(f"session: {session}")
        print("colab_session_present: True")
        print("status: STOP_FAILED (session still listed; local .runtime kept for retry)")
        raise SystemExit(1)

    usage = get_usage()
    spent = None
    if state and state.get("balance_before") is not None and usage.get("balance") is not None:
        spent = max(0.0, float(state["balance_before"]) - float(usage["balance"]))

    if os.path.isdir(RUNTIME_DIR):
        shutil.rmtree(RUNTIME_DIR, ignore_errors=True)

    print(f"session: {session}")
    print("colab_session_present: False")
    remaining_other = [s["name"] for s in sessions_after if s["name"] != session]
    print(f"other_sessions: {', '.join(remaining_other) if remaining_other else 'none'}")
    print("remote_cleanup: " + ("done" if remote_summary is not None else ("failed" if remote_failed else "not_needed")))
    if remote_summary:
        print(f"remote_removed_count: {len(remote_summary.get('removed') or [])}")
    if state:
        if state.get("started_at"):
            print(f"duration: {fmt_duration(time.time() - float(state['started_at']))}")
        if spent is not None:
            print(f"cu_spent: {spent:.2f} CU")
    print(f"runtime_dir_cleared: {not os.path.exists(RUNTIME_DIR)}")
    if usage.get("balance") is not None:
        print(f"balance: {usage['balance']} CU")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="colab_vlm.py",
        description="Headless llama-server VLM on Google Colab for ComfyUI prompt reverse-engineering, refinement, and brainstorming.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("up", help="Start a Colab GPU session and bootstrap llama-server + watchdog")
    p_up.add_argument("--gpu", default="l4", choices=["l4", "t4", "a100"], help="Requested GPU tier (default: l4, falls back to t4 on failure)")
    p_up.add_argument("--no-vision", action="store_true", help="Skip mmproj (text-only, smaller/faster bootstrap)")
    p_up.set_defaults(func=cmd_up)

    p_ask = sub.add_parser("ask", help="Reverse-engineer an image or refine the prompt with Chinese instructions")
    p_ask.add_argument("--image", help="Reference image path (compressed locally to JPEG and uploaded)")
    p_ask.add_argument("--reset", action="store_true", help="Clear multi-turn history before this request")
    p_ask.add_argument("--remix", action="store_true", help="Inject randomized dice slots for an original remix while keeping composition/pose")
    p_ask.add_argument("instruction", nargs="*", help="Instruction text (Chinese or English)")
    p_ask.set_defaults(func=cmd_ask)

    p_idea = sub.add_parser("idea", help="Batch brainstorm prompts with randomized local seeds; saves to drafts/ by default")
    p_idea.add_argument("--count", type=int, default=8, help="Number of prompts to generate (default: 8)")
    p_idea.add_argument("--theme", help="Lock a theme for every generated entry")
    p_idea.add_argument("--from-draft", type=int, dest="from_draft", help="Mutate an existing draft ID in 5 directions")
    p_idea.add_argument("--save", dest="save", action=argparse.BooleanOptionalAction, default=True, help="Append results to drafts/YYYY-MM-DD.jsonl (default: on)")
    p_idea.set_defaults(func=cmd_idea)

    p_draft = sub.add_parser("draft", help="Offline drafts pool: list, get <ID>, copy <ID>")
    draft_sub = p_draft.add_subparsers(dest="draft_cmd", required=True)
    p_dl = draft_sub.add_parser("list", help="List all saved drafts")
    p_dl.set_defaults(func=cmd_draft)
    p_dg = draft_sub.add_parser("get", help="Print the English prompt for a draft ID")
    p_dg.add_argument("draft_id", help="Draft ID")
    p_dg.set_defaults(func=cmd_draft)
    p_dc = draft_sub.add_parser("copy", help="Copy a draft's prompt to the system clipboard")
    p_dc.add_argument("draft_id", help="Draft ID")
    p_dc.set_defaults(func=cmd_draft)

    p_webui = sub.add_parser("webui", help="Start a local 127.0.0.1 SSH tunnel to the remote llama-server WebUI (or --stop it)")
    p_webui.add_argument("action", nargs="?", choices=["stop"], help="Use `webui stop` (alias of `webui --stop`) to stop the tunnel")
    p_webui.add_argument("--port", type=int, default=None, help="Local port to bind on 127.0.0.1 (default: 9931, or a free port if 9931 is busy)")
    p_webui.add_argument("--open", action="store_true", help="Open the WebUI URL in the local default browser")
    p_webui.add_argument("--stop", action="store_true", help="Stop the local webui tunnel and release its port")
    p_webui.set_defaults(func=cmd_webui)

    p_status = sub.add_parser("status", help="Show local state, Colab session status, GPU/repo, and remote /health")
    p_status.set_defaults(func=cmd_status)

    p_down = sub.add_parser("down", help="Delete remote temp files, stop the Colab session, clear .runtime/ (keeps drafts/)")
    p_down.set_defaults(func=cmd_down)

    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        die("interrupted", 130)
    except FileNotFoundError as e:
        die(str(e), 2)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
