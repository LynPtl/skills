"""Local WebUI SSH tunnel (127.0.0.1 only) via `colab ssh --proxy-mode` and `webui` subcommand."""

from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import shlex
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request

from .colab_io import kill_tree, list_sessions, require_state, resolve_colab_cmd
from .config import (
    DEFAULT_PORT,
    DEFAULT_WEBUI_PORT,
    atomic_write_json,
    die,
    get_runtime_dir,
    get_session_name,
    get_webui_log_path,
    get_webui_path,
    iso_now,
    log,
    read_json,
    read_text,
    tail_text,
)
from .prompting import strip_thinking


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
    # Native Windows OpenSSH wants `nul`, while MSYS/Cygwin ssh (Git for Windows)
    # treats `nul` as a regular file and writes ./nul.
    if os.name != "nt":
        return os.devnull
    ssh_path = shutil.which("ssh")
    if ssh_path:
        bin_dir = os.path.dirname(ssh_path)
        if any(os.path.exists(os.path.join(bin_dir, d)) for d in ("msys-2.0.dll", "cygwin1.dll")):
            return "/dev/null"
    return os.devnull


def _ssh_is_msys() -> bool:
    # Git for Windows (MSYS2) ssh lives next to msys-2.0.dll; cygwin1.dll marks Cygwin ssh.
    ssh_path = shutil.which("ssh")
    if not ssh_path:
        return False
    bin_dir = os.path.dirname(ssh_path)
    return any(os.path.exists(os.path.join(bin_dir, d)) for d in ("msys-2.0.dll", "cygwin1.dll"))


def _proxy_command_string(session: str) -> str:
    argv = resolve_colab_cmd() + ["ssh", "--proxy-mode", "-s", session]
    if os.name == "nt":
        if _ssh_is_msys() and len(argv) >= 3 and argv[0].lower() in ("cmd", "cmd.exe") and argv[1].lower() == "/c":
            # MSYS/Cygwin ssh spawns ProxyCommand through its own shell, where
            # `cmd.exe /c <path>.cmd` gets mangled (`'olab.CMD' is not recognized`);
            # invoking the .cmd path directly with forward slashes works.
            argv = argv[2:]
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
        "ssh",
        "-N",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{DEFAULT_PORT}",
        "-o",
        f"ProxyCommand={proxy}",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={_ssh_null_device()}",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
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
        last = f"HTTP {code}: {tail_text(body, 160)}" if code else body
        time.sleep(0.5)
    return False, last or "timeout"


def active_webui_tunnel() -> dict | None:
    rec = read_json(get_webui_path())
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
    webui_path = get_webui_path()
    webui_log_path = get_webui_log_path()
    rec = read_json(webui_path)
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
    for path in (webui_path, webui_log_path):
        try:
            os.remove(path)
        except OSError:
            pass
    return rec


def call_infer_tunnel(
    port: int,
    messages: list[dict],
    params: dict,
    image_path: str | None = None,
    timeout: int = 900,
) -> dict:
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
    body: dict = {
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
    session = state.get("session") or get_session_name()
    sessions = list_sessions()
    if not any(s["name"] == session for s in sessions):
        die(f"Colab 会话 '{session}' 不在活动会话列表中（可能已被看门狗释放）；请先运行 `up`。")

    webui_path = get_webui_path()
    webui_log_path = get_webui_log_path()
    rec = read_json(webui_path)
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

    if os.path.exists(webui_path):
        stop_webui_tunnel()

    port = choose_webui_port(args.port)
    cmd = build_tunnel_cmd(session, port)
    log(f"starting ssh local forward 127.0.0.1:{port} -> 127.0.0.1:{DEFAULT_PORT} (session={session})")
    os.makedirs(get_runtime_dir(), exist_ok=True)
    log_fh = open(webui_log_path, "wb")
    kwargs: dict = dict(stdin=subprocess.DEVNULL, stdout=log_fh, stderr=subprocess.STDOUT, close_fds=True)
    if os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0x8)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        )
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
        "log": webui_log_path,
    }
    atomic_write_json(webui_path, rec)
    ok, detail = wait_tunnel_ready(proc.pid, port, timeout=45)
    if not ok:
        try:
            log_tail = tail_text(read_text(webui_log_path), 600)
        except Exception:
            log_tail = ""
        kill_tree(proc.pid)
        for path in (webui_path, webui_log_path):
            try:
                os.remove(path)
            except OSError:
                pass
        die(f"webui 隧道启动失败（pid {proc.pid}: {detail}）；ssh 日志: {log_tail or '(empty)'}")

    log(f"webui tunnel ready pid={proc.pid} port={port} health={tail_text(detail, 120)}")
    print(rec["url"])
    if args.open:
        _open_browser(rec["url"])
