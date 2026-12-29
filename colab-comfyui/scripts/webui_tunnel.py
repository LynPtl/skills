#!/usr/bin/env python3
"""Loopback-only SSH tunnel (127.0.0.1) management for ComfyUI WebUI on Colab.

Uses `ssh -N -L 127.0.0.1:<local_port>:127.0.0.1:<remote_port>` over
`colab ssh --proxy-mode -s <session>` to expose ComfyUI cleanly on localhost
without public URL exposure or Cloudflare HTTP 429 rate-limiting.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_WEBUI_PORT = 8188
DEFAULT_REMOTE_PORT = 8188


def _log(msg: str) -> None:
    print(f"[webui] {msg}", file=sys.stderr, flush=True)


def _is_unnamed_session(session: str | None) -> bool:
    s = (session or "").strip()
    return not s or s == "?"


def _safe_session_slug(session: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", (session or "comfy").strip())
    return slug or "comfy"


def webui_record_path(state_dir: str, session: str) -> str:
    return os.path.join(state_dir, f"webui-{_safe_session_slug(session)}.json")


def webui_log_path(state_dir: str, session: str) -> str:
    return os.path.join(state_dir, f"webui-{_safe_session_slug(session)}.log")


def atomic_write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def tail_text(text: str, limit: int = 600) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return "..." + text[-limit:]


def local_pid_alive(pid: int | str | None) -> bool:
    """Check whether a local PID is still running (Windows-safe; never calls os.kill(pid, 0) on nt)."""
    try:
        pid_int = int(pid)  # type: ignore[arg-type]
    except Exception:
        return False
    if pid_int <= 0:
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
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid_int)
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
        os.kill(pid_int, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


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


def loopback_opener() -> urllib.request.OpenerDirector:
    """Return a urllib opener that bypasses system/env HTTP proxies for 127.0.0.1 traffic."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get_loopback(url: str, timeout: float = 3.0) -> tuple[int, str]:
    opener = loopback_opener()
    try:
        with opener.open(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        return e.code, body
    except Exception as e:
        return 0, repr(e)


def port_in_use(host: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    try:
        sock.connect((host, int(port)))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def choose_local_port(requested: int | None, default_port: int = DEFAULT_WEBUI_PORT) -> int:
    if requested is not None:
        port = int(requested)
        if not (1 <= port <= 65535):
            raise ValueError("--port must be between 1 and 65535")
        if port_in_use("127.0.0.1", port):
            raise RuntimeError(
                f"Local port 127.0.0.1:{port} is already in use; choose another --port or omit it to auto-select."
            )
        return port
    if not port_in_use("127.0.0.1", default_port):
        return default_port
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _is_msys_ssh(ssh_path: str | None = None) -> bool:
    """Return True if resolved ssh.exe belongs to MSYS2 (Git for Windows) or Cygwin."""
    resolved = ssh_path if ssh_path is not None else shutil.which("ssh")
    if not resolved:
        return False
    bin_dir = os.path.dirname(resolved)
    return any(os.path.exists(os.path.join(bin_dir, dll)) for dll in ("msys-2.0.dll", "cygwin1.dll"))


def ssh_null_device(platform_name: str | None = None, ssh_path: str | None = None) -> str:
    """Return 'nul' for native Windows OpenSSH and '/dev/null' for POSIX or MSYS/Cygwin ssh."""
    plat = platform_name if platform_name is not None else os.name
    if plat != "nt":
        return "/dev/null"
    if _is_msys_ssh(ssh_path):
        return "/dev/null"
    return "nul"


def _quote_nt_arg(arg: str, always_quote: bool = False) -> str:
    fwd = arg.replace("\\", "/")
    if always_quote or not fwd or any(ch in fwd for ch in ' \t"'):
        return '"' + fwd.replace('"', '\\"') + '"'
    return fwd


def _quote_posix_bin(path: str) -> str:
    if any(ch in path for ch in '"$`\\'):
        return shlex.quote(path)
    return f'"{path}"'


def proxy_command_string(
    session: str,
    colab_cmd: list[str] | None = None,
    platform_name: str | None = None,
    ssh_path: str | None = None,
) -> str:
    """Build the OpenSSH ProxyCommand string, quoting ONLY the colab binary path."""
    plat = platform_name if platform_name is not None else os.name
    is_msys = plat == "nt" and _is_msys_ssh(ssh_path)
    if colab_cmd:
        base = list(colab_cmd)
    else:
        cand = os.environ.get("COLAB_CLI") or shutil.which("colab") or "colab"
        if plat == "nt" and cand.lower().endswith((".cmd", ".bat")) and not is_msys:
            base = ["cmd.exe", "/c", cand]
        else:
            base = [cand]

    if plat == "nt":
        if is_msys and len(base) >= 3 and base[0].lower() in ("cmd", "cmd.exe") and base[1].lower() == "/c":
            # MSYS2/Cygwin ssh executes ProxyCommand through its POSIX shell, where
            # automatic path conversion rewrites `/c` to `C:/` and breaks cmd.exe
            # (e.g. `'olab.cmd' is not recognized`). Invoke the .cmd/.bat directly.
            base = base[2:]
        parts: list[str] = []
        if len(base) >= 3 and base[0].lower() in ("cmd", "cmd.exe") and base[1].lower() == "/c":
            parts.append(base[0].replace("\\", "/"))
            parts.append("/c")
            parts.append(_quote_nt_arg(base[2], always_quote=True))
            for extra in base[3:]:
                parts.append(_quote_nt_arg(extra, always_quote=False))
        else:
            parts.append(_quote_nt_arg(base[0], always_quote=True))
            for extra in base[1:]:
                parts.append(_quote_nt_arg(extra, always_quote=False))
        parts.extend(["ssh", "--proxy-mode", "-s", _quote_nt_arg(session, always_quote=False)])
        return " ".join(parts)

    parts = [_quote_posix_bin(base[0])]
    for extra in base[1:]:
        parts.append(shlex.quote(extra))
    parts.extend(["ssh", "--proxy-mode", "-s", shlex.quote(session)])
    return " ".join(parts)


def _colab_ssh_key_args() -> list[str]:
    ssh_dir = os.path.join(os.path.expanduser("~"), ".ssh")
    for name in ("id_ed25519", "id_ecdsa"):
        priv = os.path.join(ssh_dir, name)
        if os.path.isfile(priv):
            return ["-i", priv]
    return []


def build_tunnel_cmd(
    session: str,
    local_port: int,
    remote_port: int = DEFAULT_REMOTE_PORT,
    colab_cmd: list[str] | None = None,
    platform_name: str | None = None,
    ssh_path: str | None = None,
    key_args: list[str] | None = None,
) -> list[str]:
    proxy = proxy_command_string(
        session, colab_cmd=colab_cmd, platform_name=platform_name, ssh_path=ssh_path
    )
    null_dev = ssh_null_device(platform_name=platform_name, ssh_path=ssh_path)
    cmd = [
        "ssh",
        "-N",
        "-L",
        f"127.0.0.1:{int(local_port)}:127.0.0.1:{int(remote_port)}",
        "-o",
        f"ProxyCommand={proxy}",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={null_dev}",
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
    resolved_keys = _colab_ssh_key_args() if key_args is None else list(key_args)
    if resolved_keys:
        cmd += resolved_keys + ["-o", "IdentitiesOnly=yes"]
    cmd.append("root@colab-runtime")
    return cmd


def wait_tunnel_ready(pid: int, port: int, timeout: float = 45.0) -> tuple[bool, str]:
    deadline = time.time() + timeout
    last = ""
    url = f"http://127.0.0.1:{int(port)}/api/system_stats"
    while time.time() < deadline:
        if not local_pid_alive(pid):
            return False, "ssh exited early"
        code, body = http_get_loopback(url, timeout=2.0)
        if code == 200:
            return True, body
        last = f"HTTP {code}: {tail_text(body, 160)}" if code else body
        time.sleep(0.5)
    return False, last or "timeout"


def inspect_webui_tunnel(state_dir: str, session: str) -> dict:
    if _is_unnamed_session(session):
        return {"state": "stopped"}
    rec_path = webui_record_path(state_dir, session)
    rec = read_json(rec_path)
    if not rec:
        return {"state": "stopped"}
    try:
        pid = int(rec.get("pid") or 0)
        port = int(rec.get("port") or 0)
        remote_port = int(rec.get("remote_port") or DEFAULT_REMOTE_PORT)
    except Exception:
        return {"state": "stale", "record": rec}
    url = rec.get("url") or (f"http://127.0.0.1:{port}" if port else "")
    if pid > 0 and port > 0 and local_pid_alive(pid):
        return {
            "state": "running",
            "pid": pid,
            "port": port,
            "remote_port": remote_port,
            "url": url,
            "log": rec.get("log") or webui_log_path(state_dir, session),
            "record": rec,
        }
    return {
        "state": "stale",
        "pid": pid,
        "port": port,
        "remote_port": remote_port,
        "url": url,
        "log": rec.get("log") or webui_log_path(state_dir, session),
        "record": rec,
    }


def format_webui_status(info: dict) -> str:
    st = info.get("state")
    if st == "running":
        return f"webui: running ({info.get('url')}, pid={info.get('pid')})"
    if st == "stale":
        return f"webui: stale (pid={info.get('pid')})"
    return "webui: stopped"


def stop_webui_tunnel(
    state_dir: str,
    session: str,
    wait_remote_release: bool = False,
) -> dict | None:
    """Stop only this session's local WebUI tunnel and remove its state/log files."""
    if _is_unnamed_session(session):
        return None
    rec_path = webui_record_path(state_dir, session)
    log_path = webui_log_path(state_dir, session)
    rec = read_json(rec_path)
    was_running = False
    if rec:
        try:
            pid = int(rec.get("pid") or 0)
        except Exception:
            pid = 0
        if pid > 0 and local_pid_alive(pid):
            was_running = True
            kill_tree(pid)
            deadline = time.time() + 5.0
            while time.time() < deadline and local_pid_alive(pid):
                time.sleep(0.2)
            if local_pid_alive(pid):
                kill_tree(pid)
                time.sleep(0.5)
    for path in (rec_path, log_path):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
    if was_running and wait_remote_release:
        time.sleep(1.0)
    return rec if was_running else None


def open_browser(url: str) -> None:
    try:
        import webbrowser

        if not webbrowser.open(url):
            _log(f"could not open a browser automatically; open {url} manually")
    except Exception as e:
        _log(f"browser open failed: {e}; open {url} manually")


def start_webui_tunnel(
    state_dir: str,
    session: str,
    colab_cmd: list[str],
    local_port: int | None = None,
    remote_port: int = DEFAULT_REMOTE_PORT,
    timeout: float = 45.0,
) -> tuple[dict, bool]:
    """Start or reuse a healthy loopback SSH WebUI tunnel. Returns (record, reused)."""
    info = inspect_webui_tunnel(state_dir, session)
    if info["state"] == "running":
        running_port = int(info["port"])
        running_remote = int(info["remote_port"])
        if local_port is not None and int(local_port) != running_port:
            raise RuntimeError(
                f"WebUI tunnel for '{session}' is already running on 127.0.0.1:{running_port} "
                f"(pid={info['pid']}); run `webui -s {session} --stop` first to change ports."
            )
        if int(remote_port) != running_remote:
            raise RuntimeError(
                f"WebUI tunnel for '{session}' is already forwarding remote port {running_remote} "
                f"(pid={info['pid']}); run `webui -s {session} --stop` first."
            )
        code, _ = http_get_loopback(f"http://127.0.0.1:{running_port}/api/system_stats", timeout=3.0)
        if code == 200:
            _log(f"reusing existing healthy tunnel pid={info['pid']} url={info['url']}")
            return info["record"], True
        _log(f"existing tunnel pid={info['pid']} unhealthy (HTTP {code}); restarting")
        stop_webui_tunnel(state_dir, session, wait_remote_release=True)
    elif info["state"] == "stale":
        stop_webui_tunnel(state_dir, session, wait_remote_release=False)

    port = choose_local_port(local_port, default_port=DEFAULT_WEBUI_PORT)
    cmd = build_tunnel_cmd(
        session=session,
        local_port=port,
        remote_port=remote_port,
        colab_cmd=colab_cmd,
    )
    os.makedirs(state_dir, exist_ok=True)
    rec_path = webui_record_path(state_dir, session)
    log_path = webui_log_path(state_dir, session)

    _log(f"starting ssh tunnel 127.0.0.1:{port} -> 127.0.0.1:{remote_port} (session={session})")
    log_fh = open(log_path, "wb")
    popen_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_fh,
        "stderr": subprocess.STDOUT,
        "close_fds": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
    else:
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except FileNotFoundError:
        log_fh.close()
        raise RuntimeError("`ssh` client (OpenSSH) not found on PATH.")
    log_fh.close()

    rec = {
        "pid": proc.pid,
        "port": port,
        "remote_port": int(remote_port),
        "url": f"http://127.0.0.1:{port}",
        "session": session,
        "started_at": time.time(),
        "started_at_iso": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "log": log_path,
    }
    atomic_write_json(rec_path, rec)

    ok, detail = wait_tunnel_ready(proc.pid, port, timeout=timeout)
    if not ok:
        log_tail = ""
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
                log_tail = tail_text(lf.read(), 800)
        except Exception:
            pass
        kill_tree(proc.pid)
        for path in (rec_path, log_path):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
        raise RuntimeError(
            f"WebUI tunnel failed to become ready on 127.0.0.1:{port} ({detail}); "
            f"ssh log: {log_tail or '(empty)'}"
        )

    _log(f"tunnel ready pid={proc.pid} url={rec['url']}")
    return rec, False


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(
        description="Helper module imported by colab_session.py for loopback-only ComfyUI WebUI SSH tunnels. "
        "Run `python scripts/colab_session.py webui --help` for CLI usage."
    ).parse_args()

