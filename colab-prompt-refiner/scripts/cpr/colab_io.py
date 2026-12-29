"""Colab CLI subprocess wrapper, SSH helpers, session/usage parsing, and state I/O."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time

from .config import (
    DEFAULT_NEW_TIMEOUT,
    LOCAL_REMOTE_BUNDLE_PATH,
    MARK_END,
    MARK_START,
    REMOTE_BUNDLE_PATH,
    REMOTE_DIR,
    die,
    get_state_path,
    log,
    read_json,
    strip_ansi,
    tail_text,
)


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


def run_colab(
    args: list[str],
    timeout: float | None = None,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess:
    cmd = resolve_colab_cmd() + args
    if timeout is None:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            input=stdin_text,
            timeout=600,
        )
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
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


def ssh_run(
    session: str,
    remote_args: list[str],
    timeout: float = 120,
    force: bool = False,
) -> subprocess.CompletedProcess:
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
        text,
        re.S,
    )
    if not m:
        return None
    try:
        import json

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
            last_err = (
                f"rc={res.returncode} stdout={tail_text(res.stdout, 300)!r} "
                f"stderr={tail_text(res.stderr, 300)!r}"
            )
        if attempt < retries:
            log(f"ssh retry {attempt + 1}/{retries} with --force: {tail_text(last_err, 200)}")
            time.sleep(3)
    raise RuntimeError(f"remote command failed ({' '.join(remote_args)}): {last_err}")


def upload_file(session: str, local_path: str, remote_path: str) -> None:
    res = run_colab(["upload", "-s", session, local_path, remote_path], timeout=180)
    if res.returncode != 0:
        raise RuntimeError(
            f"colab upload failed rc={res.returncode}: {tail_text(res.stdout + res.stderr, 400)}"
        )


def ensure_remote_dir(session: str) -> None:
    res = ssh_run(session, ["mkdir", "-p", REMOTE_DIR], timeout=45)
    if res.returncode != 0:
        raise RuntimeError(f"cannot create {REMOTE_DIR}: {tail_text(res.stdout + res.stderr, 300)}")


def upload_remote_bundle(session: str) -> None:
    if not os.path.isfile(LOCAL_REMOTE_BUNDLE_PATH):
        raise RuntimeError(f"missing remote bundle script: {LOCAL_REMOTE_BUNDLE_PATH}")
    ensure_remote_dir(session)
    upload_file(session, LOCAL_REMOTE_BUNDLE_PATH, REMOTE_BUNDLE_PATH)


def _scrub_local_file(path: str) -> None:
    try:
        if os.path.isfile(path):
            size = os.path.getsize(path)
            with open(path, "r+b") as f:
                f.write(b"\x00" * max(size, 1))
                f.flush()
    except OSError:
        pass
    try:
        os.remove(path)
    except OSError:
        pass


def upload_transient_secret(session: str, secret: str, remote_path: str) -> None:
    """Upload a secret via a temporary local file that is scrubbed and deleted immediately."""
    fd, tmp = tempfile.mkstemp(prefix="cpr_secret_", suffix=".tmp")
    try:
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(secret)
        upload_file(session, tmp, remote_path)
    finally:
        _scrub_local_file(tmp)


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
    out: dict[str, float | int | None] = {"balance": None, "rate": None, "active": None}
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
    val = get_usage().get("balance")
    return float(val) if val is not None else None


def load_state() -> dict | None:
    st = read_json(get_state_path())
    return st if isinstance(st, dict) else None


def require_state() -> dict:
    st = load_state()
    if not st or not st.get("session"):
        die(
            "未发现运行中的 Colab VLM 会话（.runtime/state.json 不存在）。"
            "请先运行 `python scripts/colab_vlm.py up`。"
        )
    return st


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
