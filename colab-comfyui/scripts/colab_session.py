#!/usr/bin/env python3
"""Host-independent Colab session lifecycle, CU billing, re-attach, and TTL manager.

Works in any shell or agent runtime (Windows/macOS/Linux; zero dependency on
any external scheduler or agent host):
  - `start`: launches a named session (optional L4 timeout fallback to T4),
    records baseline CU balance and start time, and prints a live status strip.
  - `upload-manifest`: uploads `manifest.json` (transparently forwarding
    `HF_TOKEN` via a transient `0600` copy when set, never on CLI) and deletes
    the local manifest on exit 0.
  - `attach`: runs a single-line `colab ssh` command with automatic idempotent
    `--force` re-attach on transient proxy disconnects (Broken pipe), and
    records emitted `FILE:` outputs as pending downloads.
  - `download`: downloads recorded pending outputs (or explicit `--file`s)
    from `/content/ComfyUI/output/`, verifies non-empty local files, and clears
    them from the session's pending-download guard.
  - `webui`: opens (or stops) a local loopback-only SSH tunnel (127.0.0.1) to
    ComfyUI WebUI, optionally bootstrapping ComfyUI with `--preview-only` and
    converting/uploading an API or UI workflow JSON into ComfyUI's sidebar.
  - `ttl`: spawns a detached local background watchdog that stops ONLY the
    named session after N minutes unless renewed or stopped first.
  - `status`: prints active sessions, WebUI tunnel state, pending downloads,
    live burn rate, CU balance, and TTL.
  - `stop`: refuses to stop a running session that still has unverified pending
    downloads (unless `--force`), stops any local WebUI tunnel and TTL
    watchdog, stops the named session (or `--all`), and prints elapsed time +
    actual CU spent + balance.
"""

import argparse
import datetime
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import api_to_ui  # noqa: E402
import webui_tunnel  # noqa: E402


def default_state_file() -> str:
    base = os.environ.get("COLAB_COMFY_STATE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "colab-comfyui"
    )
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "sessions.json")


def resolve_colab_cmd(explicit: str | None) -> list[str]:
    cand = explicit or os.environ.get("COLAB_CLI") or shutil.which("colab") or "colab"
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


DEFAULT_COLAB_TIMEOUTS: dict[str, int] = {
    "sessions": 60,
    "usage": 60,
    "stop": 180,
    "upload": 180,
    "download": 180,
    "new": 180,
}


def default_timeout_for(args: list[str]) -> int:
    subcmd = args[0] if args else ""
    return DEFAULT_COLAB_TIMEOUTS.get(subcmd, 120)


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def run_colab(base_cmd: list[str], args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    effective_timeout = default_timeout_for(args) if timeout is None else timeout
    kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(base_cmd + args, **kwargs)
    try:
        out, err = proc.communicate(timeout=effective_timeout)
        return subprocess.CompletedProcess(base_cmd + args, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        try:
            proc.communicate(timeout=3)
        except Exception:
            pass
        raise


def parse_usage(text: str) -> dict:
    bal = None
    rate = None
    active = None
    m = re.search(r"Current balance:\s*([0-9.]+)", text)
    if m:
        bal = float(m.group(1))
    m = re.search(r"Usage rate:\s*([0-9.]+)/hr", text)
    if m:
        rate = float(m.group(1))
    m = re.search(r"Active assignments:\s*(\d+)", text)
    if m:
        active = int(m.group(1))
    return {"balance": bal, "rate": rate, "active": active}


def parse_sessions(text: str) -> list[dict]:
    items = []
    for line in text.splitlines():
        m = re.match(r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*([^|]+)", line.strip())
        if m:
            items.append({"name": m.group(1), "id": m.group(2), "hardware": m.group(3).strip()})
    return items


def load_state(path: str) -> dict:
    if not os.path.exists(path):
        return {"sessions": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and isinstance(d.get("sessions"), dict):
            return d
    except Exception:
        pass
    return {"sessions": {}}


def save_state(path: str, state: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def normalize_rel_output_path(raw: str) -> str:
    """Normalize a ComfyUI output relative path and reject traversal/absolute paths."""
    rel = raw.strip().replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    if not rel or rel.startswith("/") or os.path.isabs(rel) or ":" in rel.split("/")[0]:
        raise ValueError(f"Unsafe output path: {raw!r}")
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Unsafe output path: {raw!r}")
    return "/".join(parts)


def _record_pending_downloads(state_file: str, session: str, rel_paths: list[str]) -> list[str]:
    if not rel_paths or not session or session == "?":
        return []
    state = load_state(state_file)
    entry = state["sessions"].get(session, {})
    existing = list(entry.get("pending_downloads") or [])
    seen = set(existing)
    added = False
    for raw in rel_paths:
        try:
            norm = normalize_rel_output_path(raw)
        except ValueError:
            continue
        if norm not in seen:
            existing.append(norm)
            seen.add(norm)
            added = True
    if not added:
        return existing
    state["sessions"].setdefault(session, {})["pending_downloads"] = existing
    save_state(state_file, state)
    return existing


def _clear_pending_downloads(state_file: str, session: str, downloaded: list[str]) -> list[str]:
    state = load_state(state_file)
    entry = state["sessions"].get(session)
    if not entry:
        return []
    done_set = set(downloaded)
    remaining = [p for p in (entry.get("pending_downloads") or []) if p not in done_set]
    if remaining:
        entry["pending_downloads"] = remaining
    else:
        entry.pop("pending_downloads", None)
    save_state(state_file, state)
    return remaining


def _format_pending_list(pending: list[str], limit: int = 8) -> str:
    if len(pending) <= limit:
        return ", ".join(pending)
    return ", ".join(pending[:limit]) + f", ... (+{len(pending) - limit} more)"


def cancel_ttl_entry(entry: dict) -> None:
    pid = entry.get("ttl_pid")
    if pid and pid != os.getpid():
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
            else:
                os.kill(int(pid), 15)
        except Exception:
            pass
    entry.pop("ttl_token", None)
    entry.pop("ttl_expires_at", None)
    entry.pop("ttl_pid", None)


def format_status_strip(sessions: list[dict], usage: dict, state: dict, focus: str | None = None) -> str:
    bal_s = f"{usage['balance']:.2f} CU" if usage.get("balance") is not None else "? CU"
    rate_s = f"{usage['rate']:.2f} CU/hr" if usage.get("rate") is not None else "? CU/hr"
    if not sessions:
        return f"⚪ Colab 无运行会话 · 0.00 CU/hr · 余额 {bal_s}"

    target = next((s for s in sessions if focus and s["name"] == focus), sessions[0])
    extra = f"（另有 {len(sessions) - 1} 个会话）" if len(sessions) > 1 else ""
    st = state.get("sessions", {}).get(target["name"], {}) if target["name"] != "?" else {}
    ttl_part = ""
    exp = st.get("ttl_expires_at")
    if exp and exp > time.time():
        dt_str = datetime.datetime.fromtimestamp(exp).strftime("%H:%M:%S")
        ttl_part = f" · 将于 {dt_str} 自动停机"
    return f"🟢 Colab [{target['name']}] {target['hardware']} 运行中{extra} · {rate_s} · 余额 {bal_s}{ttl_part}"


def cmd_start(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    state = load_state(args.state_file)

    sess_out = run_colab(base, ["sessions"])
    existing = parse_sessions(sess_out.stdout + "\n" + sess_out.stderr)
    usage_before = parse_usage(run_colab(base, ["usage"]).stdout)

    if any(s["name"] == args.session for s in existing):
        print(f"REUSING_SESSION {args.session}")
    else:
        started = False
        if args.try_l4 > 0 and args.gpu.upper() == "T4":
            try:
                res = run_colab(base, ["new", "-s", args.session, "--gpu", "L4"], timeout=args.try_l4)
                if res.returncode == 0:
                    print(f"CREATED {args.session} (L4)")
                    started = True
                else:
                    print(f"L4_FAILED (rc={res.returncode}), falling back to T4", file=sys.stderr)
            except subprocess.TimeoutExpired:
                print(f"L4_TIMEOUT_{args.try_l4}s, falling back to T4", file=sys.stderr)
        if not started:
            new_timeout = default_timeout_for(["new"])
            try:
                res = run_colab(base, ["new", "-s", args.session, "--gpu", args.gpu], timeout=new_timeout)
            except subprocess.TimeoutExpired:
                print(
                    f"ERROR: `colab new -s {args.session} --gpu {args.gpu}` timed out after {new_timeout}s. "
                    "Check `colab sessions` and stop any unnamed/orphan endpoint (`colab stop -s <id>`) before retrying.",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            if res.returncode != 0:
                sys.stderr.write(res.stdout + res.stderr)
                raise SystemExit(res.returncode)
            print(f"CREATED {args.session} ({args.gpu})")

        entry = state["sessions"].setdefault(args.session, {})
        cancel_ttl_entry(entry)
        entry.pop("pending_downloads", None)
        entry["started_at"] = time.time()
        entry["start_balance"] = usage_before.get("balance")
        save_state(args.state_file, state)

    sessions_now = parse_sessions(run_colab(base, ["sessions"]).stdout)
    usage_now = parse_usage(run_colab(base, ["usage"]).stdout)
    print(format_status_strip(sessions_now, usage_now, state, focus=args.session))


def state_dir_for(state_file: str) -> str:
    d = os.path.dirname(os.path.abspath(state_file))
    os.makedirs(d, exist_ok=True)
    return d


def cmd_status(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    state = load_state(args.state_file)
    sdir = state_dir_for(args.state_file)
    s_res = run_colab(base, ["sessions"])
    u_res = run_colab(base, ["usage"])
    sessions = parse_sessions(s_res.stdout)
    usage = parse_usage(u_res.stdout)
    seen_names = set()
    for s in sessions:
        is_unnamed = s["name"] == "?"
        if not is_unnamed:
            seen_names.add(s["name"])
        st = {} if is_unnamed else state["sessions"].get(s["name"], {})
        exp = st.get("ttl_expires_at")
        ttl_s = f" ttl={datetime.datetime.fromtimestamp(exp).strftime('%H:%M:%S')}" if exp and exp > time.time() else ""
        print(f"  [{s['name']}] {s['hardware']} ({s['id']}){ttl_s}")
        if not is_unnamed:
            w_info = webui_tunnel.inspect_webui_tunnel(sdir, s["name"])
            print(f"    {webui_tunnel.format_webui_status(w_info)}")
            pending = st.get("pending_downloads") or []
            if pending:
                print(f"    pending downloads: {len(pending)} ({_format_pending_list(pending)})")
    if args.session and args.session != "?" and args.session not in seen_names:
        w_info = webui_tunnel.inspect_webui_tunnel(sdir, args.session)
        if w_info.get("state") in ("running", "stale"):
            print(f"  [{args.session}] {webui_tunnel.format_webui_status(w_info)}")
    print(format_status_strip(sessions, usage, state, focus=args.session))


def cmd_stop(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    state = load_state(args.state_file)
    sdir = state_dir_for(args.state_file)
    sessions_before = parse_sessions(run_colab(base, ["sessions"]).stdout)

    if args.all:
        targets: list[tuple[str, str | None]] = [(s["name"], s["id"]) for s in sessions_before]
    else:
        matched = [s for s in sessions_before if s["name"] == args.session or s["id"] == args.session]
        targets = [(s["name"], s["id"]) for s in matched] if matched else [(args.session, None)]

    blocked: list[tuple[str, list[str]]] = []
    for name, sess_id in targets:
        if sess_id is None or not name or name == "?":
            continue
        pending = list(state["sessions"].get(name, {}).get("pending_downloads") or [])
        if pending:
            blocked.append((name, pending))

    if blocked and not args.force:
        for name, pending in blocked:
            print(
                f"REFUSED: session [{name}] has {len(pending)} unverified output file(s) pending download: "
                f"{_format_pending_list(pending)}",
                file=sys.stderr,
            )
            print(
                f"  Download first: python scripts/colab_session.py download -s {name} -o ./out",
                file=sys.stderr,
            )
            print(
                f"  Or if already downloaded / intentionally discarding: python scripts/colab_session.py stop -s {name} --force",
                file=sys.stderr,
            )
        raise SystemExit(2)

    if blocked and args.force:
        for name, pending in blocked:
            print(
                f"WARN: force-stopping [{name}] with {len(pending)} unconfirmed download(s): "
                f"{_format_pending_list(pending)}",
                file=sys.stderr,
            )

    stopped = []
    for name, sess_id in targets:
        is_unnamed = not name or name == "?"
        if not is_unnamed:
            stopped_tunnel = webui_tunnel.stop_webui_tunnel(sdir, name, wait_remote_release=True)
            if stopped_tunnel:
                print(
                    f"WEBUI_STOPPED [{name}] pid={stopped_tunnel.get('pid')} port={stopped_tunnel.get('port')}"
                )
            entry = state["sessions"].get(name, {})
            cancel_ttl_entry(entry)
        else:
            entry = {}

        if sess_id is not None:
            stop_id = sess_id if is_unnamed else name
            res = run_colab(base, ["stop", "-s", stop_id])
            if res.returncode != 0 and sess_id and stop_id != sess_id:
                res = run_colab(base, ["stop", "-s", sess_id])
            display_name = sess_id if is_unnamed else name
            if res.returncode == 0:
                stopped.append((display_name, entry.get("started_at"), entry.get("start_balance")))
            else:
                sys.stderr.write(res.stdout + res.stderr)

        if not is_unnamed:
            state["sessions"].pop(name, None)

    save_state(args.state_file, state)
    sessions_after = parse_sessions(run_colab(base, ["sessions"]).stdout)
    usage_after = parse_usage(run_colab(base, ["usage"]).stdout)

    for name, started_at, start_bal in stopped:
        parts = [f"STOPPED [{name}]"]
        if started_at:
            mins = (time.time() - started_at) / 60.0
            parts.append(f"duration={mins:.1f}m")
        if start_bal is not None and usage_after.get("balance") is not None:
            spent = max(0.0, start_bal - usage_after["balance"])
            parts.append(f"spent={spent:.2f} CU")
        print(" | ".join(parts))

    print(format_status_strip(sessions_after, usage_after, state))


def cmd_ttl(args: argparse.Namespace) -> None:
    state = load_state(args.state_file)
    entry = state["sessions"].setdefault(args.session, {})
    cancel_ttl_entry(entry)

    if args.minutes <= 0:
        save_state(args.state_file, state)
        print(f"TTL_CLEARED [{args.session}]")
        return

    token = secrets.token_hex(8)
    expires_at = time.time() + args.minutes * 60
    entry["ttl_token"] = token
    entry["ttl_expires_at"] = expires_at
    save_state(args.state_file, state)

    watch_cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--state-file",
        args.state_file,
    ]
    if args.colab:
        watch_cmd += ["--colab", args.colab]
    watch_cmd += [
        "_watchdog",
        "--session",
        args.session,
        "--token",
        token,
        "--seconds",
        str(int(args.minutes * 60)),
    ]

    popen_kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(watch_cmd, **popen_kwargs)
    entry["ttl_pid"] = proc.pid
    save_state(args.state_file, state)

    dt_str = datetime.datetime.fromtimestamp(expires_at).strftime("%Y-%m-%d %H:%M:%S")
    print(f"TTL_ARMED [{args.session}] minutes={args.minutes} stop_at={dt_str} pid={proc.pid}")


def cmd_watchdog(args: argparse.Namespace) -> None:
    time.sleep(max(1, args.seconds))
    state = load_state(args.state_file)
    entry = state["sessions"].get(args.session)
    if not entry or entry.get("ttl_token") != args.token:
        return  # Renewed or manually stopped

    base = resolve_colab_cmd(args.colab)
    sdir = state_dir_for(args.state_file)
    webui_tunnel.stop_webui_tunnel(sdir, args.session, wait_remote_release=False)
    sessions_before = parse_sessions(run_colab(base, ["sessions"]).stdout)
    receipt = os.path.join(sdir, "last_autostop.txt")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    matched = next((s for s in sessions_before if s["name"] == args.session), None)
    if matched is None:
        state["sessions"].pop(args.session, None)
        save_state(args.state_file, state)
        with open(receipt, "w", encoding="utf-8") as f:
            f.write(
                f"{now_str} | already-gone [{args.session}] | ttl expired after session disappeared (reclaimed/stopped externally)\n"
            )
        return

    res = run_colab(base, ["stop", "-s", args.session])
    if res.returncode != 0 and matched.get("id") and matched["id"] != args.session:
        run_colab(base, ["stop", "-s", matched["id"]])
    usage_after = parse_usage(run_colab(base, ["usage"]).stdout)
    started_at = entry.get("started_at")
    start_bal = entry.get("start_balance")
    pending = list(entry.get("pending_downloads") or [])
    state["sessions"].pop(args.session, None)
    save_state(args.state_file, state)

    spent_s = (
        f"{max(0.0, start_bal - usage_after['balance']):.2f} CU"
        if start_bal is not None and usage_after.get("balance") is not None
        else "? CU"
    )
    dur_s = f"{(time.time() - started_at) / 60.0:.1f}m" if started_at else "?m"
    bal_s = f"{usage_after['balance']:.2f} CU" if usage_after.get("balance") is not None else "? CU"
    pending_note = (
        f" | unverified_pending_downloads={len(pending)} ({_format_pending_list(pending)})" if pending else ""
    )
    with open(receipt, "w", encoding="utf-8") as f:
        f.write(
            f"{now_str} | auto-stopped [{args.session}] | duration={dur_s} | spent={spent_s} | balance={bal_s}{pending_note}\n"
        )


def resolve_hf_token(env_name: str | None = None, disable: bool = False) -> tuple[str | None, str | None]:
    if disable:
        return None, None
    if env_name:
        val = os.environ.get(env_name, "").strip()
        if not val:
            raise RuntimeError(f"Environment variable {env_name} is unset or empty")
        return val, env_name
    for cand in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(cand, "").strip()
        if val:
            return val, cand
    return None, None


def redact_secret(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def cmd_upload_manifest(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    if not os.path.isfile(args.local_path):
        raise FileNotFoundError(args.local_path)

    hf_token, hf_token_src = resolve_hf_token(
        env_name=getattr(args, "hf_token_env", None),
        disable=getattr(args, "no_hf_token", False),
    )

    tmp_dir: str | None = None
    tmp_path: str | None = None
    upload_path = args.local_path
    try:
        if hf_token:
            with open(args.local_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            if not isinstance(manifest_data, dict):
                raise ValueError(f"Manifest must be a JSON object: {args.local_path}")
            payload = dict(manifest_data)
            payload["hf_token"] = hf_token
            tmp_dir = tempfile.mkdtemp(prefix="colab_manifest_")
            if os.name != "nt":
                os.chmod(tmp_dir, 0o700)
            tmp_path = os.path.join(tmp_dir, os.path.basename(args.local_path) or "manifest.json")
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as tf:
                json.dump(payload, tf, ensure_ascii=False, indent=2)
            upload_path = tmp_path
            print(f"HF_TOKEN hf_token=set ({hf_token_src})")
        else:
            print("HF_TOKEN hf_token=unset")

        res = run_colab(base, ["upload", "-s", args.session, upload_path, args.remote_path])
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if res.stdout:
        sys.stdout.write(redact_secret(res.stdout, hf_token))
    if res.stderr:
        sys.stderr.write(redact_secret(res.stderr, hf_token))
    if res.returncode != 0:
        raise SystemExit(res.returncode)
    if not args.keep:
        try:
            os.remove(args.local_path)
            print(f"DELETED_LOCAL {args.local_path}")
        except OSError as e:
            print(f"WARN: uploaded but failed to delete {args.local_path}: {e}", file=sys.stderr)


def run_attach_ssh(
    base: list[str],
    session: str,
    remote: list[str],
    retries: int = 2,
    force: bool = False,
    log_out: str | None = None,
    out_stream=None,
    state_file: str | None = None,
) -> None:
    stream = out_stream if out_stream is not None else sys.stdout
    log_fh = None
    seen_files: list[str] = []
    seen_files_set: set[str] = set()
    if log_out:
        os.makedirs(os.path.dirname(os.path.abspath(log_out)), exist_ok=True)
        log_fh = open(log_out, "w", encoding="utf-8")

    try:
        for attempt in range(1, retries + 2):
            ssh_args = ["ssh"]
            if attempt > 1 or force:
                ssh_args.append("--force")
            ssh_args += ["-s", session, "--"] + remote
            proc = subprocess.Popen(
                base + ssh_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            saw_done = False
            saw_early_exit = False
            assert proc.stdout is not None
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                if log_fh is not None:
                    log_fh.write(line)
                    log_fh.flush()
                stripped = line.strip()
                if stripped.startswith("FILE:"):
                    rel = stripped[len("FILE:"):].strip()
                    if rel and rel not in seen_files_set:
                        seen_files.append(rel)
                        seen_files_set.add(rel)
                    saw_done = True
                elif "=== DONE ===" in line or line.startswith("PREVIEW_READY"):
                    saw_done = True
                if "=== EXITED_EARLY ===" in line:
                    saw_early_exit = True
            rc = proc.wait()
            if rc == 0 or saw_done:
                return
            if saw_early_exit or attempt > retries:
                raise SystemExit(rc or 1)
            msg = f"[colab_session] SSH disconnected (rc={rc}); re-attaching ({attempt}/{retries})...\n"
            stream.write(msg)
            stream.flush()
            if log_fh is not None:
                log_fh.write(msg)
                log_fh.flush()
            time.sleep(3)
    finally:
        if log_fh is not None:
            log_fh.close()
        if state_file and seen_files:
            pending = _record_pending_downloads(state_file, session, seen_files)
            if pending:
                print(
                    f"[colab_session] DOWNLOAD_REQUIRED: {len(pending)} file(s) pending download on [{session}] "
                    f"({_format_pending_list(pending)}). Run `python scripts/colab_session.py download -s {session} -o ./out` "
                    f"before `stop`.",
                    file=sys.stderr,
                    flush=True,
                )


def cmd_attach(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    remote = args.remote_cmd
    if remote and remote[0] == "--":
        remote = remote[1:]
    if not remote:
        raise SystemExit("Pass the remote command after `--`, e.g. `-- bash /content/watch_gen.sh`")
    run_attach_ssh(
        base=base,
        session=args.session,
        remote=remote,
        retries=args.retries,
        force=args.force,
        log_out=args.log_out,
        out_stream=sys.stdout,
        state_file=args.state_file,
    )


def cmd_download(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    state = load_state(args.state_file)
    entry = state["sessions"].get(args.session, {})
    raw_files = list(args.file) if args.file else list(entry.get("pending_downloads") or [])
    if not raw_files:
        print(f"NO_PENDING_DOWNLOADS [{args.session}]")
        return

    targets: list[str] = []
    seen: set[str] = set()
    for raw in raw_files:
        try:
            norm = normalize_rel_output_path(raw)
        except ValueError as e:
            raise SystemExit(str(e))
        if norm not in seen:
            targets.append(norm)
            seen.add(norm)

    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    remote_root = args.remote_output_dir.rstrip("/")

    downloaded: list[str] = []
    failed: list[str] = []
    for rel in targets:
        remote_path = f"{remote_root}/{rel}"
        local_path = os.path.join(out_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        res = run_colab(base, ["download", "-s", args.session, remote_path, local_path])
        if res.returncode != 0:
            if res.stdout:
                sys.stderr.write(res.stdout)
            if res.stderr:
                sys.stderr.write(res.stderr)
            print(f"DOWNLOAD_FAILED {rel} (rc={res.returncode})", file=sys.stderr)
            failed.append(rel)
            continue
        if not os.path.isfile(local_path) or os.path.getsize(local_path) <= 0:
            print(f"DOWNLOAD_FAILED {rel} (local file missing or empty: {local_path})", file=sys.stderr)
            failed.append(rel)
            continue
        size = os.path.getsize(local_path)
        downloaded.append(rel)
        print(f"DOWNLOADED {rel} -> {local_path} ({size} bytes)")

    remaining = (
        list(entry.get("pending_downloads") or [])
        if args.keep_pending
        else _clear_pending_downloads(args.state_file, args.session, downloaded)
    )

    if failed:
        raise SystemExit(
            f"FAILED downloading {len(failed)}/{len(targets)} file(s) from [{args.session}]: "
            f"{_format_pending_list(failed)}. Remaining pending: {len(remaining)}."
        )
    if remaining:
        print(f"PARTIAL_DOWNLOAD [{args.session}] downloaded={len(downloaded)} remaining={len(remaining)}")
    else:
        print(f"ALL_DOWNLOADED [{args.session}] count={len(downloaded)} dir={out_dir}")


def _probe_remote_comfy(base: list[str], session: str, remote_port: int) -> bool:
    probe_cmd = (
        f"curl -fsS --max-time 2 http://127.0.0.1:{int(remote_port)}/api/system_stats "
        ">/dev/null 2>&1 && echo COMFY_UP || echo COMFY_DOWN"
    )
    res = run_colab(base, ["ssh", "--force", "-s", session, "--", "bash", "-lc", probe_cmd], timeout=30)
    return "COMFY_UP" in (res.stdout or "")


def _bootstrap_preview_comfy(
    base: list[str],
    session: str,
    remote_port: int,
    skip_deps: bool = False,
) -> None:
    run_comfy_local = os.path.join(_SCRIPTS_DIR, "run_comfy.py")
    watch_gen_local = os.path.join(_SCRIPTS_DIR, "watch_gen.sh")
    print(f"[webui] uploading runner scripts to session '{session}' for --preview-only setup...", file=sys.stderr, flush=True)
    for local_p, remote_p in (
        (run_comfy_local, "/content/run_comfy.py"),
        (watch_gen_local, "/content/watch_gen.sh"),
    ):
        res = run_colab(base, ["upload", "-s", session, local_p, remote_p])
        if res.returncode != 0:
            sys.stderr.write(res.stdout + res.stderr)
            raise SystemExit(res.returncode)

    remote_cmd = [
        "env",
        "PIDFILE=/content/preview_comfy.pid",
        "GEN_LOG=/content/preview_comfy.log",
        "bash",
        "/content/watch_gen.sh",
        "--preview-only",
        "--port",
        str(int(remote_port)),
    ]
    if skip_deps:
        remote_cmd.append("--skip-deps")

    print(f"[webui] starting ComfyUI preview bootstrap on remote 127.0.0.1:{remote_port}...", file=sys.stderr, flush=True)
    run_attach_ssh(
        base=base,
        session=session,
        remote=remote_cmd,
        retries=2,
        force=True,
        out_stream=sys.stderr,
    )
    # Give remote sshd a moment to release the single SSH connection slot before tunneling
    time.sleep(1.0)


def cmd_webui(args: argparse.Namespace) -> None:
    sdir = state_dir_for(args.state_file)
    is_stop = bool(args.stop or args.action == "stop")
    if is_stop:
        rec = webui_tunnel.stop_webui_tunnel(sdir, args.session, wait_remote_release=True)
        if rec:
            print(f"WEBUI_STOPPED [{args.session}] pid={rec.get('pid')} port={rec.get('port')}")
        else:
            print(f"WEBUI_NOT_RUNNING [{args.session}]")
        return

    if args.workflow and not os.path.isfile(args.workflow):
        raise SystemExit(f"Workflow file not found: {args.workflow}")

    base = resolve_colab_cmd(args.colab)
    sessions = parse_sessions(run_colab(base, ["sessions"]).stdout)
    if not any(s["name"] == args.session for s in sessions):
        raise SystemExit(
            f"Colab session '{args.session}' is not active; start it first with "
            f"`python scripts/colab_session.py start -s {args.session}`."
        )

    info = webui_tunnel.inspect_webui_tunnel(sdir, args.session)
    reused = False
    rec: dict | None = None

    if info.get("state") == "running":
        running_port = int(info["port"])
        running_remote = int(info["remote_port"])
        if args.port is not None and int(args.port) != running_port:
            raise SystemExit(
                f"WebUI tunnel for '{args.session}' is already running on 127.0.0.1:{running_port} "
                f"(pid={info['pid']}); run `webui -s {args.session} --stop` first to change ports."
            )
        if int(args.remote_port) != running_remote:
            raise SystemExit(
                f"WebUI tunnel for '{args.session}' is already forwarding remote port {running_remote} "
                f"(pid={info['pid']}); run `webui -s {args.session} --stop` first."
            )
        code, _ = webui_tunnel.http_get_loopback(
            f"http://127.0.0.1:{running_port}/api/system_stats", timeout=3.0
        )
        if code == 200:
            if args.setup:
                print(
                    f"[webui] ComfyUI already reachable via existing tunnel ({info['url']}); skipping --setup",
                    file=sys.stderr,
                    flush=True,
                )
            rec = info["record"]
            reused = True
        else:
            print(
                f"[webui] existing tunnel pid={info['pid']} unhealthy (HTTP {code}); restarting",
                file=sys.stderr,
                flush=True,
            )
            webui_tunnel.stop_webui_tunnel(sdir, args.session, wait_remote_release=True)
    elif info.get("state") == "stale":
        webui_tunnel.stop_webui_tunnel(sdir, args.session, wait_remote_release=False)

    if not reused:
        need_setup = bool(args.setup)
        if not need_setup:
            print(
                f"[webui] checking if ComfyUI is listening on remote 127.0.0.1:{args.remote_port}...",
                file=sys.stderr,
                flush=True,
            )
            if _probe_remote_comfy(base, args.session, args.remote_port):
                print("[webui] ComfyUI is already running on remote session.", file=sys.stderr, flush=True)
                time.sleep(1.0)
            else:
                print(
                    "[webui] ComfyUI is not listening yet; bootstrapping with --preview-only (no models)...",
                    file=sys.stderr,
                    flush=True,
                )
                need_setup = True

        if need_setup:
            _bootstrap_preview_comfy(base, args.session, args.remote_port, skip_deps=args.skip_deps)

        try:
            rec, reused = webui_tunnel.start_webui_tunnel(
                state_dir=sdir,
                session=args.session,
                colab_cmd=base,
                local_port=args.port,
                remote_port=args.remote_port,
                timeout=args.timeout,
            )
        except Exception as e:
            raise SystemExit(str(e))

    assert rec is not None
    if args.workflow:
        api_to_ui.prepare_and_upload_workflow(
            args.workflow,
            rec["url"],
            explicit_name=args.workflow_name,
            warn_stream=sys.stderr,
        )

    print(rec["url"])
    if args.open:
        webui_tunnel.open_browser(rec["url"])


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description="Host-independent Colab session lifecycle & TTL manager.")
    ap.add_argument("--colab", help="Path to colab executable/wrapper (default: COLAB_CLI env or `colab` on PATH)")
    ap.add_argument("--state-file", default=default_state_file(), help="Local session state JSON path")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="Start (or reuse) a named Colab session and record baseline CU")
    p_start.add_argument("-s", "--session", default="comfy")
    p_start.add_argument("--gpu", default="T4")
    p_start.add_argument("--try-l4", type=int, default=0, help="Try L4 with N-second timeout before falling back to --gpu")
    p_start.set_defaults(func=cmd_start)

    p_status = sub.add_parser("status", help="Show active sessions, burn rate, balance, and TTL")
    p_status.add_argument("-s", "--session", default="comfy")
    p_status.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="Stop a named session (or --all) and print CU bill")
    p_stop.add_argument("-s", "--session", default="comfy")
    p_stop.add_argument("--all", action="store_true", help="Stop all active sessions on the account")
    p_stop.add_argument(
        "--force",
        action="store_true",
        help="Stop even if recorded FILE: outputs have not been verified as downloaded",
    )
    p_stop.set_defaults(func=cmd_stop)

    p_ttl = sub.add_parser("ttl", help="Arm a host-independent background auto-stop watchdog (0 cancels)")
    p_ttl.add_argument("-s", "--session", default="comfy")
    p_ttl.add_argument("--minutes", type=float, default=5.0)
    p_ttl.set_defaults(func=cmd_ttl)

    p_up = sub.add_parser("upload-manifest", help="Upload manifest.json to Colab (forwarding HF_TOKEN if set) and delete the local copy")
    p_up.add_argument("-s", "--session", default="comfy")
    p_up.add_argument("local_path", help="Local manifest.json path")
    p_up.add_argument("--remote-path", default="/content/manifest.json")
    p_up.add_argument("--keep", action="store_true", help="Keep local manifest file after upload")
    p_up.add_argument(
        "--hf-token-env",
        default=None,
        help="Local env var holding an HF token to forward transiently (default: HF_TOKEN, fallback HUGGING_FACE_HUB_TOKEN)",
    )
    p_up.add_argument(
        "--no-hf-token",
        action="store_true",
        help="Do not forward any local Hugging Face token (force anonymous HF downloads)",
    )
    p_up.set_defaults(func=cmd_upload_manifest)

    p_att = sub.add_parser("attach", help="Run a single-line colab ssh command with automatic --force re-attach")
    p_att.add_argument("-s", "--session", default="comfy")
    p_att.add_argument("--retries", type=int, default=2)
    p_att.add_argument("--force", action="store_true")
    p_att.add_argument("--log-out", help="Tee output to a local log file (for recipe.py record-timing --from-log)")
    p_att.add_argument("remote_cmd", nargs=argparse.REMAINDER)
    p_att.set_defaults(func=cmd_attach)

    p_dl = sub.add_parser(
        "download",
        help="Download pending (or explicit --file) ComfyUI outputs, verify size > 0, and clear the stop guard",
    )
    p_dl.add_argument("-s", "--session", default="comfy")
    p_dl.add_argument("-o", "--output-dir", required=True, help="Local directory to save downloaded outputs")
    p_dl.add_argument(
        "--file",
        action="append",
        default=[],
        help="Specific relative path under /content/ComfyUI/output (repeatable; defaults to all recorded pending files)",
    )
    p_dl.add_argument("--remote-output-dir", default="/content/ComfyUI/output")
    p_dl.add_argument("--keep-pending", action="store_true", help="Do not clear pending_downloads after download")
    p_dl.set_defaults(func=cmd_download)

    p_webui = sub.add_parser(
        "webui",
        help="Open or stop a loopback-only SSH tunnel (127.0.0.1) to ComfyUI WebUI, with optional preview setup & workflow upload",
    )
    p_webui.add_argument(
        "action",
        nargs="?",
        choices=["start", "stop"],
        default=None,
        help="Optional action ('start' or 'stop'; alias for --stop)",
    )
    p_webui.add_argument("-s", "--session", default="comfy")
    p_webui.add_argument("--stop", action="store_true", help="Stop only this session's local WebUI SSH tunnel")
    p_webui.add_argument(
        "--port",
        type=int,
        default=None,
        help="Local loopback port (default: 8188, or auto-select a free port if 8188 is busy)",
    )
    p_webui.add_argument("--remote-port", type=int, default=8188, help="Remote ComfyUI port on Colab (default: 8188)")
    p_webui.add_argument(
        "--setup",
        action="store_true",
        help="Upload run_comfy.py and bootstrap ComfyUI via --preview-only (no model downloads) before tunneling",
    )
    p_webui.add_argument(
        "--skip-deps",
        action="store_true",
        help="Pass --skip-deps when bootstrapping ComfyUI (e.g. warm session)",
    )
    p_webui.add_argument(
        "--workflow",
        default=None,
        help="Local API-format or UI-format workflow JSON to convert (if API) and upload into ComfyUI's Workflows sidebar",
    )
    p_webui.add_argument(
        "--workflow-name",
        default=None,
        help="Optional target name (without .json) for --workflow in ComfyUI's Workflows sidebar",
    )
    p_webui.add_argument("--open", action="store_true", help="Open the local WebUI URL in the default browser")
    p_webui.add_argument("--timeout", type=float, default=45.0, help="Seconds to wait for /api/system_stats HTTP 200")
    p_webui.set_defaults(func=cmd_webui)

    p_wd = sub.add_parser("_watchdog", help=argparse.SUPPRESS)
    p_wd.add_argument("-s", "--session", required=True)
    p_wd.add_argument("--token", required=True)
    p_wd.add_argument("--seconds", type=int, required=True)
    p_wd.set_defaults(func=cmd_watchdog)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
