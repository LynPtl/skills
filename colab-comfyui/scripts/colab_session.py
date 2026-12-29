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
    `--force` re-attach on transient proxy disconnects (Broken pipe).
  - `ttl`: spawns a detached local background watchdog that stops ONLY the
    named session after N minutes unless renewed or stopped first.
  - `status`: prints active sessions, live burn rate, CU balance, and TTL.
  - `stop`: cancels any local TTL watchdog, stops the named session (or `--all`),
    and prints elapsed time + actual CU spent + updated balance.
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


def run_colab(base_cmd: list[str], args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    if timeout is None:
        return subprocess.run(base_cmd + args, capture_output=True, text=True)
    kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(base_cmd + args, **kwargs)
    try:
        out, err = proc.communicate(timeout=timeout)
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
    st = state.get("sessions", {}).get(target["name"], {})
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
            res = run_colab(base, ["new", "-s", args.session, "--gpu", args.gpu])
            if res.returncode != 0:
                sys.stderr.write(res.stdout + res.stderr)
                raise SystemExit(res.returncode)
            print(f"CREATED {args.session} ({args.gpu})")

        entry = state["sessions"].setdefault(args.session, {})
        cancel_ttl_entry(entry)
        entry["started_at"] = time.time()
        entry["start_balance"] = usage_before.get("balance")
        save_state(args.state_file, state)

    sessions_now = parse_sessions(run_colab(base, ["sessions"]).stdout)
    usage_now = parse_usage(run_colab(base, ["usage"]).stdout)
    print(format_status_strip(sessions_now, usage_now, state, focus=args.session))


def cmd_status(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    state = load_state(args.state_file)
    s_res = run_colab(base, ["sessions"])
    u_res = run_colab(base, ["usage"])
    sessions = parse_sessions(s_res.stdout)
    usage = parse_usage(u_res.stdout)
    for s in sessions:
        st = state["sessions"].get(s["name"], {})
        exp = st.get("ttl_expires_at")
        ttl_s = f" ttl={datetime.datetime.fromtimestamp(exp).strftime('%H:%M:%S')}" if exp and exp > time.time() else ""
        print(f"  [{s['name']}] {s['hardware']} ({s['id']}){ttl_s}")
    print(format_status_strip(sessions, usage, state, focus=args.session))


def cmd_stop(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    state = load_state(args.state_file)
    sessions_before = parse_sessions(run_colab(base, ["sessions"]).stdout)

    targets = [s["name"] for s in sessions_before] if args.all else [args.session]
    stopped = []
    for name in targets:
        entry = state["sessions"].get(name, {})
        cancel_ttl_entry(entry)
        if any(s["name"] == name for s in sessions_before):
            res = run_colab(base, ["stop", "-s", name])
            if res.returncode == 0:
                stopped.append((name, entry.get("started_at"), entry.get("start_balance")))
            else:
                sys.stderr.write(res.stdout + res.stderr)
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
    sessions_before = parse_sessions(run_colab(base, ["sessions"]).stdout)
    if not any(s["name"] == args.session for s in sessions_before):
        state["sessions"].pop(args.session, None)
        save_state(args.state_file, state)
        return

    run_colab(base, ["stop", "-s", args.session])
    usage_after = parse_usage(run_colab(base, ["usage"]).stdout)
    started_at = entry.get("started_at")
    start_bal = entry.get("start_balance")
    state["sessions"].pop(args.session, None)
    save_state(args.state_file, state)

    receipt = os.path.join(os.path.dirname(args.state_file), "last_autostop.txt")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    spent_s = (
        f"{max(0.0, start_bal - usage_after['balance']):.2f} CU"
        if start_bal is not None and usage_after.get("balance") is not None
        else "? CU"
    )
    dur_s = f"{(time.time() - started_at) / 60.0:.1f}m" if started_at else "?m"
    bal_s = f"{usage_after['balance']:.2f} CU" if usage_after.get("balance") is not None else "? CU"
    with open(receipt, "w", encoding="utf-8") as f:
        f.write(f"{now_str} | auto-stopped [{args.session}] | duration={dur_s} | spent={spent_s} | balance={bal_s}\n")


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


def cmd_attach(args: argparse.Namespace) -> None:
    base = resolve_colab_cmd(args.colab)
    remote = args.remote_cmd
    if remote and remote[0] == "--":
        remote = remote[1:]
    if not remote:
        raise SystemExit("Pass the remote command after `--`, e.g. `-- bash /content/watch_gen.sh`")

    log_fh = None
    if args.log_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_out)), exist_ok=True)
        log_fh = open(args.log_out, "w", encoding="utf-8")

    try:
        for attempt in range(1, args.retries + 2):
            ssh_args = ["ssh"]
            if attempt > 1 or args.force:
                ssh_args.append("--force")
            ssh_args += ["-s", args.session, "--"] + remote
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
                sys.stdout.write(line)
                sys.stdout.flush()
                if log_fh is not None:
                    log_fh.write(line)
                    log_fh.flush()
                if "=== DONE ===" in line or line.startswith("FILE:"):
                    saw_done = True
                if "=== EXITED_EARLY ===" in line:
                    saw_early_exit = True
            rc = proc.wait()
            if rc == 0 or saw_done:
                return
            if saw_early_exit or attempt > args.retries:
                raise SystemExit(rc or 1)
            msg = f"[colab_session] SSH disconnected (rc={rc}); re-attaching ({attempt}/{args.retries})...\n"
            sys.stdout.write(msg)
            sys.stdout.flush()
            if log_fh is not None:
                log_fh.write(msg)
                log_fh.flush()
            time.sleep(3)
    finally:
        if log_fh is not None:
            log_fh.close()


def main() -> None:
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

    p_wd = sub.add_parser("_watchdog", help=argparse.SUPPRESS)
    p_wd.add_argument("-s", "--session", required=True)
    p_wd.add_argument("--token", required=True)
    p_wd.add_argument("--seconds", type=int, required=True)
    p_wd.set_defaults(func=cmd_watchdog)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
