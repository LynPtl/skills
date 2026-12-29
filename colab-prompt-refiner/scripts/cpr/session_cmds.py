"""Session lifecycle subcommands: up, status, down."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import tempfile
import time

from .colab_io import (
    create_session,
    extract_sentinel_json,
    get_balance,
    get_usage,
    list_sessions,
    load_state,
    run_colab,
    ssh_json,
    ssh_run,
    tier_from_gpu_name,
    upload_file,
    upload_remote_bundle,
    upload_transient_secret,
    wait_ssh_ready,
)
from .config import (
    DEFAULT_HEALTH_TIMEOUT,
    DEFAULT_IDLE_TIMEOUT,
    DEFAULT_PORT,
    DEFAULT_UP_TIMEOUT,
    DEFAULT_WATCHDOG_INTERVAL,
    DEFAULT_WEBUI_PORT,
    MODEL_SPECS,
    REMOTE_BUNDLE_PATH,
    REMOTE_DIR,
    REMOTE_HF_TOKEN_PATH,
    atomic_write_json,
    die,
    fmt_duration,
    format_hf_token_status,
    get_runtime_dir,
    get_session_name,
    get_state_path,
    get_webui_path,
    iso_now,
    log,
    read_json,
    resolve_hf_token,
    tail_text,
)
from .tunnel import active_webui_tunnel, http_get, local_pid_alive, stop_webui_tunnel


def print_up_summary(state: dict) -> None:
    print("VLM_UP_OK")
    print(f"session: {state.get('session')}")
    print(
        f"gpu: {state.get('gpu_name')} "
        f"(requested={state.get('gpu_requested_cli') or state.get('gpu_requested')}, "
        f"allocated={state.get('gpu_requested')}, tier={state.get('gpu_tier')})"
    )
    print(f"repo: {state.get('repo')}")
    print(f"quant: {state.get('quant')}")
    print(f"model: {state.get('model_path')}")
    print(f"mmproj: {state.get('mmproj_path') or '-'}")
    print(f"vision: {bool(state.get('vision'))}")
    print(f"hf_token: {format_hf_token_status(state.get('hf_token_source'))}")
    print(f"endpoint: http://127.0.0.1:{state.get('port', DEFAULT_PORT)} (VM-local only)")
    print(f"started_at: {state.get('started_at_iso')}")
    print(f"idle_timeout_s: {state.get('idle_timeout')}")
    print(f"watchdog_interval_s: {state.get('watchdog_interval')}")


def cmd_up(args: argparse.Namespace) -> None:
    session = get_session_name()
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

    hf_token, hf_token_source = resolve_hf_token(getattr(args, "hf_token_env", "HF_TOKEN"))
    log(f"hf_token: {format_hf_token_status(hf_token_source)}")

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

    if os.path.exists(get_webui_path()):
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
    cfg: dict = {
        "repo": spec["repo"],
        "quant": spec["quant"],
        "no_vision": bool(args.no_vision),
        "gpu_tier": gpu_tier,
        "idle_timeout": idle_timeout,
        "watchdog_interval": watchdog_interval,
        "health_timeout": health_timeout,
    }

    uploaded_token = False
    if hf_token:
        upload_transient_secret(session, hf_token, REMOTE_HF_TOKEN_PATH)
        uploaded_token = True
        cfg["hf_token_file"] = REMOTE_HF_TOKEN_PATH
        cfg["hf_token_source"] = hf_token_source

    try:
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

        launch = ssh_json(
            session,
            ["python3", REMOTE_BUNDLE_PATH, "up-launch", "--config", REMOTE_DIR + "/up_config.json"],
            timeout=60,
            retries=1,
        )
    except Exception:
        if uploaded_token:
            try:
                ssh_run(session, ["rm", "-f", REMOTE_HF_TOKEN_PATH], timeout=20, force=True)
            except Exception:
                pass
        raise

    log(f"remote bootstrap launched pid={launch.get('pid')} log={launch.get('log')}")

    deadline = time.time() + up_timeout
    t0 = time.time()
    last_stage = None
    last_report = 0.0
    summary = None
    last_tail: list[str] = []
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
            raise RuntimeError(
                "remote bootstrap failed: %s\nlog tail:\n%s" % (st.get("error"), "\n".join(last_tail))
            )
        if st.get("ok") and stage == "done":
            summary = st.get("summary") or {}
            break
    if summary is None:
        raise RuntimeError(
            f"remote bootstrap did not finish within {up_timeout:.0f}s; last stage={last_stage}; log tail:\n"
            + "\n".join(last_tail)
        )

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
        "hf_token_set": bool(hf_token),
        "hf_token_source": hf_token_source if hf_token else None,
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
    state_path = get_state_path()
    atomic_write_json(state_path, state)
    log("state written to " + state_path)
    print_up_summary(state)


def cmd_status(args: argparse.Namespace) -> None:
    state = load_state()
    sessions = list_sessions()
    usage = get_usage()
    webui_rec = read_json(get_webui_path())
    if not isinstance(webui_rec, dict):
        webui_rec = None
    webui_alive = bool(webui_rec and webui_rec.get("pid") and local_pid_alive(webui_rec.get("pid")))

    print(f"local_state: {'present' if state else 'missing'}")
    if webui_alive:
        wport = int(webui_rec.get("port") or DEFAULT_WEBUI_PORT)
        print(
            f"webui: running (pid {webui_rec.get('pid')}, port {wport}, "
            f"url http://127.0.0.1:{wport}, started_at {webui_rec.get('started_at_iso', '?')})"
        )
    elif webui_rec:
        print(f"webui: stopped (stale record, pid {webui_rec.get('pid')})")
    else:
        print("webui: stopped")

    if state:
        session = state.get("session")
        print(f"session: {session}")
        print(
            f"gpu: {state.get('gpu_name')} "
            f"(tier={state.get('gpu_tier')}, "
            f"requested={state.get('gpu_requested_cli') or state.get('gpu_requested')}, "
            f"allocated={state.get('gpu_requested')})"
        )
        print(f"repo: {state.get('repo')}")
        print(f"quant: {state.get('quant')}")
        print(f"model: {os.path.basename(state.get('model_path') or '?')}")
        print(f"vision: {bool(state.get('vision'))}")
        started = state.get("started_at")
        if started:
            uptime = time.time() - float(started)
            start_iso = state.get("started_at_iso") or datetime.datetime.fromtimestamp(
                float(started)
            ).astimezone().isoformat(timespec="seconds")
            print(f"started_at: {start_iso}")
            print(f"uptime: {fmt_duration(uptime)}")
        print(f"idle_timeout_s: {state.get('idle_timeout')}")
        sess = next((s for s in sessions if s["name"] == session), None)
        print(f"colab_session: {'active ' + sess['id'] + ' ' + sess['hardware'] if sess else 'not_found'}")
        if sess and webui_alive:
            wport = int(webui_rec.get("port") or DEFAULT_WEBUI_PORT)
            code, _body = http_get(f"http://127.0.0.1:{wport}/health", timeout=3)
            print(f"health: HTTP {code} (via local webui tunnel)")
            print(
                "remote_check: skipped (webui tunnel holds the single ssh slot; "
                "run `webui --stop` for ssh-based status)"
            )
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
    session = (state or {}).get("session") or get_session_name()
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
            log(
                f"remote cleanup: killed={remote_summary.get('killed')} "
                f"removed={len(remote_summary.get('removed') or [])} paths"
            )
        except Exception as e:
            remote_failed = True
            log(f"remote cleanup failed (continuing to stop session): {e}")
        try:
            stop_res = run_colab(["stop", "-s", session], timeout=180)
            if stop_res.returncode != 0:
                log(
                    f"colab stop rc={stop_res.returncode}: "
                    f"{tail_text((stop_res.stdout or '') + (stop_res.stderr or ''), 400)}"
                )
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

    runtime_dir = get_runtime_dir()
    if os.path.isdir(runtime_dir):
        shutil.rmtree(runtime_dir, ignore_errors=True)

    print(f"session: {session}")
    print("colab_session_present: False")
    remaining_other = [s["name"] for s in sessions_after if s["name"] != session]
    print(f"other_sessions: {', '.join(remaining_other) if remaining_other else 'none'}")
    print(
        "remote_cleanup: "
        + ("done" if remote_summary is not None else ("failed" if remote_failed else "not_needed"))
    )
    if remote_summary:
        print(f"remote_removed_count: {len(remote_summary.get('removed') or [])}")
    if state:
        if state.get("started_at"):
            print(f"duration: {fmt_duration(time.time() - float(state['started_at']))}")
        if spent is not None:
            print(f"cu_spent: {spent:.2f} CU")
    print(f"runtime_dir_cleared: {not os.path.exists(runtime_dir)}")
    if usage.get("balance") is not None:
        print(f"balance: {usage['balance']} CU")
