#!/usr/bin/env python3
"""Remote helper uploaded to /content/cpr/remote_bundle.py on the Colab VM.

Modes:
  up-launch --config PATH
  up        --config PATH
  up-status
  infer     --payload PATH
  watchdog  --idle-timeout SEC --interval SEC
  status
  down

Standalone (stdlib-only; installs huggingface_hub on the Colab VM if needed).
"""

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


def tail_lines_text(s, n=120):
    s = (s or "").replace("\n", " ").strip()
    return s[:n]


def touch_activity():
    atomic_write(LAST_ACTIVITY, "%.3f\n" % time.time())


def scrub_file(path):
    """Overwrite and remove a transient secret file; safe to call repeatedly."""
    if not path:
        return
    try:
        if os.path.isfile(path):
            size = os.path.getsize(path)
            with open(path, "r+b") as f:
                f.write(b"\x00" * max(size, 1))
                f.flush()
    except Exception:
        pass
    try:
        os.remove(path)
    except OSError:
        pass


def consume_hf_token_file(path):
    """Read HF token from a transient file and scrub/delete the file immediately."""
    if not path:
        return None
    try:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            tok = f.read().strip()
        return tok or None
    finally:
        scrub_file(path)


def redact_secret(text, secret):
    if not text or not secret:
        return text
    return text.replace(secret, "<REDACTED>")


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
    if not os.path.isdir("/proc"):
        return procs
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
        if hasattr(signal, "SIGHUP"):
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
    cfg = read_json(args.config) or {}
    token_file = cfg.get("hf_token_file") if isinstance(cfg, dict) else None
    if token_file and os.path.isfile(token_file):
        try:
            os.chmod(token_file, 0o600)
        except OSError:
            pass
    try:
        os.remove(os.path.join(CPR_DIR, "up_status.json"))
    except FileNotFoundError:
        pass
    log_path = os.path.join(CPR_DIR, "up.log")
    log_fh = open(log_path, "ab", buffering=0)
    env = os.environ.copy()
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    try:
        proc = subprocess.Popen(
            [sys.executable, BUNDLE_PATH, "up", "--config", args.config],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
            **detach_kwargs(),
        )
    except Exception:
        scrub_file(token_file)
        raise
    finally:
        log_fh.close()
    emit_json({"ok": True, "pid": proc.pid, "log": log_path})


def cmd_up_status(args):
    st = read_json(
        os.path.join(CPR_DIR, "up_status.json"),
        {"stage": "starting", "ok": False, "ts": time.time()},
    )
    if not isinstance(st, dict):
        st = {"stage": "starting", "ok": False}
    st["log_tail"] = tail_lines(os.path.join(CPR_DIR, "up.log"), 8, 240)
    emit_json(st)


def select_model_files(files, sizes, quant, need_mmproj):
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
            base = p[: m.start()]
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
        raise RuntimeError(
            "no complete GGUF matching quant %r (mmproj candidates ignored) in files: %s"
            % (quant, [base_name(p) for p in ggufs][:40])
        )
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
            return (is_split, pref, len(p), -int(sizes.get(p, 0)), p.lower())

        cands.sort(key=mm_score)
        mmproj = cands[0]
    return main_parts, mmproj


def log_up(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def ensure_hf():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        log_up("installing huggingface_hub")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    import huggingface_hub

    return huggingface_hub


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
    cmd = (
        "set -o pipefail; "
        "curl -fsSL https://raw.githubusercontent.com/keypaa/llamaup/main/install.sh | bash -s -- --no-rc"
    )
    t0 = time.time()
    res = subprocess.run(["bash", "-lc", cmd], timeout=900)
    if res.returncode != 0 or not (os.path.isfile(lp) and os.access(lp, os.X_OK)):
        raise RuntimeError(
            "llamaup install failed rc=%s; binary %s present=%s" % (res.returncode, lp, os.path.isfile(lp))
        )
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
            capture_output=True,
            text=True,
            timeout=20,
        )
        return (r.stdout or r.stderr or "").strip()
    except Exception as e:
        return "nvidia-smi failed: %r" % e


def cmd_up(args):
    cfg = read_json(args.config)
    if not isinstance(cfg, dict):
        raise RuntimeError("cannot read up config: " + args.config)
    token_file = cfg.get("hf_token_file")
    hf_token = None
    t_start = time.time()
    timings = {}
    try:
        # Consume and delete transient HF token file immediately before any cleanup or work.
        hf_token = consume_hf_token_file(token_file)
        write_status("prep")
        safe_cfg = {k: v for k, v in cfg.items() if k != "hf_token"}
        log_up("remote up started; cfg=" + json.dumps(safe_cfg, ensure_ascii=False))
        tok_source = cfg.get("hf_token_source") or "HF_TOKEN"
        log_up("hf_token: set (from %s)" % tok_source if hf_token else "hf_token: unset (anonymous)")

        os.makedirs(CPR_DIR, exist_ok=True)
        model_root = "/content/models"
        os.makedirs(model_root, exist_ok=True)
        for old in glob.glob("/tmp/cpr_*"):
            try:
                os.remove(old)
            except Exception:
                pass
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
            combined = ((vr.stdout or "") + " " + (vr.stderr or "")).strip()
            version_line = combined.splitlines()[0] if combined else "?"
        except Exception as e:
            version_line = "version check failed: %r" % e
        log_up("llama-server version: " + version_line)

        write_status("resolve")
        repo = cfg["repo"]
        quant = cfg["quant"]
        need_mmproj = not bool(cfg.get("no_vision"))
        prev_hf_env = os.environ.get("HF_TOKEN")
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token
        try:
            api = hf.HfApi(token=hf_token)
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
                got = hf.hf_hub_download(repo_id=repo, filename=rel, local_dir=model_dir, token=hf_token)
                actual = os.path.getsize(got) if os.path.isfile(got) else 0
                if expected and actual != expected:
                    raise RuntimeError("size mismatch for %s: got %d expected %d" % (rel, actual, expected))
                log_up("download done %s in %.1fs (%.2f GB)" % (rel, time.time() - tf, actual / 1e9))
                local_paths.append(got)
            timings["download_s"] = round(time.time() - t0, 1)
        finally:
            # Never leave HF_TOKEN in process env when spawning long-lived children.
            if prev_hf_env is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = prev_hf_env

        main_local = local_paths[0]
        mmproj_local = local_paths[-1] if mmproj else None
        if mmproj and len(local_paths) < 2:
            raise RuntimeError("internal error: mmproj path missing")

        write_status("start_server")
        idle_timeout = int(cfg.get("idle_timeout", 1500))
        watchdog_interval = int(cfg.get("watchdog_interval", 60))
        server_cfg = {
            "repo": repo,
            "quant": quant,
            "model_path": main_local,
            "model_files": local_paths[: len(main_parts)],
            "mmproj_path": mmproj_local,
            "vision": bool(mmproj_local),
            "port": PORT,
            "idle_timeout": idle_timeout,
            "watchdog_interval": watchdog_interval,
            "server_bin": server_bin,
            "started_at": time.time(),
        }
        atomic_write(os.path.join(CPR_DIR, "server_config.json"), json.dumps(server_cfg, ensure_ascii=False, indent=2))

        kill_matching(lambda pid, a: any("llama-server" in x for x in a[:2]), "llama-server")
        kill_matching(lambda pid, a: any("remote_bundle.py" in x for x in a) and "watchdog" in a, "watchdog")
        for pidf in ("llama-server.pid", "watchdog.pid"):
            try:
                os.remove(os.path.join(CPR_DIR, pidf))
            except FileNotFoundError:
                pass

        try:
            hr = subprocess.run([server_bin, "--help"], capture_output=True, text=True, timeout=30)
            help_text = (hr.stdout or "") + (hr.stderr or "")
        except Exception:
            help_text = ""
        extra_flags = []
        if "--reasoning-budget" in help_text:
            extra_flags += ["--reasoning-budget", "0"]
        if "--log-requests" in help_text:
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
            cmd,
            stdout=server_log_fh,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, HF_XET_HIGH_PERFORMANCE="1"),
            **detach_kwargs(),
        )
        server_log_fh.close()
        atomic_write(os.path.join(CPR_DIR, "llama-server.pid"), str(srv.pid))
        touch_activity()

        wd_env = os.environ.copy()
        wd_env["COLAB_VLM_WATCHDOG_LOCK"] = "1"
        wd = subprocess.Popen(
            [
                sys.executable,
                BUNDLE_PATH,
                "watchdog",
                "--idle-timeout",
                str(idle_timeout),
                "--interval",
                str(watchdog_interval),
            ],
            env=wd_env,
            **detach_kwargs(),
        )
        atomic_write(os.path.join(CPR_DIR, "watchdog.pid"), str(wd.pid))
        log_up(
            "llama-server pid=%d; watchdog pid=%d (idle_timeout=%ds interval=%ds)"
            % (srv.pid, wd.pid, idle_timeout, watchdog_interval)
        )

        write_status("health")
        health_timeout = float(cfg.get("health_timeout", 900))
        deadline = time.time() + health_timeout
        last_report = 0.0
        health_body = ""
        while time.time() < deadline:
            if not pid_alive(srv.pid):
                raise RuntimeError(
                    "llama-server exited during startup (rc=%s); log tail:\n%s"
                    % (srv.poll(), "\n".join(tail_lines(server_log, 20, 300)))
                )
            code, body = check_health()
            if code == 200:
                health_body = body
                break
            now = time.time()
            if now - last_report >= 10:
                last_report = now
                log_up(
                    "waiting for /health (elapsed=%.0fs, last_code=%s, body=%s)"
                    % (now - t0, code, tail_lines_text(body, 120))
                )
            time.sleep(3)
        else:
            raise RuntimeError(
                "llama-server /health not ready within %.0fs; log tail:\n%s"
                % (health_timeout, "\n".join(tail_lines(server_log, 20, 300)))
            )
        timings["load_s"] = round(time.time() - t0, 1)
        touch_activity()

        try:
            with open(server_log, "r", encoding="utf-8", errors="replace") as f:
                log_lines = f.read().splitlines()
        except Exception:
            log_lines = []
        offload = [
            ln[:240]
            for ln in log_lines
            if ("offload" in ln.lower() or "cuda0" in ln.lower() or "using device" in ln.lower())
        ][:12]
        smi = nvidia_smi()
        log_up("GPU: " + smi)
        log_up("health OK: " + health_body[:200])
        timings["total_s"] = round(time.time() - t_start, 1)
        summary = {
            "gpu_name": smi.split(",")[0].strip() if smi else "?",
            "nvidia_smi": smi,
            "repo": repo,
            "quant": quant,
            "model_files": local_paths[: len(main_parts)],
            "model_path": main_local,
            "mmproj_path": mmproj_local,
            "vision": bool(mmproj_local),
            "hf_token_set": bool(hf_token),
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
        err_msg = redact_secret(str(e), hf_token)
        tb = redact_secret(traceback.format_exc(), hf_token)
        log_up("UP_FAILED: %s\n%s" % (err_msg, tb))
        tail = "\n".join(tail_lines(os.path.join(CPR_DIR, "llama-server.log"), 8, 240))
        write_status("error", ok=False, error=err_msg + "\n" + redact_secret(tail, hf_token))
        sys.exit(1)
    finally:
        scrub_file(token_file)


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
            emit_json(
                {
                    "ok": False,
                    "status": e.code,
                    "error": tail_lines_text(err_body, 2000),
                    "elapsed_s": round(time.time() - t0, 2),
                }
            )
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
        emit_json(
            {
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
        )
    except Exception as e:
        emit_json({"ok": False, "error": "%s\n%s" % (e, traceback.format_exc()[-1200:])})


# ---------------- watchdog ----------------

def find_tbe_runtime_addr():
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
    for cmd in (["shutdown", "-h", "now"], ["poweroff"], ["systemctl", "poweroff"]):
        try:
            wlog("fallback trying " + " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            wlog(
                "%s rc=%s out=%r err=%r"
                % (cmd[0], r.returncode, (r.stdout or "").strip()[:200], (r.stderr or "").strip()[:200])
            )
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
    wlog(
        "watchdog started pid=%d idle_timeout=%.0fs interval=%.0fs TBE_RUNTIME_ADDR=%r"
        % (os.getpid(), idle_timeout, interval, find_tbe_runtime_addr())
    )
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
        "server_config": {
            k: cfg.get(k)
            for k in (
                "repo",
                "quant",
                "model_path",
                "mmproj_path",
                "vision",
                "idle_timeout",
                "watchdog_interval",
                "started_at",
            )
        },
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
    for pid in ([wd_pid] if wd_pid else []):
        if pid_alive(pid) and kill_proc(pid, signal.SIGTERM):
            killed.append(pid)
    killed += kill_matching(lambda pid, a: any("remote_bundle.py" in x for x in a) and "watchdog" in a, "watchdog")
    for pid in ([llama_pid] if llama_pid else []):
        if pid_alive(pid) and kill_proc(pid, signal.SIGTERM):
            killed.append(pid)
    killed += kill_matching(
        lambda pid, a: any("llama-server" in x for x in a[:2]) and any("9931" in x for x in a),
        "llama-server",
    )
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


def build_parser():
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
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
