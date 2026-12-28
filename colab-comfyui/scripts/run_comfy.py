#!/usr/bin/env python3
"""Generic, single-SSH end-to-end ComfyUI runner for Google Colab sessions.

Handles the entire Colab-side lifecycle in one process:
  1. Clones ComfyUI if absent and creates standard model subdirectories.
  2. Runs `uv pip install --system -r requirements.txt` (falling back to pip)
     IN PARALLEL with downloading HF models (`HF_XET_HIGH_PERFORMANCE=1`) and
     signed-URL assets (`curl -fsSL` + SHA256 verify; manifest deleted right
     after reading if it contained signed URLs).
  3. Starts ComfyUI on 127.0.0.1:<port> (or reuses an already-listening server).
  4. Optionally launches a detached `cloudflared` quick tunnel (`--webui`) and
     prints `WEBUI_URL: https://...trycloudflare.com` without occupying SSH.
  5. Submits one or more `--workflow` API JSONs sequentially in the warm session
     and prints `FILE: <relpath>` lines once all jobs finish.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def ensure_comfy_cloned(comfy_dir: str, t0: float) -> None:
    if not os.path.isdir(comfy_dir):
        print(f"CLONE_START {comfy_dir}", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI", comfy_dir],
            check=True,
        )
        print(f"CLONE_DONE total={time.time() - t0:.1f}s", flush=True)
    for sub in ("checkpoints", "diffusion_models", "text_encoders", "vae", "loras"):
        os.makedirs(os.path.join(comfy_dir, "models", sub), exist_ok=True)


def install_deps(comfy_dir: str, pip_log: str, t0: float) -> None:
    marker = os.path.join(comfy_dir, ".deps_installed")
    if os.path.exists(marker):
        print(f"DEPS_SKIP total={time.time() - t0:.1f}s", flush=True)
        return
    req_file = os.path.join(comfy_dir, "requirements.txt")
    ts = time.time()
    print("DEPS_START", flush=True)
    cmd = (
        f"(command -v uv >/dev/null 2>&1 || pip install -q uv) && "
        f"uv pip install --system -r '{req_file}'"
    )
    with open(pip_log, "wb") as lf:
        rc = subprocess.run(["bash", "-lc", cmd], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        # Fallback to plain pip if uv fails for any reason
        with open(pip_log, "ab") as lf:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", req_file],
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=True,
            )
    open(marker, "w").close()
    print(f"DEPS_DONE dt={time.time() - ts:.1f}s total={time.time() - t0:.1f}s", flush=True)


def download_hf(item: dict, models_dir: str, t0: float) -> None:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import hf_hub_download

    repo = item["repo"]
    filename = item["filename"]
    subdir = (item.get("subdir") or "").strip("/")
    local_dir = os.path.join(models_dir, subdir) if subdir else models_dir
    dst = os.path.join(local_dir, filename)
    min_bytes = int(item.get("min_bytes", 1_000_000))

    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        print(f"HF_SKIP {filename} {os.path.getsize(dst)}", flush=True)
        return

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    ts = time.time()
    print(f"HF_START {repo}:{filename}", flush=True)
    hf_hub_download(repo_id=repo, filename=filename, local_dir=local_dir)
    sz = os.path.getsize(dst)
    expected = (item.get("sha256") or "").strip().lower()
    if expected:
        got = sha256_file(dst)
        if got != expected:
            raise RuntimeError(f"SHA256 mismatch for {dst}: got {got}, expected {expected}")
    dt = time.time() - ts
    mbps = (sz / 1e6) / max(dt, 0.1)
    print(f"HF_DONE {filename} {sz} dt={dt:.1f}s ({mbps:.0f} MB/s) total={time.time() - t0:.1f}s", flush=True)


def download_url(item: dict, models_dir: str, t0: float) -> None:
    url = item["url"]
    dest = item["dest"].lstrip("/")
    dst = os.path.join(models_dir, dest)
    expected = (item.get("sha256") or "").strip().lower()

    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        if not expected or sha256_file(dst) == expected:
            print(f"URL_SKIP {dest} {os.path.getsize(dst)}", flush=True)
            return

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    ts = time.time()
    print(f"URL_START {dest}", flush=True)
    subprocess.run(["curl", "-fsSL", "-o", dst, url], check=True)
    if expected:
        got = sha256_file(dst)
        if got != expected:
            raise RuntimeError(f"SHA256 mismatch for {dest}: got {got}, expected {expected}")
    sz = os.path.getsize(dst)
    print(f"URL_OK {dest} {sz} dt={time.time() - ts:.1f}s total={time.time() - t0:.1f}s", flush=True)


def ensure_comfy_running(comfy_dir: str, comfy_log: str, port: int, t0: float) -> None:
    base_url = f"http://127.0.0.1:{port}"
    listening = (
        subprocess.run(
            ["bash", "-lc", f"ss -ltn 2>/dev/null | grep -q ':{port} '"],
            capture_output=True,
        ).returncode
        == 0
    )
    if not listening:
        print(f"STARTING_COMFY total={time.time() - t0:.1f}s", flush=True)
        with open(comfy_log, "wb") as lf:
            subprocess.Popen(
                [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(port)],
                cwd=comfy_dir,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    for _ in range(120):
        try:
            with urllib.request.urlopen(f"{base_url}/api/system_stats", timeout=5) as r:
                if r.status == 200:
                    print(f"COMFY_READY total={time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"ComfyUI did not become ready on port {port}")


def start_webui_tunnel(port: int, tunnel_log: str, t0: float) -> None:
    if os.path.exists(tunnel_log):
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(tunnel_log, errors="ignore").read())
        alive = subprocess.run(["pgrep", "-f", "cloudflared tunnel"], capture_output=True).returncode == 0
        if m and alive:
            print(f"WEBUI_URL: {m.group(0)}", flush=True)
            return

    cf_bin = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    if not os.path.exists(cf_bin):
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "-o",
                cf_bin,
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            ],
            check=True,
        )
        os.chmod(cf_bin, 0o755)

    with open(tunnel_log, "wb") as lf:
        subprocess.Popen(
            [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    for _ in range(30):
        if os.path.exists(tunnel_log):
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(tunnel_log, errors="ignore").read())
            if m:
                print(f"WEBUI_URL: {m.group(0)} total={time.time() - t0:.1f}s", flush=True)
                return
        time.sleep(1)
    print("WARN: cloudflared tunnel started but URL not detected within 30s", flush=True)


def submit_and_wait(workflow_path: str, idx: int, total_n: int, port: int, client_id: str, t0: float) -> list:
    base_url = f"http://127.0.0.1:{port}"
    with open(workflow_path, "r", encoding="utf-8") as f:
        prompt = json.load(f)

    ts = time.time()
    payload = json.dumps({"prompt": prompt, "client_id": f"{client_id}-{idx}"}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"POST /prompt failed ({e.code}): {body}") from e

    if resp.get("node_errors"):
        raise RuntimeError(f"ComfyUI node_errors: {json.dumps(resp['node_errors'])}")

    pid = resp["prompt_id"]
    print(f"QUEUED [{idx}/{total_n}] {os.path.basename(workflow_path)} pid={pid} total={time.time() - t0:.1f}s", flush=True)

    while True:
        time.sleep(3)
        with urllib.request.urlopen(f"{base_url}/api/history/{pid}", timeout=15) as r:
            hist = json.loads(r.read().decode("utf-8"))
        if pid not in hist:
            continue
        entry = hist[pid]
        status = entry.get("status", {}).get("status_str")
        dt = time.time() - ts
        if status != "success":
            msgs = json.dumps(entry.get("status", {}).get("messages", []))[:2000]
            raise RuntimeError(f"Job {idx}/{total_n} failed (status={status}): {msgs}")
        files = []
        for out in entry.get("outputs", {}).values():
            for key in ("images", "gifs", "videos", "audio"):
                for item in out.get(key, []):
                    fn = item.get("filename")
                    if not fn:
                        continue
                    sub = (item.get("subfolder") or "").strip("/")
                    rel = f"{sub}/{fn}" if sub else fn
                    files.append(rel)
                    print(
                        f"JOB_DONE [{idx}/{total_n}] dt={dt:.1f}s total={time.time() - t0:.1f}s IMG={rel}",
                        flush=True,
                    )
        if not files:
            print(f"WARN: job {idx}/{total_n} status=success but no output files reported", flush=True)
        return files


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-SSH end-to-end ComfyUI runner for Colab.")
    ap.add_argument(
        "--manifest",
        default=None,
        help="Download manifest JSON (omit on warm-session follow-ups to skip downloads)",
    )
    ap.add_argument(
        "--workflow",
        action="append",
        help="ComfyUI API-format workflow JSON (repeatable for batch runs; default: /content/workflow.json)",
    )
    ap.add_argument("--comfy-dir", default="/content/ComfyUI", help="ComfyUI installation directory")
    ap.add_argument("--comfy-log", default="/content/comfy.log", help="ComfyUI server log path")
    ap.add_argument("--pip-log", default="/content/pip.log", help="Dependency install log path")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--workers", type=int, default=4, help="Parallel download threads")
    ap.add_argument("--client-id", default="colab-comfyui")
    ap.add_argument("--webui", action="store_true", help="Expose ComfyUI WebUI via a detached cloudflared quick tunnel")
    ap.add_argument("--tunnel-log", default="/content/tunnel.log")
    ap.add_argument("--skip-deps", action="store_true", help="Skip uv/pip install (e.g. warm session)")
    ap.add_argument("--keep-manifest", action="store_true", help="Do not delete manifest after reading URLs")
    args = ap.parse_args()

    workflows = args.workflow or ["/content/workflow.json"]
    t0 = time.time()

    ensure_comfy_cloned(args.comfy_dir, t0)
    models_dir = os.path.join(args.comfy_dir, "models")

    manifest = {}
    if args.manifest and os.path.exists(args.manifest):
        try:
            with open(args.manifest, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        finally:
            if not args.keep_manifest:
                try:
                    os.remove(args.manifest)
                except OSError:
                    pass

    hf_items = manifest.get("hf") or []
    url_items = manifest.get("urls") or []

    # Run uv pip install IN PARALLEL with all HF and signed-URL downloads
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, args.workers + 1)) as ex:
        futs = []
        if not args.skip_deps:
            futs.append(ex.submit(install_deps, args.comfy_dir, args.pip_log, t0))
        for x in url_items:
            futs.append(ex.submit(download_url, x, models_dir, t0))
        for x in hf_items:
            futs.append(ex.submit(download_hf, x, models_dir, t0))
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    if hf_items or url_items or not args.skip_deps:
        print(f"BOOTSTRAP_DONE total={time.time() - t0:.1f}s", flush=True)

    ensure_comfy_running(args.comfy_dir, args.comfy_log, args.port, t0)

    if args.webui:
        start_webui_tunnel(args.port, args.tunnel_log, t0)

    all_files = []
    for idx, wf in enumerate(workflows, 1):
        all_files.extend(submit_and_wait(wf, idx, len(workflows), args.port, args.client_id, t0))

    print(f"ALL_JOBS_DONE count={len(all_files)} total={time.time() - t0:.1f}s", flush=True)
    for rel in all_files:
        print(f"FILE: {rel}", flush=True)


if __name__ == "__main__":
    main()
