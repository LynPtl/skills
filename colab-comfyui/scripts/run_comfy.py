#!/usr/bin/env python3
"""Generic end-to-end ComfyUI runner for Google Colab sessions.

Reads a manifest JSON (HF models + optional signed URLs) and an API-format
ComfyUI workflow JSON, downloads all assets in parallel (verifying SHA256),
waits for pip installation if running, starts ComfyUI, submits the workflow,
and prints `FILE: <filename>` on completion.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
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


def download_hf(item: dict, models_dir: str, t0: float) -> None:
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
    print(f"HF_START {repo}:{filename}", flush=True)
    hf_hub_download(repo_id=repo, filename=filename, local_dir=local_dir)
    sz = os.path.getsize(dst)
    expected = (item.get("sha256") or "").strip().lower()
    if expected:
        got = sha256_file(dst)
        if got != expected:
            raise RuntimeError(f"SHA256 mismatch for {dst}: got {got}, expected {expected}")
    print(f"HF_DONE {filename} {sz} {time.time() - t0:.1f}s", flush=True)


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
    print(f"URL_START {dest}", flush=True)
    subprocess.run(["curl", "-fsSL", "-o", dst, url], check=True)
    if expected:
        got = sha256_file(dst)
        if got != expected:
            raise RuntimeError(f"SHA256 mismatch for {dest}: got {got}, expected {expected}")
    sz = os.path.getsize(dst)
    print(f"URL_OK {dest} {sz} {time.time() - t0:.1f}s", flush=True)


def wait_for_pip(pip_log: str, t0: float, timeout_s: int = 600) -> None:
    if not pip_log or not os.path.exists(pip_log):
        return
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        txt = open(pip_log, errors="ignore").read()
        done_marker = ("Successfully installed" in txt) or ("Requirement already satisfied" in txt)
        pip_alive = (
            subprocess.run(
                ["pgrep", "-f", "pip install -r .*ComfyUI/requirements.txt"],
                capture_output=True,
            ).returncode
            == 0
        )
        if done_marker and not pip_alive:
            print(f"PIP_READY {time.time() - t0:.1f}s", flush=True)
            return
        if not pip_alive and ("ERROR:" in txt or "Traceback" in txt):
            raise RuntimeError(f"pip install failed; check {pip_log}")
        time.sleep(2)
    raise RuntimeError(f"Timed out waiting for pip ({pip_log})")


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
        print("STARTING_COMFY", flush=True)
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
                    print(f"COMFY_READY {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"ComfyUI did not become ready on port {port}")


def submit_and_wait(workflow_path: str, port: int, client_id: str, t0: float) -> None:
    base_url = f"http://127.0.0.1:{port}"
    with open(workflow_path, "r", encoding="utf-8") as f:
        prompt = json.load(f)

    payload = json.dumps({"prompt": prompt, "client_id": client_id}).encode("utf-8")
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

    print(f"QUEUED {json.dumps(resp)} {time.time() - t0:.1f}s", flush=True)
    if resp.get("node_errors"):
        raise RuntimeError(f"ComfyUI node_errors: {json.dumps(resp['node_errors'])}")

    pid = resp["prompt_id"]
    while True:
        time.sleep(5)
        with urllib.request.urlopen(f"{base_url}/api/history/{pid}", timeout=15) as r:
            hist = json.loads(r.read().decode("utf-8"))
        if pid not in hist:
            continue
        entry = hist[pid]
        status = entry.get("status", {}).get("status_str")
        print(f"STATUS {status} {time.time() - t0:.1f}s", flush=True)
        if status != "success":
            msgs = json.dumps(entry.get("status", {}).get("messages", []))[:2000]
            raise RuntimeError(f"Generation failed (status={status}): {msgs}")
        found = 0
        for out in entry.get("outputs", {}).values():
            for key in ("images", "gifs", "videos", "audio"):
                for item in out.get(key, []):
                    fn = item.get("filename")
                    if not fn:
                        continue
                    sub = (item.get("subfolder") or "").strip("/")
                    rel = f"{sub}/{fn}" if sub else fn
                    print(f"FILE: {rel}", flush=True)
                    found += 1
        if found == 0:
            print("WARN: status=success but no output files reported", flush=True)
        return


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a ComfyUI API workflow on Colab.")
    ap.add_argument("--manifest", default="/content/manifest.json", help="Download manifest JSON (optional if missing)")
    ap.add_argument("--workflow", default="/content/workflow.json", help="ComfyUI API-format workflow JSON")
    ap.add_argument("--comfy-dir", default="/content/ComfyUI", help="ComfyUI installation directory")
    ap.add_argument("--comfy-log", default="/content/comfy.log", help="ComfyUI server log path")
    ap.add_argument("--pip-log", default="/content/pip.log", help="Background pip install log to wait on")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--workers", type=int, default=4, help="Parallel download threads")
    ap.add_argument("--client-id", default="colab-comfyui")
    ap.add_argument("--keep-manifest", action="store_true", help="Do not delete manifest after reading URLs")
    args = ap.parse_args()

    t0 = time.time()
    models_dir = os.path.join(args.comfy_dir, "models")

    manifest = {}
    if args.manifest and os.path.exists(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("urls") and not args.keep_manifest:
            try:
                os.remove(args.manifest)
            except OSError:
                pass

    hf_items = manifest.get("hf") or []
    url_items = manifest.get("urls") or []
    if hf_items or url_items:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(download_url, x, models_dir, t0) for x in url_items] + [
                ex.submit(download_hf, x, models_dir, t0) for x in hf_items
            ]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        print(f"ALL_DOWNLOADS_DONE {time.time() - t0:.1f}s", flush=True)

    wait_for_pip(args.pip_log, t0)
    ensure_comfy_running(args.comfy_dir, args.comfy_log, args.port, t0)
    submit_and_wait(args.workflow, args.port, args.client_id, t0)


if __name__ == "__main__":
    main()
