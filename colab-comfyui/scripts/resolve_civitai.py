#!/usr/bin/env python3
"""Resolve Civitai model versions to filenames, SHA256 hashes, and signed download URLs.

Tool- and workflow-agnostic: accepts cookies via stdin (raw header or JSON array),
or an API key via environment variable, and outputs manifest entries compatible
with `run_comfy.py`. Never prints cookies or signed URL query strings.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

TYPE_TO_SUBDIR = {
    "checkpoint": "checkpoints",
    "lora": "loras",
    "locon": "loras",
    "dora": "loras",
    "vae": "vae",
    "controlnet": "controlnet",
    "textualinversion": "embeddings",
    "upscaler": "upscale_models",
}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def parse_cookie_header(raw: str, is_json: bool) -> str:
    raw = raw.strip()
    if not raw:
        return ""
    if not is_json:
        return raw
    obj = json.loads(raw)
    if isinstance(obj, dict):
        # Supports wrapper shapes like {"result": {"cookies": [...]}} or {"cookies": [...]}
        if "result" in obj and isinstance(obj["result"], dict) and "cookies" in obj["result"]:
            obj = obj["result"]["cookies"]
        elif "cookies" in obj:
            obj = obj["cookies"]
    if not isinstance(obj, list):
        raise ValueError("Expected a JSON list of cookie objects with 'name' and 'value'")
    return "; ".join(f"{c['name']}={c['value']}" for c in obj if c.get("name"))


def resolve_one(spec: str, host: str, headers: dict, metadata_only: bool) -> dict:
    if ":" in spec:
        vid_str, subdir_override = spec.split(":", 1)
    else:
        vid_str, subdir_override = spec, ""
    vid = int(vid_str)

    meta_url = f"https://{host}/api/v1/model-versions/{vid}"
    meta_req = urllib.request.Request(meta_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(meta_req, timeout=20) as r:
        meta = json.loads(r.read().decode("utf-8"))

    files = meta.get("files") or []
    if not files:
        raise RuntimeError(f"No downloadable files found for version {vid}")
    primary = next((f for f in files if f.get("primary")), files[0])
    fname = primary["name"]
    sha = ((primary.get("hashes") or {}).get("SHA256") or "").lower()
    model_type = ((meta.get("model") or {}).get("type") or "").lower()
    subdir = subdir_override.strip("/") or TYPE_TO_SUBDIR.get(model_type, "loras")
    dest = f"{subdir}/{fname}"

    dl_url = f"https://{host}/api/download/models/{vid}?fileId={primary['id']}"
    signed_url = ""
    if not metadata_only:
        opener = urllib.request.build_opener(NoRedirect)
        req = urllib.request.Request(dl_url, headers=headers)
        loc = ""
        status = 0
        try:
            r = opener.open(req, timeout=20)
            status = r.status
            loc = r.headers.get("Location") or ""
        except urllib.error.HTTPError as e:
            status = e.code
            loc = e.headers.get("Location") or ""
        if not loc.startswith("http") or "/login" in loc:
            raise RuntimeError(
                f"Version {vid} ({fname}) requires login or is gated (HTTP {status}, location={loc[:80]})"
            )
        signed_url = loc
        loc_host = loc.split("/")[2]
        print(f"OK {vid} -> {dest} sha={sha[:12]} host={loc_host}", file=sys.stderr)
    else:
        print(f"META {vid} -> {dest} sha={sha[:12]}", file=sys.stderr)

    return {"dest": dest, "sha256": sha, "url": signed_url or dl_url}


def main() -> None:
    ap = argparse.ArgumentParser(description="Resolve Civitai model versions into a run_comfy.py manifest.")
    ap.add_argument(
        "-v",
        "--version",
        action="append",
        required=True,
        metavar="ID[:SUBDIR]",
        help="Civitai modelVersionId, optionally with target subdir under models/ (default inferred from model type)",
    )
    ap.add_argument("--host", default="civitai.red", help="Civitai host (default: civitai.red)")
    ap.add_argument("--cookie-stdin", action="store_true", help="Read raw Cookie header from stdin")
    ap.add_argument("--cookie-json-stdin", action="store_true", help="Read cookie JSON (array or wrapper) from stdin")
    ap.add_argument("--api-key-env", help="Env var holding a Civitai API key (sent as Bearer token)")
    ap.add_argument("--metadata-only", action="store_true", help="Skip resolving signed redirects (dry-run metadata check)")
    ap.add_argument("--manifest", help="Merge resolved entries into this manifest JSON file (creates if missing)")
    args = ap.parse_args()

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Referer": f"https://{args.host}/",
    }
    if args.cookie_stdin or args.cookie_json_stdin:
        cookie_hdr = parse_cookie_header(sys.stdin.read(), is_json=args.cookie_json_stdin)
        if cookie_hdr:
            headers["Cookie"] = cookie_hdr
    if args.api_key_env:
        token = os.environ.get(args.api_key_env, "").strip()
        if not token:
            raise RuntimeError(f"Environment variable {args.api_key_env} is unset or empty")
        headers["Authorization"] = f"Bearer {token}"

    entries = [resolve_one(spec, args.host, headers, args.metadata_only) for spec in args.version]

    if args.manifest:
        if os.path.exists(args.manifest):
            with open(args.manifest, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        else:
            manifest = {}
        manifest.setdefault("hf", [])
        manifest["urls"] = (manifest.get("urls") or []) + entries
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"UPDATED {args.manifest} (+{len(entries)} urls)", file=sys.stderr)
    else:
        print(json.dumps({"urls": entries}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
