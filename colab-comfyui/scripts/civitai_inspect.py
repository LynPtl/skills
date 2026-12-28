#!/usr/bin/env python3
"""Best-effort Civitai image metadata & resource inspector.

Workflow- and browser-agnostic: accepts a Civitai image ID or URL, fetches
generation metadata (tRPC with public REST fallback), inspects each linked
model version for filename/SHA256/Early-Access/Buzz gating, and optionally
exports a reusable `sources.json` skeleton (no cookies or signed URLs).
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

from resolve_civitai import TYPE_TO_SUBDIR, parse_cookie_header


def extract_image_id(raw: str) -> int:
    m = re.search(r"(?:/images/|^)(\d+)", raw.strip())
    if not m:
        raise ValueError(f"Could not extract numeric image ID from: {raw}")
    return int(m.group(1))


def fetch_json(url: str, headers: dict, timeout: int = 20) -> dict:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_generation_data(image_id: int, host: str, headers: dict) -> tuple[dict, str]:
    inp = urllib.parse.quote(json.dumps({"json": {"id": image_id}}))
    trpc_url = f"https://{host}/api/trpc/image.getGenerationData?input={inp}"
    try:
        raw = fetch_json(trpc_url, headers)
        data = raw.get("result", {}).get("data", {}).get("json")
        if isinstance(data, dict):
            return data, "trpc"
    except urllib.error.HTTPError as e:
        print(f"WARN: tRPC image.getGenerationData returned HTTP {e.code}; falling back to REST API", file=sys.stderr)
    except Exception as e:
        print(f"WARN: tRPC image.getGenerationData failed ({e}); falling back to REST API", file=sys.stderr)

    rest_url = f"https://{host}/api/v1/images?imageId={image_id}&nsfw=X"
    raw = fetch_json(rest_url, headers)
    items = raw.get("items") or []
    if not items:
        raise RuntimeError(f"Image {image_id} not found on {host}")
    item = items[0]
    meta = item.get("meta") or {}
    return {
        "meta": meta,
        "resources": [
            {"modelVersionId": vid} for vid in (item.get("modelVersionIds") or [])
        ],
        "width": item.get("width"),
        "height": item.get("height"),
        "baseModel": item.get("baseModel"),
    }, "rest"


def inspect_version(vid: int, host: str) -> dict:
    url = f"https://{host}/api/v1/model-versions/{vid}"
    try:
        d = fetch_json(url, {"User-Agent": "Mozilla/5.0"})
    except Exception as e:
        return {"versionId": vid, "error": str(e)}

    files = d.get("files") or []
    primary = next((f for f in files if f.get("primary")), files[0] if files else {})
    model_info = d.get("model") or {}
    mtype = (model_info.get("type") or "").lower()
    subdir = TYPE_TO_SUBDIR.get(mtype, "loras")
    early_cfg = d.get("earlyAccessConfig") or {}
    early_ends = d.get("earlyAccessEndsAt")
    availability = d.get("availability")
    gated_reason = ""
    if early_ends or early_cfg.get("buzzTransactionId") or early_cfg.get("downloadFee"):
        fee = early_cfg.get("downloadFee") or early_cfg.get("originalTimeframe") or ""
        gated_reason = f"early_access({fee})" if fee else "early_access"
    elif availability and availability not in ("Public", "EarlyAccess"):
        gated_reason = str(availability)

    return {
        "versionId": vid,
        "modelId": d.get("modelId"),
        "modelName": model_info.get("name"),
        "versionName": d.get("name"),
        "modelType": model_info.get("type"),
        "baseModel": d.get("baseModel"),
        "subdir": subdir,
        "filename": primary.get("name"),
        "sizeKB": round(primary.get("sizeKB") or 0),
        "sha256": ((primary.get("hashes") or {}).get("SHA256") or "").lower(),
        "availability": availability,
        "gated": gated_reason,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect a Civitai image's prompt, params, and model versions.")
    ap.add_argument("image", help="Civitai image ID or full image URL")
    ap.add_argument("--host", default="civitai.red", help="Civitai host (default: civitai.red)")
    ap.add_argument("--cookie-stdin", action="store_true", help="Read raw Cookie header from stdin")
    ap.add_argument("--cookie-json-stdin", action="store_true", help="Read cookie JSON (array or wrapper) from stdin")
    ap.add_argument("--api-key-env", help="Env var holding a Civitai API key (sent as Bearer token)")
    ap.add_argument("--skip-versions", action="store_true", help="Do not query /api/v1/model-versions/<id> details")
    ap.add_argument("--out-sources", help="Write reusable sources.json skeleton (no signed URLs or cookies)")
    ap.add_argument("--out-prompt", help="Write extracted positive prompt text to file")
    ap.add_argument("--out-raw", help="Write raw fetched generation data JSON for debugging")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable summary JSON to stdout")
    args = ap.parse_args()

    image_id = extract_image_id(args.image)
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

    data, source_api = fetch_generation_data(image_id, args.host, headers)
    if args.out_raw:
        with open(args.out_raw, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    meta = data.get("meta") or {}
    resources = data.get("resources") or []
    strength_map = {}
    for cr in meta.get("civitaiResources") or []:
        if cr.get("modelVersionId") is not None:
            strength_map[int(cr["modelVersionId"])] = cr.get("weight")

    seen_vids = []
    for r in resources:
        vid = r.get("modelVersionId") or r.get("versionId")
        if vid is not None:
            vid = int(vid)
            if vid not in seen_vids:
                seen_vids.append(vid)
            if r.get("strength") is not None and vid not in strength_map:
                strength_map[vid] = r.get("strength")
    for vid in strength_map:
        if vid not in seen_vids:
            seen_vids.append(vid)

    version_details = []
    for vid in seen_vids:
        info = {"versionId": vid} if args.skip_versions else inspect_version(vid, args.host)
        info["strength"] = strength_map.get(vid)
        version_details.append(info)

    summary = {
        "imageId": image_id,
        "sourceApi": source_api,
        "width": meta.get("width") or data.get("width"),
        "height": meta.get("height") or data.get("height"),
        "steps": meta.get("steps"),
        "cfgScale": meta.get("cfgScale"),
        "sampler": meta.get("sampler"),
        "scheduler": meta.get("scheduler"),
        "seed": meta.get("seed"),
        "ecosystem": meta.get("ecosystem") or data.get("baseModel"),
        "prompt": meta.get("prompt") or "",
        "negativePrompt": meta.get("negativePrompt") or "",
        "resources": version_details,
    }

    if args.out_prompt and summary["prompt"]:
        with open(args.out_prompt, "w", encoding="utf-8") as f:
            f.write(summary["prompt"])

    if args.out_sources:
        civitai_entries = []
        for v in version_details:
            if (v.get("modelType") or "").lower() == "checkpoint":
                # Base checkpoints are often pulled faster from Hugging Face (e.g. Comfy-Org/*);
                # include as a commented/optional reference or keep only non-checkpoint LoRAs by default.
                continue
            entry = {"versionId": v["versionId"], "subdir": v.get("subdir") or "loras"}
            if v.get("filename"):
                entry["filename"] = v["filename"]
            if v.get("strength") is not None:
                entry["strength"] = v["strength"]
            civitai_entries.append(entry)
        sources_doc = {
            "hf": [],
            "civitai": civitai_entries,
            "referenceImageId": image_id,
            "ecosystem": summary["ecosystem"],
        }
        with open(args.out_sources, "w", encoding="utf-8") as f:
            json.dump(sources_doc, f, indent=2, ensure_ascii=False)
        print(f"WROTE {args.out_sources}", file=sys.stderr)

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    print(
        f"Image {image_id} ({source_api}) | {summary['width']}x{summary['height']} | "
        f"steps={summary['steps']} cfg={summary['cfgScale']} sampler={summary['sampler']} "
        f"seed={summary['seed']} ecosystem={summary['ecosystem']}"
    )
    print("Resources:")
    for v in version_details:
        gate = f" [GATED: {v['gated']}]" if v.get("gated") else ""
        print(
            f"  - vid={v['versionId']} type={v.get('modelType')} strength={v.get('strength')} "
            f"file={v.get('filename')} ({v.get('sizeKB', 0)} KB) sha={str(v.get('sha256', ''))[:12]}{gate}"
        )
    if summary["prompt"]:
        p = summary["prompt"].replace("\n", " ")
        print(f"Prompt ({len(summary['prompt'])} chars): {p[:200]}{'...' if len(p) > 200 else ''}")
    if summary["negativePrompt"]:
        n = summary["negativePrompt"].replace("\n", " ")
        print(f"Negative: {n[:160]}{'...' if len(n) > 160 else ''}")


if __name__ == "__main__":
    main()
