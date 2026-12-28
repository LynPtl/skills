#!/usr/bin/env python3
"""Workflow-agnostic recipe manager for ComfyUI runs.

Stores reusable recipes (workflow.json + sources.json with HF repos and Civitai
version IDs — never signed URLs or cookies) under `--recipes-dir` or env
`COMFY_RECIPES_DIR` (default: `./recipes`). Expands any recipe into a ready-to-
upload batch directory of workflows + optional freshly resolved manifest.json.
"""

import argparse
import json
import os
import sys

from png_workflow import inspect_workflow, load_workflow
from resolve_civitai import parse_cookie_header, resolve_one
from sweep import expand_workflows


def default_recipes_dir() -> str:
    return os.environ.get("COMFY_RECIPES_DIR") or os.path.join(os.getcwd(), "recipes")


def parse_hf_spec(spec: str) -> dict:
    # Format: REPO:FILENAME[:SUBDIR]
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"Expected REPO:FILENAME[:SUBDIR], got: {spec}")
    entry = {"repo": parts[0], "filename": parts[1]}
    if len(parts) >= 3 and parts[2]:
        entry["subdir"] = parts[2]
    return entry


def parse_civitai_spec(spec: str) -> dict:
    # Format: VERSION_ID[:SUBDIR]
    if ":" in spec:
        vid_s, subdir = spec.split(":", 1)
        return {"versionId": int(vid_s), "subdir": subdir.strip("/")}
    return {"versionId": int(spec)}


def cmd_save(args: argparse.Namespace) -> None:
    rdir = os.path.join(args.recipes_dir, args.name)
    os.makedirs(rdir, exist_ok=True)

    wf = load_workflow(args.source)
    wf_path = os.path.join(rdir, "workflow.json")
    with open(wf_path, "w", encoding="utf-8") as f:
        json.dump(wf, f, ensure_ascii=False, indent=2)

    if args.sources:
        with open(args.sources, "r", encoding="utf-8") as f:
            sources = json.load(f)
    else:
        sources = {"hf": [], "civitai": []}

    sources.setdefault("hf", [])
    sources.setdefault("civitai", [])
    # Never persist signed URLs inside a saved recipe
    sources.pop("urls", None)

    for s in args.hf:
        sources["hf"].append(parse_hf_spec(s))
    for s in args.civitai:
        sources["civitai"].append(parse_civitai_spec(s))
    if args.note:
        sources["note"] = args.note

    src_path = os.path.join(rdir, "sources.json")
    with open(src_path, "w", encoding="utf-8") as f:
        json.dump(sources, f, ensure_ascii=False, indent=2)

    print(f"SAVED recipe '{args.name}' -> {rdir} (hf={len(sources['hf'])}, civitai={len(sources['civitai'])})")


def cmd_list(args: argparse.Namespace) -> None:
    if not os.path.isdir(args.recipes_dir):
        print(f"No recipes directory at {args.recipes_dir}")
        return
    names = sorted(
        d for d in os.listdir(args.recipes_dir)
        if os.path.isfile(os.path.join(args.recipes_dir, d, "workflow.json"))
    )
    if not names:
        print(f"No recipes found in {args.recipes_dir}")
        return
    for name in names:
        src_path = os.path.join(args.recipes_dir, name, "sources.json")
        hf_n, civ_n, note = 0, 0, ""
        if os.path.exists(src_path):
            s = json.load(open(src_path, "r", encoding="utf-8"))
            hf_n = len(s.get("hf") or [])
            civ_n = len(s.get("civitai") or [])
            note = s.get("note") or ""
        print(f"{name:<24} hf={hf_n} civitai={civ_n}  {note}")


def cmd_show(args: argparse.Namespace) -> None:
    rdir = os.path.join(args.recipes_dir, args.name)
    wf = load_workflow(os.path.join(rdir, "workflow.json"))
    src_path = os.path.join(rdir, "sources.json")
    if os.path.exists(src_path):
        print("=== sources.json ===")
        print(open(src_path, "r", encoding="utf-8").read().strip())
    print("=== workflow nodes ===")
    inspect_workflow(wf)


def cmd_build(args: argparse.Namespace) -> None:
    rdir = os.path.join(args.recipes_dir, args.name)
    wf = load_workflow(os.path.join(rdir, "workflow.json"))
    src_path = os.path.join(rdir, "sources.json")
    sources = json.load(open(src_path, "r", encoding="utf-8")) if os.path.exists(src_path) else {"hf": [], "civitai": []}

    seed_list = [int(x.strip()) for x in args.seed_list.split(",") if x.strip()] if args.seed_list else None
    records = expand_workflows(
        wf,
        out_dir=args.out_dir,
        prefix=args.prefix or args.name,
        sweeps=args.sweep,
        sets=args.set,
        set_files=args.set_file,
        seeds=args.count,
        seed_list=seed_list,
        seed_node=args.seed_node,
        prefix_node=args.prefix_node,
        keep_seed=args.keep_seed,
    )

    manifest = {"hf": sources.get("hf") or [], "urls": []}
    civitai_items = sources.get("civitai") or []

    if civitai_items and args.resolve_civitai:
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

        for item in civitai_items:
            vid = item["versionId"]
            subdir = item.get("subdir") or ""
            spec = f"{vid}:{subdir}" if subdir else str(vid)
            manifest["urls"].append(resolve_one(spec, args.host, headers, metadata_only=False))
    elif civitai_items:
        vflags = " ".join(
            f"-v {c['versionId']}{':' + c['subdir'] if c.get('subdir') else ''}" for c in civitai_items
        )
        print(
            f"NOTE: {len(civitai_items)} Civitai asset(s) not yet resolved. Run resolve_civitai.py with {vflags} --manifest {os.path.join(args.out_dir, 'manifest.json')}",
            file=sys.stderr,
        )

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"BUILT {len(records)} workflow(s) + manifest.json in {args.out_dir}")
    for r in records:
        print(f"  {r['workflow']}  prefix={r['filename_prefix']}  seed={r['seed']}  params={json.dumps(r['params'], ensure_ascii=False)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Save, inspect, and expand reusable ComfyUI workflow recipes.")
    ap.add_argument("--recipes-dir", default=default_recipes_dir(), help="Recipes root (or env COMFY_RECIPES_DIR)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_save = sub.add_parser("save", help="Save a workflow PNG/JSON and its model sources as a recipe")
    p_save.add_argument("name", help="Recipe name")
    p_save.add_argument("--from", dest="source", required=True, help="Source ComfyUI PNG or API workflow JSON")
    p_save.add_argument("--sources", help="Optional sources.json file to copy")
    p_save.add_argument("--hf", action="append", default=[], metavar="REPO:FILENAME[:SUBDIR]", help="HF file entry; repeatable")
    p_save.add_argument("--civitai", action="append", default=[], metavar="VERSION_ID[:SUBDIR]", help="Civitai version entry; repeatable")
    p_save.add_argument("--note", help="Short human note for the recipe")
    p_save.set_defaults(func=cmd_save)

    p_list = sub.add_parser("list", help="List saved recipes")
    p_list.set_defaults(func=cmd_list)

    p_show = sub.add_parser("show", help="Show a recipe's sources and workflow nodes")
    p_show.add_argument("name")
    p_show.set_defaults(func=cmd_show)

    p_build = sub.add_parser("build", help="Expand a recipe into a ready-to-upload batch directory")
    p_build.add_argument("name")
    p_build.add_argument("-o", "--out-dir", required=True, help="Output batch directory")
    p_build.add_argument("--count", type=int, default=1, help="Number of random seeds per parameter combo")
    p_build.add_argument("--seed-list", help="Comma-separated fixed seeds")
    p_build.add_argument("--keep-seed", action="store_true", help="Keep saved workflow seed")
    p_build.add_argument("--prefix", help="Base filename_prefix (defaults to recipe name)")
    p_build.add_argument("--seed-node", help="Restrict seed updates to a specific node ID")
    p_build.add_argument("--prefix-node", help="Restrict filename_prefix updates to a specific node ID")
    p_build.add_argument("--sweep", action="append", default=[], metavar="NODE.KEY=V1,V2,...", help="Sweep axis; repeatable")
    p_build.add_argument("--set", action="append", default=[], metavar="NODE.KEY=VALUE", help="Fixed override; repeatable")
    p_build.add_argument("--set-file", action="append", default=[], metavar="NODE.KEY=PATH", help="Fixed text-file override; repeatable")
    p_build.add_argument("--resolve-civitai", action="store_true", help="Resolve Civitai signed URLs into manifest.json now")
    p_build.add_argument("--host", default="civitai.red")
    p_build.add_argument("--cookie-stdin", action="store_true")
    p_build.add_argument("--cookie-json-stdin", action="store_true")
    p_build.add_argument("--api-key-env")
    p_build.set_defaults(func=cmd_build)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
