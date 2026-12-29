#!/usr/bin/env python3
"""Workflow-agnostic recipe and works manager for ComfyUI runs.

Stores reusable recipes (workflow.json + sources.json + optional preview.png —
never signed URLs or cookies) under `--recipes-dir` or env `COMFY_RECIPES_DIR`
(default: `./recipes`), paired with generated works under `--outputs-dir/<name>/`
or env `COMFY_OUTPUTS_DIR` (default: `./outputs`).
"""

import argparse
import datetime
import json
import os
import re
import shutil
import struct
import sys
import tempfile

from png_workflow import inspect_workflow, load_workflow
from resolve_civitai import parse_cookie_header, resolve_one
from sweep import expand_workflows

KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def default_recipes_dir() -> str:
    return os.environ.get("COMFY_RECIPES_DIR") or os.path.join(os.getcwd(), "recipes")


def default_outputs_dir() -> str:
    return os.environ.get("COMFY_OUTPUTS_DIR") or os.path.join(os.getcwd(), "outputs")


def validate_node_target(spec: str) -> str:
    target = spec.strip()
    if "." not in target:
        raise ValueError(f"Expected NODE.KEY (e.g. 8.text), got: {spec!r}")
    node_id, key = target.split(".", 1)
    if not node_id or not key or "." in key:
        raise ValueError(f"Expected NODE.KEY (e.g. 8.text), got: {spec!r}")
    return f"{node_id}.{key}"


def resolve_prompt_target(wf: dict, sources: dict, explicit: str | None) -> str:
    if explicit:
        return validate_node_target(explicit)
    saved = sources.get("prompt_target")
    if isinstance(saved, str) and saved.strip():
        return validate_node_target(saved)
    cands = [
        f"{nid}.text"
        for nid, node in wf.items()
        if isinstance(node, dict)
        and node.get("class_type") == "CLIPTextEncode"
        and isinstance((node.get("inputs") or {}).get("text"), str)
    ]
    if len(cands) == 1:
        return cands[0]
    raise RuntimeError(
        "Cannot determine prompt node unambiguously; pass --prompt-target NODE.KEY "
        "or save it with `recipe.py save --prompt-target NODE.KEY` "
        f"(CLIPTextEncode string candidates: {cands or 'none'})."
    )


def load_prompt_from_draft(draft_id: int, drafts_dir: str | None) -> str:
    root = drafts_dir or os.environ.get("COLAB_VLM_DRAFTS_DIR")
    if not root:
        raise RuntimeError(
            "Pass --drafts-dir PATH or set COLAB_VLM_DRAFTS_DIR to use --prompt-from-draft."
        )
    if not os.path.isdir(root):
        raise RuntimeError(f"Drafts directory not found: {root}")
    for fn in sorted(os.listdir(root)):
        if not fn.endswith(".jsonl"):
            continue
        path = os.path.join(root, fn)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict) and item.get("id") == draft_id:
                    text = item.get("prompt")
                    if not isinstance(text, str):
                        raise RuntimeError(f"Draft #{draft_id} has no string 'prompt' field")
                    return text
    raise RuntimeError(f"Draft #{draft_id} not found in {root}")


def validate_recipe_name(name: str) -> None:
    if not KEBAB_RE.match(name):
        raise ValueError(
            f"Invalid recipe name '{name}': use lowercase ASCII kebab-case (<base>-<style-or-purpose>[-variant], e.g. sdxl-anime)"
        )


def parse_hf_spec(spec: str) -> dict:
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"Expected REPO:FILENAME[:SUBDIR], got: {spec}")
    entry = {"repo": parts[0], "filename": parts[1]}
    if len(parts) >= 3 and parts[2]:
        entry["subdir"] = parts[2]
    return entry


def parse_civitai_spec(spec: str) -> dict:
    if ":" in spec:
        vid_s, subdir = spec.split(":", 1)
        return {"versionId": int(vid_s), "subdir": subdir.strip("/")}
    return {"versionId": int(spec)}


def read_png_summary(path: str) -> dict:
    info = {"file": os.path.basename(path), "bytes": os.path.getsize(path)}
    try:
        with open(path, "rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return info
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                length, ctype = struct.unpack(">I4s", hdr)
                data = f.read(length)
                f.read(4)
                if ctype == b"IHDR" and len(data) >= 8:
                    w, h = struct.unpack(">II", data[:8])
                    info["size"] = f"{w}x{h}"
                elif ctype == b"tEXt":
                    key, val = data.split(b"\x00", 1)
                    if key == b"prompt":
                        wf = json.loads(val.decode("utf-8"))
                        seeds = []
                        prompts = []
                        for node in wf.values():
                            ins = node.get("inputs", {})
                            for sk in ("seed", "noise_seed"):
                                if isinstance(ins.get(sk), int):
                                    seeds.append(ins[sk])
                            if node.get("class_type") == "CLIPTextEncode" and isinstance(ins.get("text"), str):
                                t = ins["text"].strip()
                                if t:
                                    prompts.append(t)
                        if seeds:
                            info["seed"] = seeds[0]
                        if prompts:
                            # Longest text block is typically the positive prompt
                            pos = max(prompts, key=len).replace("\n", " ")
                            info["prompt"] = pos[:90] + ("..." if len(pos) > 90 else "")
    except Exception:
        pass
    return info


def list_work_files(outputs_dir: str, name: str) -> list[str]:
    wdir = os.path.join(outputs_dir, name)
    if not os.path.isdir(wdir):
        return []
    files = [
        os.path.join(wdir, fn)
        for fn in os.listdir(wdir)
        if fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".mp4", ".gif"))
        and os.path.isfile(os.path.join(wdir, fn))
    ]
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files


def cmd_save(args: argparse.Namespace) -> None:
    validate_recipe_name(args.name)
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
    sources.pop("urls", None)
    sources.pop("hf_token", None)

    for s in args.hf:
        sources["hf"].append(parse_hf_spec(s))
    for s in args.civitai:
        sources["civitai"].append(parse_civitai_spec(s))
    if args.note:
        sources["note"] = args.note
    prompt_target = getattr(args, "prompt_target", None)
    if prompt_target:
        sources["prompt_target"] = validate_node_target(prompt_target)
    if args.tag:
        existing = sources.get("tags") or []
        for t in args.tag:
            if t not in existing:
                existing.append(t)
        sources["tags"] = existing

    src_path = os.path.join(rdir, "sources.json")
    with open(src_path, "w", encoding="utf-8") as f:
        json.dump(sources, f, ensure_ascii=False, indent=2)

    preview_src = args.preview or (args.source if args.source.lower().endswith(".png") else None)
    if preview_src and os.path.isfile(preview_src):
        shutil.copy2(preview_src, os.path.join(rdir, "preview.png"))

    print(f"SAVED recipe '{args.name}' -> {rdir} (hf={len(sources['hf'])}, civitai={len(sources['civitai'])})")


def format_eta(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    return f"{m}m{sec:02d}s" if m else f"{sec}s"


def parse_run_log_timings(log_path: str, warm_only: bool = False) -> dict:
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    # If watch_gen.sh dumped the full /content/gen.log after `=== DONE ===`,
    # parse only the final canonical snapshot to avoid duplicates from retries/ticks.
    txt = raw.rsplit("=== DONE ===", 1)[-1] if "=== DONE ===" in raw else raw

    m_ready = re.search(r"^COMFY_READY\s+total=([0-9.]+)s", txt, re.M)
    m_boot = re.search(r"^BOOTSTRAP_DONE\s+total=([0-9.]+)s", txt, re.M)
    saw_cold_start = bool(re.search(r"^(?:CLONE_DONE|DEPS_DONE|BOOTSTRAP_DONE|STARTING_COMFY)\b", txt, re.M))

    # Deduplicate JOB_DONE lines by 1-based job index (ignore `tick N | ...` lines)
    by_idx: dict[int, float] = {}
    for idx_s, dt_s in re.findall(r"^JOB_DONE\s+\[(\d+)/\d+\]\s+dt=([0-9.]+)s", txt, re.M):
        by_idx[int(idx_s)] = float(dt_s)
    jobs = [by_idx[k] for k in sorted(by_idx)]

    out: dict = {}
    is_warm_run = warm_only or (not saw_cold_start)
    if not is_warm_run:
        boot_val = float(m_ready.group(1)) if m_ready else (float(m_boot.group(1)) if m_boot else None)
        if boot_val is not None and boot_val >= 5.0:
            out["bootstrap_s"] = round(boot_val, 1)
        if jobs:
            out["first_image_s"] = round(jobs[0], 1)
            if len(jobs) > 1:
                out["warm_image_s"] = round(sum(jobs[1:]) / len(jobs[1:]), 1)
    else:
        # Warm-session reuse: preserve existing bootstrap_s & first_image_s, update warm_image_s only
        if jobs:
            out["warm_image_s"] = round(sum(jobs) / len(jobs), 1)
    return out


def get_benchmarks(sources: dict) -> dict[str, dict]:
    bmap = sources.get("benchmarks")
    if isinstance(bmap, dict) and bmap:
        return {k: v for k, v in bmap.items() if isinstance(v, dict)}
    legacy = sources.get("benchmark")
    if isinstance(legacy, dict) and legacy:
        gpu = legacy.get("gpu") or "GPU"
        return {gpu: legacy}
    return {}


def cmd_record_timing(args: argparse.Namespace) -> None:
    rdir = os.path.join(args.recipes_dir, args.name)
    src_path = os.path.join(rdir, "sources.json")
    if not os.path.isfile(src_path):
        raise RuntimeError(f"Recipe '{args.name}' sources.json not found in {rdir}")
    with open(src_path, "r", encoding="utf-8") as f:
        sources = json.load(f)

    bmap = get_benchmarks(sources)
    gpu_key = (args.gpu or next(iter(bmap), None) or "T4").upper()
    bench = dict(bmap.get(gpu_key) or {})

    if args.from_log:
        parsed = parse_run_log_timings(args.from_log, warm_only=args.warm_only)
        bench.update(parsed)
    if args.bootstrap is not None and args.bootstrap > 0:
        bench["bootstrap_s"] = round(args.bootstrap, 1)
    if args.first_image is not None and args.first_image > 0:
        bench["first_image_s"] = round(args.first_image, 1)
    if args.warm_image is not None and args.warm_image > 0:
        bench["warm_image_s"] = round(args.warm_image, 1)
    if args.cu_rate is not None and args.cu_rate > 0:
        bench["cu_rate_per_hr"] = round(args.cu_rate, 2)
    bench["updated_at"] = datetime.date.today().isoformat()

    bmap[gpu_key] = bench
    sources["benchmarks"] = bmap
    sources.pop("benchmark", None)
    with open(src_path, "w", encoding="utf-8") as f:
        json.dump(sources, f, ensure_ascii=False, indent=2)
    print(f"RECORDED timing for '{args.name}' [{gpu_key}]: {json.dumps(bench, ensure_ascii=False)}")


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
        hf_n, civ_n, note, bench_s = 0, 0, "", "-"
        if os.path.exists(src_path):
            with open(src_path, "r", encoding="utf-8") as f:
                s = json.load(f)
            hf_n = len(s.get("hf") or [])
            civ_n = len(s.get("civitai") or [])
            note = s.get("note") or ""
            bmap = get_benchmarks(s)
            parts = []
            for gpu, b in bmap.items():
                if b.get("warm_image_s"):
                    parts.append(f"{gpu}:{int(round(b['warm_image_s']))}s/w")
                elif b.get("first_image_s"):
                    parts.append(f"{gpu}:{int(round(b['first_image_s']))}s")
            if parts:
                bench_s = ",".join(parts)
        works = list_work_files(args.outputs_dir, name)
        latest = "-"
        if works:
            ts = datetime.datetime.fromtimestamp(os.path.getmtime(works[0]))
            latest = ts.strftime("%Y-%m-%d %H:%M")
        print(f"{name:<22} hf={hf_n} civ={civ_n} works={len(works):<3} {bench_s:<16} latest={latest:<16} {note}")


def cmd_show(args: argparse.Namespace) -> None:
    rdir = os.path.join(args.recipes_dir, args.name)
    wf = load_workflow(os.path.join(rdir, "workflow.json"))
    src_path = os.path.join(rdir, "sources.json")
    if os.path.exists(src_path):
        print("=== sources.json ===")
        with open(src_path, "r", encoding="utf-8") as f:
            print(f.read().strip())
    works = list_work_files(args.outputs_dir, args.name)
    print(f"=== works ({len(works)}) ===")
    for p in works[:10]:
        s = read_png_summary(p)
        print(f"  {s['file']}  {s.get('size', '?')}  seed={s.get('seed', '?')}")
    if len(works) > 10:
        print(f"  ... (+{len(works) - 10} more; run `recipe.py works {args.name}`)")
    print("=== workflow nodes ===")
    inspect_workflow(wf)


def cmd_works(args: argparse.Namespace) -> None:
    works = list_work_files(args.outputs_dir, args.name)
    if not works:
        print(f"No works found in {os.path.join(args.outputs_dir, args.name)}")
        return
    print(f"Recipe '{args.name}' works ({len(works)}) in {os.path.join(args.outputs_dir, args.name)}:")
    for p in works:
        s = read_png_summary(p)
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M")
        prompt_part = f"  {s['prompt']}" if s.get("prompt") else ""
        print(f"  {mtime}  {s['file']:<32}  {s.get('size', '?'):<10}  seed={str(s.get('seed', '?')):<11}{prompt_part}")


def cmd_archive(args: argparse.Namespace) -> None:
    rdir = os.path.join(args.recipes_dir, args.name)
    if not os.path.isdir(rdir):
        raise RuntimeError(f"Recipe '{args.name}' does not exist in {args.recipes_dir}")
    dest_dir = os.path.join(args.outputs_dir, args.name)
    os.makedirs(dest_dir, exist_ok=True)
    moved = []
    for src in args.files:
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
        dst = os.path.join(dest_dir, os.path.basename(src))
        if os.path.abspath(src) == os.path.abspath(dst):
            moved.append(dst)
            continue
        if args.copy:
            shutil.copy2(src, dst)
        else:
            shutil.move(src, dst)
        moved.append(dst)
    if args.as_preview and moved:
        shutil.copy2(moved[0], os.path.join(rdir, "preview.png"))
    verb = "COPIED" if args.copy else "ARCHIVED"
    print(f"{verb} {len(moved)} file(s) -> {dest_dir}")


def cmd_build(args: argparse.Namespace) -> None:
    rdir = os.path.join(args.recipes_dir, args.name)
    wf = load_workflow(os.path.join(rdir, "workflow.json"))
    src_path = os.path.join(rdir, "sources.json")
    if os.path.exists(src_path):
        with open(src_path, "r", encoding="utf-8") as f:
            sources = json.load(f)
    else:
        sources = {"hf": [], "civitai": []}

    prompt_file = getattr(args, "prompt_file", None)
    prompt_from_draft = getattr(args, "prompt_from_draft", None)
    prompt_target = getattr(args, "prompt_target", None)
    drafts_dir = getattr(args, "drafts_dir", None)
    if prompt_file and prompt_from_draft is not None:
        raise RuntimeError("Use either --prompt-file or --prompt-from-draft, not both.")

    set_files = list(args.set_file or [])
    tmp_dir: str | None = None
    tmp_prompt_path: str | None = None
    prompt_note: str | None = None
    try:
        if prompt_file:
            if not os.path.isfile(prompt_file):
                raise FileNotFoundError(prompt_file)
            target = resolve_prompt_target(wf, sources, prompt_target)
            set_files.append(f"{target}={prompt_file}")
            prompt_note = f"PROMPT_INJECTED target={target} source=file ({os.path.basename(prompt_file)})"
        elif prompt_from_draft is not None:
            target = resolve_prompt_target(wf, sources, prompt_target)
            draft_text = load_prompt_from_draft(prompt_from_draft, drafts_dir)
            tmp_dir = tempfile.mkdtemp(prefix="comfy_prompt_")
            if os.name != "nt":
                os.chmod(tmp_dir, 0o700)
            tmp_prompt_path = os.path.join(tmp_dir, "prompt.txt")
            fd = os.open(tmp_prompt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as tf:
                tf.write(draft_text)
            set_files.append(f"{target}={tmp_prompt_path}")
            prompt_note = f"PROMPT_INJECTED target={target} source=draft#{prompt_from_draft} chars={len(draft_text)}"

        seed_list = [int(x.strip()) for x in args.seed_list.split(",") if x.strip()] if args.seed_list else None
        records = expand_workflows(
            wf,
            out_dir=args.out_dir,
            prefix=args.prefix or args.name,
            sweeps=args.sweep,
            sets=args.set,
            set_files=set_files,
            seeds=args.count,
            seed_list=seed_list,
            seed_node=args.seed_node,
            prefix_node=args.prefix_node,
            keep_seed=args.keep_seed,
        )
    finally:
        if tmp_prompt_path and os.path.exists(tmp_prompt_path):
            try:
                os.remove(tmp_prompt_path)
            except OSError:
                pass
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if prompt_note:
        print(prompt_note)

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
    for gpu, b in get_benchmarks(sources).items():
        if b.get("first_image_s") or b.get("warm_image_s"):
            n = len(records)
            boot = float(b.get("bootstrap_s") or 0)
            first = float(b.get("first_image_s") or b.get("warm_image_s") or 0)
            warm = float(b.get("warm_image_s") or first)
            cold_total = boot + first + max(0, n - 1) * warm
            warm_total = n * warm
            rate = b.get("cu_rate_per_hr")
            cu_part = f" (~{(cold_total / 3600.0) * rate:.2f} CU cold / ~{(warm_total / 3600.0) * rate:.2f} CU warm)" if rate else ""
            print(f"ESTIMATE ({gpu}, n={n}): cold ~{format_eta(cold_total)} | warm ~{format_eta(warm_total)}{cu_part}")
    for r in records:
        print(f"  {r['workflow']}  prefix={r['filename_prefix']}  seed={r['seed']}  params={json.dumps(r['params'], ensure_ascii=False)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Save, inspect, build, and archive ComfyUI workflow recipes and works.")
    ap.add_argument("--recipes-dir", default=default_recipes_dir(), help="Recipes root (or env COMFY_RECIPES_DIR)")
    ap.add_argument("--outputs-dir", default=default_outputs_dir(), help="Outputs root (or env COMFY_OUTPUTS_DIR)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_save = sub.add_parser("save", help="Save a workflow PNG/JSON and its model sources as a recipe")
    p_save.add_argument("name", help="Recipe name (<base>-<style-or-purpose>[-variant], lowercase ASCII kebab-case)")
    p_save.add_argument("--from", dest="source", required=True, help="Source ComfyUI PNG or API workflow JSON")
    p_save.add_argument("--sources", help="Optional sources.json file to copy")
    p_save.add_argument("--hf", action="append", default=[], metavar="REPO:FILENAME[:SUBDIR]", help="HF file entry; repeatable")
    p_save.add_argument("--civitai", action="append", default=[], metavar="VERSION_ID[:SUBDIR]", help="Civitai version entry; repeatable")
    p_save.add_argument("--preview", help="Optional preview PNG path (defaults to --from if PNG)")
    p_save.add_argument("--tag", action="append", default=[], help="Optional tag; repeatable")
    p_save.add_argument("--prompt-target", help="Default prompt input NODE.KEY (e.g. 8.text) saved into sources.json")
    p_save.add_argument("--note", help="Short human note for the recipe (any language)")
    p_save.set_defaults(func=cmd_save)

    p_list = sub.add_parser("list", help="List saved recipes with work counts and latest timestamps")
    p_list.set_defaults(func=cmd_list)

    p_show = sub.add_parser("show", help="Show a recipe's sources, recent works, and workflow nodes")
    p_show.add_argument("name")
    p_show.set_defaults(func=cmd_show)

    p_works = sub.add_parser("works", help="List all archived works for a recipe with PNG metadata")
    p_works.add_argument("name")
    p_works.set_defaults(func=cmd_works)

    p_arch = sub.add_parser("archive", help="Move (or copy) output images into <outputs-dir>/<name>/")
    p_arch.add_argument("name", help="Target recipe name")
    p_arch.add_argument("files", nargs="+", help="Image/video file paths to archive")
    p_arch.add_argument("--copy", action="store_true", help="Copy instead of moving files")
    p_arch.add_argument("--as-preview", action="store_true", help="Also copy the first file as recipe preview.png")
    p_arch.set_defaults(func=cmd_archive)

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
    p_build.add_argument("--prompt-file", help="UTF-8 prompt text file injected into --prompt-target (or sources.json prompt_target); never echoed")
    p_build.add_argument("--prompt-from-draft", type=int, help="Local colab-prompt-refiner draft ID to inject without echoing text")
    p_build.add_argument("--prompt-target", help="Override NODE.KEY target (e.g. 8.text) for --prompt-file / --prompt-from-draft")
    p_build.add_argument("--drafts-dir", help="Local drafts directory for --prompt-from-draft (default: env COLAB_VLM_DRAFTS_DIR)")
    p_build.add_argument("--resolve-civitai", action="store_true", help="Resolve Civitai signed URLs into manifest.json now")
    p_build.add_argument("--host", default="civitai.red")
    p_build.add_argument("--cookie-stdin", action="store_true")
    p_build.add_argument("--cookie-json-stdin", action="store_true")
    p_build.add_argument("--api-key-env")
    p_build.set_defaults(func=cmd_build)

    p_rt = sub.add_parser("record-timing", help="Record observed per-GPU timings (from log or flags) into sources.json")
    p_rt.add_argument("name", help="Recipe name")
    p_rt.add_argument("--from-log", help="Parse timings from a run log (auto-deduplicates after === DONE ===; warm runs only update warm_image_s)")
    p_rt.add_argument("--gpu", help="GPU key (e.g. T4, L4; stored separately under benchmarks.<GPU>)")
    p_rt.add_argument("--warm-only", action="store_true", help="Force updating only warm_image_s (preserve bootstrap_s & first_image_s)")
    p_rt.add_argument("--bootstrap", type=float, help="Cold bootstrap seconds (clone + deps + downloads + ComfyUI ready)")
    p_rt.add_argument("--first-image", type=float, help="First (cold) image generation seconds")
    p_rt.add_argument("--warm-image", type=float, help="Subsequent (warm) image generation seconds")
    p_rt.add_argument("--cu-rate", type=float, help="Observed Colab CU/hr rate")
    p_rt.set_defaults(func=cmd_record_timing)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
