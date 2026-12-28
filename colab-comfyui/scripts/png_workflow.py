#!/usr/bin/env python3
"""Extract and mutate ComfyUI API-format workflows from PNG metadata or JSON.

Workflow-agnostic: works on any ComfyUI API graph (SDXL, Flux, Krea 2, MOSS, etc.)
without hardcoding node IDs.
"""

import argparse
import json
import random
import struct
import sys


def load_workflow(path: str) -> dict:
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["prompt"] if isinstance(data, dict) and "prompt" in data and isinstance(data["prompt"], dict) else data

    with open(path, "rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{path} is not a PNG file")
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            length, ctype = struct.unpack(">I4s", hdr)
            data = f.read(length)
            f.read(4)
            if ctype == b"tEXt":
                key, val = data.split(b"\x00", 1)
                if key == b"prompt":
                    return json.loads(val.decode("utf-8"))
    raise ValueError(f"No ComfyUI 'prompt' tEXt chunk found in {path}")


def parse_scalar(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def inspect_workflow(wf: dict) -> None:
    interesting = (
        "ckpt_name",
        "unet_name",
        "clip_name",
        "vae_name",
        "lora_name",
        "strength_model",
        "type",
        "width",
        "height",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "seed",
        "noise_seed",
        "filename_prefix",
        "text",
    )
    for nid, node in wf.items():
        ct = node.get("class_type", "?")
        ins = node.get("inputs", {})
        summary = {}
        for k in interesting:
            if k in ins and not isinstance(ins[k], list):
                v = ins[k]
                if isinstance(v, str) and len(v) > 80:
                    v = v[:77] + "..."
                summary[k] = v
        print(f"node {nid:>3}  {ct:<30} {json.dumps(summary, ensure_ascii=False)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract/mutate a ComfyUI API workflow from a PNG or JSON.")
    ap.add_argument("source", help="Input ComfyUI PNG or API workflow JSON")
    ap.add_argument("-o", "--out", help="Output workflow JSON path")
    ap.add_argument("--inspect", action="store_true", help="Print node summary and exit (unless --out is also set)")
    ap.add_argument("--seed", type=int, help="Set seed/noise_seed on sampler/noise nodes")
    ap.add_argument("--random-seed", action="store_true", help="Pick a fresh random 32-bit seed")
    ap.add_argument("--seed-node", help="Restrict --seed/--random-seed to a specific node ID")
    ap.add_argument("--prefix", help="Set filename_prefix on Save* nodes")
    ap.add_argument("--prefix-node", help="Restrict --prefix to a specific node ID")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NODE.KEY=VALUE",
        help="Set any node input (JSON-parsed if valid, else string); repeatable",
    )
    ap.add_argument(
        "--set-file",
        action="append",
        default=[],
        metavar="NODE.KEY=PATH",
        help="Set any node input from a UTF-8 text file (great for long prompts); repeatable",
    )
    args = ap.parse_args()

    wf = load_workflow(args.source)

    if args.inspect and not args.out:
        inspect_workflow(wf)
        return

    if args.seed is not None and args.random_seed:
        ap.error("Use either --seed or --random-seed, not both")

    new_seed = args.seed
    if args.random_seed:
        existing = {
            node.get("inputs", {}).get(k)
            for node in wf.values()
            for k in ("seed", "noise_seed")
            if isinstance(node.get("inputs", {}).get(k), int)
        }
        rng = random.SystemRandom()
        new_seed = rng.randint(100_000_000, 2_147_483_647)
        while new_seed in existing:
            new_seed = rng.randint(100_000_000, 2_147_483_647)

    if new_seed is not None:
        updated = []
        for nid, node in wf.items():
            if args.seed_node and nid != args.seed_node:
                continue
            ins = node.get("inputs", {})
            for k in ("seed", "noise_seed"):
                if k in ins and isinstance(ins[k], int):
                    ins[k] = new_seed
                    updated.append(f"{nid}.{k}")
        if not updated:
            raise RuntimeError("No integer seed/noise_seed input matched; pass --set NODE.KEY=VALUE")
        print(f"SEED {new_seed} -> {', '.join(updated)}", file=sys.stderr)

    if args.prefix is not None:
        updated = []
        for nid, node in wf.items():
            if args.prefix_node and nid != args.prefix_node:
                continue
            ins = node.get("inputs", {})
            if "filename_prefix" in ins and isinstance(ins["filename_prefix"], str):
                ins["filename_prefix"] = args.prefix
                updated.append(f"{nid}.filename_prefix")
        if not updated:
            raise RuntimeError("No filename_prefix input matched")
        print(f"PREFIX {args.prefix} -> {', '.join(updated)}", file=sys.stderr)

    for spec in args.set:
        lhs, val = spec.split("=", 1)
        nid, key = lhs.split(".", 1)
        wf[nid]["inputs"][key] = parse_scalar(val)

    for spec in args.set_file:
        lhs, fpath = spec.split("=", 1)
        nid, key = lhs.split(".", 1)
        with open(fpath, "r", encoding="utf-8") as f:
            wf[nid]["inputs"][key] = f.read().strip()

    if args.inspect:
        inspect_workflow(wf)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(wf, f, ensure_ascii=False, indent=2)
        print(f"WROTE {args.out}", file=sys.stderr)
    else:
        print(json.dumps(wf, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
