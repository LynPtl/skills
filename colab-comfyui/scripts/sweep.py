#!/usr/bin/env python3
"""Expand any ComfyUI PNG or API workflow JSON into a Cartesian parameter/seed sweep.

Workflow-agnostic: works on any ComfyUI API graph without hardcoded node IDs.
Outputs `wf_01.json .. wf_NN.json` plus a `grid.json` index into `--out-dir`,
ready to pass directly to `run_comfy.py --workflow ...`.
"""

import argparse
import copy
import itertools
import json
import os
import random
import sys

from png_workflow import load_workflow, parse_scalar


def set_seed(wf: dict, seed: int, seed_node: str | None) -> list[str]:
    updated = []
    for nid, node in wf.items():
        if seed_node and nid != seed_node:
            continue
        ins = node.get("inputs", {})
        for k in ("seed", "noise_seed"):
            if k in ins and isinstance(ins[k], int):
                ins[k] = seed
                updated.append(f"{nid}.{k}")
    if not updated:
        raise RuntimeError("No integer seed/noise_seed input found; pass --seed-node or omit seed sweeping")
    return updated


def set_prefix(wf: dict, prefix: str, prefix_node: str | None) -> list[str]:
    updated = []
    for nid, node in wf.items():
        if prefix_node and nid != prefix_node:
            continue
        ins = node.get("inputs", {})
        if "filename_prefix" in ins and isinstance(ins["filename_prefix"], str):
            ins["filename_prefix"] = prefix
            updated.append(f"{nid}.filename_prefix")
    return updated


def expand_workflows(
    base_wf: dict,
    out_dir: str,
    prefix: str = "batch",
    sweeps: list[str] | None = None,
    sets: list[str] | None = None,
    set_files: list[str] | None = None,
    seeds: int = 1,
    seed_list: list[int] | None = None,
    seed_node: str | None = None,
    prefix_node: str | None = None,
    keep_seed: bool = False,
) -> list[dict]:
    wf0 = copy.deepcopy(base_wf)

    for spec in sets or []:
        lhs, val = spec.split("=", 1)
        nid, key = lhs.split(".", 1)
        wf0[nid]["inputs"][key] = parse_scalar(val)

    for spec in set_files or []:
        lhs, fpath = spec.split("=", 1)
        nid, key = lhs.split(".", 1)
        with open(fpath, "r", encoding="utf-8") as f:
            wf0[nid]["inputs"][key] = f.read().strip()

    axes: list[tuple[str, str, list]] = []
    for spec in sweeps or []:
        lhs, raw_vals = spec.split("=", 1)
        nid, key = lhs.split(".", 1)
        vals = [parse_scalar(v.strip()) for v in raw_vals.split(",") if v.strip() != ""]
        if not vals:
            raise ValueError(f"Empty sweep values in: {spec}")
        axes.append((nid, key, vals))

    if seed_list:
        chosen_seeds: list[int | None] = list(seed_list)
    elif keep_seed:
        chosen_seeds = [None]
    else:
        rng = random.SystemRandom()
        chosen_seeds = []
        while len(chosen_seeds) < max(1, seeds):
            s = rng.randint(100_000_000, 2_147_483_647)
            if s not in chosen_seeds:
                chosen_seeds.append(s)

    combos = list(itertools.product(*[vals for _, _, vals in axes])) if axes else [()]
    os.makedirs(out_dir, exist_ok=True)

    records = []
    idx = 0
    width = max(2, len(str(len(combos) * len(chosen_seeds))))
    for combo in combos:
        for seed in chosen_seeds:
            idx += 1
            wf = copy.deepcopy(wf0)
            params = {}
            for (nid, key, _), val in zip(axes, combo):
                wf[nid]["inputs"][key] = val
                params[f"{nid}.{key}"] = val
            if seed is not None:
                set_seed(wf, seed, seed_node)
            job_prefix = f"{prefix}_{idx:0{width}d}"
            set_prefix(wf, job_prefix, prefix_node)

            wf_name = f"wf_{idx:0{width}d}.json"
            wf_path = os.path.join(out_dir, wf_name)
            with open(wf_path, "w", encoding="utf-8") as f:
                json.dump(wf, f, ensure_ascii=False, indent=2)

            records.append(
                {
                    "index": idx,
                    "workflow": wf_name,
                    "filename_prefix": job_prefix,
                    "seed": seed,
                    "params": params,
                }
            )

    grid_path = os.path.join(out_dir, "grid.json")
    with open(grid_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a Cartesian parameter/seed sweep of ComfyUI workflows.")
    ap.add_argument("source", help="Input ComfyUI PNG or API workflow JSON")
    ap.add_argument("-o", "--out-dir", required=True, help="Directory to write wf_XX.json files and grid.json")
    ap.add_argument("--prefix", default="sweep", help="Base filename_prefix (suffixed _01.._NN)")
    ap.add_argument(
        "--sweep",
        action="append",
        default=[],
        metavar="NODE.KEY=V1,V2,...",
        help="Cartesian sweep axis (comma-separated values); repeatable",
    )
    ap.add_argument("--seeds", type=int, default=1, help="Number of fresh random seeds per parameter combo")
    ap.add_argument("--seed-list", help="Comma-separated fixed seeds (e.g. 101,202) for apples-to-apples comparison")
    ap.add_argument("--keep-seed", action="store_true", help="Keep original workflow seed unchanged")
    ap.add_argument("--seed-node", help="Restrict seed updates to a specific node ID")
    ap.add_argument("--prefix-node", help="Restrict filename_prefix updates to a specific node ID")
    ap.add_argument("--set", action="append", default=[], metavar="NODE.KEY=VALUE", help="Fixed override; repeatable")
    ap.add_argument("--set-file", action="append", default=[], metavar="NODE.KEY=PATH", help="Fixed text-file override; repeatable")
    args = ap.parse_args()

    seed_list = [int(x.strip()) for x in args.seed_list.split(",") if x.strip()] if args.seed_list else None
    wf = load_workflow(args.source)
    records = expand_workflows(
        wf,
        out_dir=args.out_dir,
        prefix=args.prefix,
        sweeps=args.sweep,
        sets=args.set,
        set_files=args.set_file,
        seeds=args.seeds,
        seed_list=seed_list,
        seed_node=args.seed_node,
        prefix_node=args.prefix_node,
        keep_seed=args.keep_seed,
    )
    print(f"GENERATED {len(records)} workflows in {args.out_dir}", file=sys.stderr)
    for r in records:
        print(f"  {r['workflow']}  prefix={r['filename_prefix']}  seed={r['seed']}  params={json.dumps(r['params'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
