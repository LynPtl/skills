#!/usr/bin/env python3
"""Convert ComfyUI API-format workflow JSON to UI graph format (version 0.4).

Can run offline with `--object-info <file.json>` or live against a running
ComfyUI server (`--url http://127.0.0.1:8188`), and optionally upload the UI
workflow directly to ComfyUI's Workflows sidebar via
`POST /api/userdata/workflows%2F<name>.json?overwrite=true`.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid

WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
CONTROL_AFTER_GENERATE_FALLBACK_NODES = {"KSampler", "KSamplerAdvanced", "RandomNoise"}
CONTROL_AFTER_GENERATE_FALLBACK_INPUTS = {"seed", "noise_seed"}


def _opener_for_url(url: str) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def detect_workflow_format(data: object) -> str:
    """Return 'ui' for ComfyUI UI graph format or 'api' for API prompt format."""
    if not isinstance(data, dict):
        raise ValueError("Workflow JSON must be a JSON object")
    if isinstance(data.get("nodes"), list) and isinstance(data.get("links"), list):
        return "ui"
    node_entries = [
        v for k, v in data.items() if not str(k).startswith("_")
    ]
    if node_entries and all(
        isinstance(v, dict) and isinstance(v.get("class_type"), str) and isinstance(v.get("inputs"), dict)
        for v in node_entries
    ):
        return "api"
    raise ValueError(
        "Unrecognized workflow JSON format: expected UI graph (`nodes` + `links`) "
        "or API prompt (`class_type` + `inputs`)."
    )


def derive_workflow_name(path: str, explicit_name: str | None = None) -> str:
    """Derive a clean workflow base name (without .json) from a path or explicit override."""
    if explicit_name:
        name = explicit_name.strip()
        if name.lower().endswith(".json"):
            name = name[:-5]
        return name or "workflow"
    abs_path = os.path.abspath(path)
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    if stem.lower() in ("workflow", "workflow_api", "prompt"):
        parent = os.path.basename(os.path.dirname(abs_path))
        if parent and parent not in (".", "..", "/", "\\"):
            stem = parent
    return stem or "workflow"


def target_ui_filename(path: str, fmt: str, explicit_name: str | None = None) -> str:
    """Compute the uploaded filename under `workflows/` for UI passthrough vs API conversion."""
    base = derive_workflow_name(path, explicit_name=explicit_name)
    if fmt == "api":
        if not base.lower().endswith("-ui"):
            base = f"{base}-ui"
    return f"{base}.json"


def _is_api_link(val: object, valid_node_keys: set[str]) -> bool:
    return (
        isinstance(val, list)
        and len(val) == 2
        and isinstance(val[0], (str, int))
        and not isinstance(val[0], bool)
        and isinstance(val[1], int)
        and not isinstance(val[1], bool)
        and val[1] >= 0
        and str(val[0]) in valid_node_keys
    )


def _spec_config(spec: object) -> dict:
    if isinstance(spec, (list, tuple)) and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1]
    return {}


def _is_widget_input(spec: object) -> bool:
    if not isinstance(spec, (list, tuple)) or not spec:
        return False
    spec_type = spec[0]
    cfg = _spec_config(spec)
    if cfg.get("forceInput"):
        return False
    if isinstance(spec_type, list):
        return True
    if isinstance(spec_type, str) and spec_type in WIDGET_TYPES:
        return True
    return False


def _socket_type_for_spec(spec: object) -> str:
    if not isinstance(spec, (list, tuple)) or not spec:
        return "*"
    spec_type = spec[0]
    if isinstance(spec_type, list):
        return "COMBO"
    if isinstance(spec_type, str):
        return spec_type
    return "*"


def _default_widget_value(spec: object) -> object:
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    spec_type = spec[0]
    cfg = _spec_config(spec)
    if "default" in cfg:
        return cfg["default"]
    if isinstance(spec_type, list):
        return spec_type[0] if spec_type else ""
    if spec_type == "COMBO":
        opts = cfg.get("options")
        if isinstance(opts, list) and opts:
            return opts[0]
        return ""
    if spec_type == "INT":
        return 0
    if spec_type == "FLOAT":
        return 0.0
    if spec_type == "BOOLEAN":
        return False
    if spec_type == "STRING":
        return ""
    return None


def _needs_control_after_generate(class_type: str, input_name: str, spec: object) -> bool:
    if not isinstance(spec, (list, tuple)) or not spec:
        return False
    spec_type = spec[0]
    cfg = _spec_config(spec)
    if cfg.get("forceInput"):
        return False
    if "control_after_generate" in cfg:
        return bool(cfg["control_after_generate"])
    return (
        spec_type == "INT"
        and class_type in CONTROL_AFTER_GENERATE_FALLBACK_NODES
        and input_name in CONTROL_AFTER_GENERATE_FALLBACK_INPUTS
    )


def _iter_ordered_specs(node_info: dict) -> list[tuple[str, object, bool]]:
    """Return ordered list of (input_name, spec, is_optional) for required + optional inputs."""
    input_def = node_info.get("input") or {}
    input_order = node_info.get("input_order") or {}
    out: list[tuple[str, object, bool]] = []
    seen: set[str] = set()

    for section, is_opt in (("required", False), ("optional", True)):
        sec_dict = input_def.get(section)
        if not isinstance(sec_dict, dict):
            continue
        order_list = input_order.get(section)
        keys = list(order_list) if isinstance(order_list, list) else []
        for k in sec_dict.keys():
            if k not in keys:
                keys.append(k)
        for k in keys:
            if k in sec_dict and k not in seen:
                seen.add(k)
                out.append((k, sec_dict[k], is_opt))
    return out


def fetch_object_info(
    base_url: str,
    class_types: list[str] | set[str],
    timeout: float = 15.0,
    warn_stream=None,
) -> dict:
    """Fetch `/api/object_info/<class_type>` for each unique class_type from a live ComfyUI server."""
    err_out = warn_stream if warn_stream is not None else sys.stderr
    base = base_url.rstrip("/")
    opener = _opener_for_url(base)
    merged: dict = {}

    for ct in sorted(set(class_types)):
        encoded = urllib.parse.quote(ct, safe="")
        url = f"{base}/api/object_info/{encoded}"
        try:
            with opener.open(url, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and ct in data and isinstance(data[ct], dict):
                merged[ct] = data[ct]
            elif isinstance(data, dict) and data:
                # Some versions may return the node dict directly
                if "input" in data or "output" in data:
                    merged[ct] = data
                else:
                    merged.update(data)
            else:
                print(
                    f"[api_to_ui] WARN: empty object_info for class_type '{ct}'",
                    file=err_out,
                    flush=True,
                )
        except urllib.error.HTTPError as e:
            print(
                f"[api_to_ui] WARN: /api/object_info/{ct} returned HTTP {e.code}; using fallback inference",
                file=err_out,
                flush=True,
            )
        except Exception as e:
            print(
                f"[api_to_ui] WARN: failed to fetch /api/object_info/{ct}: {e}",
                file=err_out,
                flush=True,
            )
    return merged


def _assign_int_ids(api_nodes: dict[str, dict]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    used: set[int] = set()
    non_int_keys: list[str] = []

    for k in api_nodes.keys():
        try:
            val = int(k)
            if val > 0 and val not in used:
                mapping[k] = val
                used.add(val)
                continue
        except (ValueError, TypeError):
            pass
        non_int_keys.append(k)

    next_id = (max(used) + 1) if used else 1
    for k in sorted(non_int_keys):
        while next_id in used:
            next_id += 1
        mapping[k] = next_id
        used.add(next_id)
        next_id += 1
    return mapping


def _compute_topological_columns(
    node_ids: list[int],
    edges: list[tuple[int, int]],
) -> tuple[dict[int, int], list[int]]:
    """Return (col_by_id, topo_order) guaranteeing col[u] < col[v] for all DAG edges u -> v."""
    adj: dict[int, list[int]] = {nid: [] for nid in node_ids}
    indeg: dict[int, int] = {nid: 0 for nid in node_ids}
    seen_edges: set[tuple[int, int]] = set()
    for u, v in edges:
        if u == v or u not in adj or v not in adj or (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        adj[u].append(v)
        indeg[v] += 1

    col: dict[int, int] = {nid: 0 for nid in node_ids}
    queue = collections.deque(sorted(nid for nid in node_ids if indeg[nid] == 0))
    topo: list[int] = []

    while queue:
        u = queue.popleft()
        topo.append(u)
        for v in sorted(adj[u]):
            if col[u] + 1 > col[v]:
                col[v] = col[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    # Graceful fallback if a malformed graph ever contains a cycle
    if len(topo) < len(node_ids):
        remaining = [nid for nid in sorted(node_ids) if nid not in set(topo)]
        base_col = (max(col.values()) + 1) if col else 0
        for idx, nid in enumerate(remaining):
            col[nid] = base_col + idx
            topo.append(nid)

    return col, topo


def convert_api_to_ui(
    api_workflow: dict,
    object_info: dict,
    warn_stream=None,
) -> dict:
    """Convert a ComfyUI API-format workflow dict into a valid UI graph dict (version 0.4)."""
    err_out = warn_stream if warn_stream is not None else sys.stderr
    api_nodes: dict[str, dict] = {
        str(k): v
        for k, v in api_workflow.items()
        if not str(k).startswith("_") and isinstance(v, dict) and "class_type" in v
    }
    valid_keys = set(api_nodes.keys())
    key_to_id = _assign_int_ids(api_nodes)
    id_to_key = {v: k for k, v in key_to_id.items()}

    # First pass: inspect referenced output slots per origin node so fallback nodes know output count
    max_out_slot_used: dict[int, int] = {}
    for raw_key, node_def in api_nodes.items():
        raw_inputs = node_def.get("inputs") or {}
        if not isinstance(raw_inputs, dict):
            continue
        for val in raw_inputs.values():
            if _is_api_link(val, valid_keys):
                src_id = key_to_id[str(val[0])]
                src_slot = int(val[1])
                if src_slot > max_out_slot_used.get(src_id, -1):
                    max_out_slot_used[src_id] = src_slot

    # Build node skeletons, inputs, widgets_values, and collect links
    nodes_by_id: dict[int, dict] = {}
    out_slot_links: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    links: list[list] = []
    edges: list[tuple[int, int]] = []
    parents_by_id: dict[int, list[int]] = collections.defaultdict(list)
    multiline_nodes: set[int] = set()
    link_id_counter = 1

    # Helper to look up origin output type from object_info
    def origin_output_type(src_id: int, src_slot: int) -> str | None:
        src_ct = api_nodes[id_to_key[src_id]]["class_type"]
        info = object_info.get(src_ct)
        if isinstance(info, dict):
            outs = info.get("output") or []
            if 0 <= src_slot < len(outs) and isinstance(outs[src_slot], str):
                return outs[src_slot]
        return None

    for nid in sorted(id_to_key.keys()):
        raw_key = id_to_key[nid]
        node_def = api_nodes[raw_key]
        class_type = node_def["class_type"]
        raw_inputs = node_def.get("inputs") or {}
        if not isinstance(raw_inputs, dict):
            raw_inputs = {}
        node_info = object_info.get(class_type)

        ui_inputs: list[dict] = []
        widgets_values: list[object] = []

        if isinstance(node_info, dict):
            ordered_specs = _iter_ordered_specs(node_info)
            known_names = {name for name, _, _ in ordered_specs}

            for in_name, spec, is_opt in ordered_specs:
                cfg = _spec_config(spec)
                is_widget = _is_widget_input(spec)
                sock_type = _socket_type_for_spec(spec)
                has_val = in_name in raw_inputs
                val = raw_inputs.get(in_name)
                is_linked = has_val and _is_api_link(val, valid_keys)

                if cfg.get("multiline"):
                    multiline_nodes.add(nid)

                if is_widget:
                    if is_linked:
                        src_id = key_to_id[str(val[0])]
                        src_slot = int(val[1])
                        link_type = origin_output_type(src_id, src_slot) or sock_type
                        lid = link_id_counter
                        link_id_counter += 1
                        target_slot = len(ui_inputs)
                        slot_obj: dict = {
                            "name": in_name,
                            "type": sock_type,
                            "widget": {"name": in_name},
                            "link": lid,
                        }
                        if is_opt:
                            slot_obj["shape"] = 7
                        ui_inputs.append(slot_obj)
                        links.append([lid, src_id, src_slot, nid, target_slot, link_type])
                        out_slot_links[(src_id, src_slot)].append(lid)
                        edges.append((src_id, nid))
                        parents_by_id[nid].append(src_id)
                        # Keep widget slot placeholder aligned in widgets_values
                        widgets_values.append(_default_widget_value(spec))
                    else:
                        if has_val:
                            widgets_values.append(val)
                        else:
                            widgets_values.append(_default_widget_value(spec))
                    if _needs_control_after_generate(class_type, in_name, spec):
                        widgets_values.append("fixed")
                else:
                    # Link-only socket input
                    if is_linked:
                        src_id = key_to_id[str(val[0])]
                        src_slot = int(val[1])
                        link_type = origin_output_type(src_id, src_slot) or sock_type
                        lid = link_id_counter
                        link_id_counter += 1
                        target_slot = len(ui_inputs)
                        slot_obj = {
                            "name": in_name,
                            "type": sock_type,
                            "link": lid,
                        }
                        if is_opt:
                            slot_obj["shape"] = 7
                        ui_inputs.append(slot_obj)
                        links.append([lid, src_id, src_slot, nid, target_slot, link_type])
                        out_slot_links[(src_id, src_slot)].append(lid)
                        edges.append((src_id, nid))
                        parents_by_id[nid].append(src_id)
                    else:
                        slot_obj = {
                            "name": in_name,
                            "type": sock_type,
                            "link": None,
                        }
                        if is_opt:
                            slot_obj["shape"] = 7
                        ui_inputs.append(slot_obj)

            # Warn on extra unknown API inputs (never crash)
            for extra_name, extra_val in raw_inputs.items():
                if extra_name in known_names:
                    continue
                print(
                    f"[api_to_ui] WARN: node {raw_key} ({class_type}) has unknown input '{extra_name}'",
                    file=err_out,
                    flush=True,
                )
                if _is_api_link(extra_val, valid_keys):
                    src_id = key_to_id[str(extra_val[0])]
                    src_slot = int(extra_val[1])
                    link_type = origin_output_type(src_id, src_slot) or "*"
                    lid = link_id_counter
                    link_id_counter += 1
                    target_slot = len(ui_inputs)
                    ui_inputs.append({"name": extra_name, "type": link_type, "link": lid})
                    links.append([lid, src_id, src_slot, nid, target_slot, link_type])
                    out_slot_links[(src_id, src_slot)].append(lid)
                    edges.append((src_id, nid))
                    parents_by_id[nid].append(src_id)
        else:
            print(
                f"[api_to_ui] WARN: class_type '{class_type}' not in object_info; using best-effort inference",
                file=err_out,
                flush=True,
            )
            for in_name, val in raw_inputs.items():
                if _is_api_link(val, valid_keys):
                    src_id = key_to_id[str(val[0])]
                    src_slot = int(val[1])
                    link_type = origin_output_type(src_id, src_slot) or "*"
                    lid = link_id_counter
                    link_id_counter += 1
                    target_slot = len(ui_inputs)
                    ui_inputs.append({"name": in_name, "type": link_type, "link": lid})
                    links.append([lid, src_id, src_slot, nid, target_slot, link_type])
                    out_slot_links[(src_id, src_slot)].append(lid)
                    edges.append((src_id, nid))
                    parents_by_id[nid].append(src_id)
                else:
                    if isinstance(val, str) and len(val) > 80:
                        multiline_nodes.add(nid)
                    widgets_values.append(val)
                    if class_type in CONTROL_AFTER_GENERATE_FALLBACK_NODES and in_name in CONTROL_AFTER_GENERATE_FALLBACK_INPUTS:
                        widgets_values.append("fixed")

        node_obj: dict = {
            "id": nid,
            "type": class_type,
            "pos": [0, 0],
            "size": [320, 120],
            "flags": {},
            "order": 0,
            "mode": 0,
            "inputs": ui_inputs,
            "outputs": [],
            "properties": {"Node name for S&R": class_type},
            "widgets_values": widgets_values,
        }
        meta = node_def.get("_meta")
        if isinstance(meta, dict) and isinstance(meta.get("title"), str) and meta["title"].strip():
            node_obj["title"] = meta["title"].strip()
        nodes_by_id[nid] = node_obj

    # Second pass: populate outputs (now that out_slot_links is complete)
    for nid, node_obj in nodes_by_id.items():
        class_type = node_obj["type"]
        node_info = object_info.get(class_type)
        ui_outputs: list[dict] = []
        if isinstance(node_info, dict):
            out_types = node_info.get("output") or []
            out_names = node_info.get("output_name") or out_types
            for slot_idx, out_type in enumerate(out_types):
                out_name = out_names[slot_idx] if slot_idx < len(out_names) else str(out_type)
                ui_outputs.append(
                    {
                        "name": str(out_name),
                        "type": str(out_type),
                        "slot_index": slot_idx,
                        "links": list(out_slot_links.get((nid, slot_idx), [])),
                    }
                )
        else:
            count = max_out_slot_used.get(nid, -1) + 1
            for slot_idx in range(count):
                ui_outputs.append(
                    {
                        "name": f"OUT_{slot_idx}",
                        "type": "*",
                        "slot_index": slot_idx,
                        "links": list(out_slot_links.get((nid, slot_idx), [])),
                    }
                )
        node_obj["outputs"] = ui_outputs

    # Layout: topological columns left-to-right
    all_ids = sorted(nodes_by_id.keys())
    col_by_id, topo_order = _compute_topological_columns(all_ids, edges)
    order_idx = {nid: i for i, nid in enumerate(topo_order)}

    # Estimate node sizes
    for nid, node_obj in nodes_by_id.items():
        is_multi = nid in multiline_nodes or any(
            isinstance(v, str) and len(v) > 80 for v in node_obj["widgets_values"]
        )
        width = 400 if is_multi else 320
        slot_rows = max(len(node_obj["inputs"]), len(node_obj["outputs"]), 1)
        widget_rows = len(node_obj["widgets_values"])
        height = max(84, 54 + slot_rows * 24 + widget_rows * 28 + (90 if is_multi else 0))
        node_obj["size"] = [width, height]
        node_obj["order"] = order_idx[nid]

    cols: dict[int, list[int]] = collections.defaultdict(list)
    for nid in all_ids:
        cols[col_by_id[nid]].append(nid)

    col_x_step = 460
    start_x = 60
    start_y = 60
    y_gap = 60
    y_pos_by_id: dict[int, float] = {}

    for c in sorted(cols.keys()):
        col_nodes = cols[c]

        def sort_key(nid: int) -> tuple[float, int]:
            ps = [y_pos_by_id[p] for p in parents_by_id.get(nid, []) if p in y_pos_by_id]
            bary = (sum(ps) / len(ps)) if ps else float(nid) * 1000.0
            return (bary, nid)

        col_nodes.sort(key=sort_key)
        cur_y = start_y
        x = start_x + c * col_x_step
        for nid in col_nodes:
            nodes_by_id[nid]["pos"] = [x, cur_y]
            y_pos_by_id[nid] = cur_y
            cur_y += nodes_by_id[nid]["size"][1] + y_gap

    ordered_nodes = [nodes_by_id[nid] for nid in topo_order]
    return {
        "id": str(uuid.uuid4()),
        "revision": 0,
        "last_node_id": max(all_ids) if all_ids else 0,
        "last_link_id": len(links),
        "nodes": ordered_nodes,
        "links": links,
        "groups": [],
        "config": {},
        "extra": {
            "ds": {"scale": 0.85, "offset": [0, 0]},
        },
        "version": 0.4,
    }


def upload_ui_workflow(
    base_url: str,
    ui_workflow: dict,
    filename: str,
    timeout: float = 15.0,
) -> str:
    """POST a UI-format workflow JSON to ComfyUI's userdata workflows directory."""
    base = base_url.rstrip("/")
    clean_name = filename.strip().lstrip("/")
    if not clean_name.lower().endswith(".json"):
        clean_name += ".json"
    encoded = urllib.parse.quote(f"workflows/{clean_name}", safe="")
    url = f"{base}/api/userdata/{encoded}?overwrite=true"
    payload = json.dumps(ui_workflow, ensure_ascii=False, indent=2).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = _opener_for_url(base)
    try:
        with opener.open(req, timeout=timeout) as resp:
            if resp.status not in (200, 201, 204):
                body = resp.read().decode("utf-8", "replace")[:500]
                raise RuntimeError(f"Upload failed HTTP {resp.status}: {body}")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"POST {url} failed HTTP {e.code}: {body}") from e
    return f"{base}/api/userdata/{encoded}"


def prepare_and_upload_workflow(
    workflow_path: str,
    base_url: str,
    explicit_name: str | None = None,
    warn_stream=None,
) -> tuple[str, str, int, int]:
    """Load a workflow (API or UI), convert if API, and upload to ComfyUI userdata.

    Returns (uploaded_filename, userdata_url, node_count, link_count).
    """
    err_out = warn_stream if warn_stream is not None else sys.stderr
    with open(workflow_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    fmt = detect_workflow_format(raw)
    out_filename = target_ui_filename(workflow_path, fmt, explicit_name=explicit_name)

    if fmt == "ui":
        ui_wf = raw
        print(
            f"[api_to_ui] detected UI-format workflow ({len(ui_wf.get('nodes', []))} nodes); uploading directly",
            file=err_out,
            flush=True,
        )
    else:
        class_types = [
            v["class_type"]
            for k, v in raw.items()
            if not str(k).startswith("_") and isinstance(v, dict) and isinstance(v.get("class_type"), str)
        ]
        obj_info = fetch_object_info(base_url, class_types, warn_stream=err_out)
        ui_wf = convert_api_to_ui(raw, obj_info, warn_stream=err_out)
        print(
            f"[api_to_ui] converted API workflow -> UI format "
            f"(nodes={len(ui_wf['nodes'])}, links={len(ui_wf['links'])})",
            file=err_out,
            flush=True,
        )

    userdata_url = upload_ui_workflow(base_url, ui_wf, out_filename)
    print(f"[api_to_ui] uploaded workflows/{out_filename} -> {userdata_url}", file=err_out, flush=True)
    return out_filename, userdata_url, len(ui_wf.get("nodes", [])), len(ui_wf.get("links", []))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert ComfyUI API-format workflow JSON to UI graph format (and optionally upload to WebUI)."
    )
    ap.add_argument("input", help="Input workflow JSON path (API format or UI format)")
    ap.add_argument("-o", "--output", default=None, help="Output UI workflow JSON path (default: stdout unless --upload)")
    ap.add_argument(
        "--object-info",
        default=None,
        help="Path to an offline ComfyUI /api/object_info JSON dump (avoids live HTTP calls)",
    )
    ap.add_argument(
        "--url",
        default="http://127.0.0.1:8188",
        help="Live ComfyUI base URL for /api/object_info and --upload (default: http://127.0.0.1:8188)",
    )
    ap.add_argument(
        "--upload",
        action="store_true",
        help="Upload the resulting UI workflow to <url>/api/userdata/workflows%%2F<name>.json?overwrite=true",
    )
    ap.add_argument(
        "--name",
        default=None,
        help="Override target workflow filename (without .json) when using --upload",
    )
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        raw = json.load(f)

    fmt = detect_workflow_format(raw)
    if fmt == "ui":
        ui_wf = raw
        print(
            f"[api_to_ui] input is already UI format (nodes={len(ui_wf.get('nodes', []))}, links={len(ui_wf.get('links', []))})",
            file=sys.stderr,
        )
    else:
        if args.object_info:
            with open(args.object_info, "r", encoding="utf-8") as f:
                obj_info = json.load(f)
        else:
            class_types = [
                v["class_type"]
                for k, v in raw.items()
                if not str(k).startswith("_") and isinstance(v, dict) and isinstance(v.get("class_type"), str)
            ]
            obj_info = fetch_object_info(args.url, class_types)
        ui_wf = convert_api_to_ui(raw, obj_info)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(ui_wf, f, indent=2, ensure_ascii=False)
        print(
            f"[api_to_ui] wrote {args.output} (nodes={len(ui_wf.get('nodes', []))}, links={len(ui_wf.get('links', []))})",
            file=sys.stderr,
        )

    if args.upload:
        fname = target_ui_filename(args.input, fmt, explicit_name=args.name)
        userdata_url = upload_ui_workflow(args.url, ui_wf, fname)
        print(f"UPLOADED workflows/{fname} ({userdata_url})")
    elif not args.output:
        print(json.dumps(ui_wf, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
