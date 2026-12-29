"""Inference subcommands: ask and idea (plus SSH payload call_infer)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time

from .colab_io import require_state, ssh_json, upload_file
from .config import (
    ASSETS_DIR,
    DEFAULT_MAX_HISTORY_MESSAGES,
    REMOTE_BUNDLE_PATH,
    SKILL_ROOT,
    atomic_write_json,
    die,
    get_history_path,
    get_session_name,
    iso_now,
    log,
    read_json,
    read_text,
)
from .drafts import append_drafts, find_draft
from .prompting import (
    build_idea_seeds,
    build_idea_user_prompt,
    build_mutation_seeds,
    build_remix_note,
    clean_prompt_output,
    idea_params,
    load_dice,
    parse_idea_json,
    prepare_local_image,
)
from .tunnel import active_webui_tunnel, call_infer_tunnel


def call_infer(
    session: str,
    messages: list[dict],
    params: dict,
    image_path: str | None = None,
    timeout: int = 900,
) -> dict:
    payload: dict = {"messages": messages, "params": params}
    if image_path:
        payload["image_path"] = image_path
    fd, tmp = tempfile.mkstemp(prefix="cpr_payload_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        remote_payload = "/tmp/cpr_payload.json"
        upload_file(session, tmp, remote_payload)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    res = ssh_json(
        session,
        ["python3", REMOTE_BUNDLE_PATH, "infer", "--payload", remote_payload],
        timeout=timeout,
        retries=1,
    )
    if not res.get("ok"):
        err = res.get("error") or res
        raise RuntimeError(f"remote inference failed: {err}")
    return res


def cmd_ask(args: argparse.Namespace) -> None:
    state = require_state()
    session = state.get("session") or get_session_name()
    instruction = " ".join(args.instruction).strip()
    if not instruction and not args.image:
        die("nothing to do: pass an instruction and/or --image PATH")

    history_path = get_history_path()
    if args.reset:
        try:
            os.remove(history_path)
        except FileNotFoundError:
            pass
        log("history reset")

    reverse_prompt_path = os.path.join(ASSETS_DIR, "reverse_prompt.txt")
    if not os.path.isfile(reverse_prompt_path):
        die("missing assets/reverse_prompt.txt")
    system_prompt = read_text(reverse_prompt_path).strip()

    hist_obj = read_json(history_path, {}) if not args.reset else {}
    history = hist_obj.get("messages", []) if isinstance(hist_obj, dict) else []
    if not isinstance(history, list):
        history = []

    tunnel = active_webui_tunnel()
    remote_image = None
    tunnel_image = None
    local_tmp_image = None
    if args.image:
        prepared = prepare_local_image(args.image)
        if prepared != args.image:
            local_tmp_image = prepared
        if tunnel:
            tunnel_image = prepared
            log(
                f"webui tunnel active: embedding reference image "
                f"({os.path.getsize(prepared) / 1024:.0f} KB) locally (no ssh/upload)"
            )
        else:
            with open(prepared, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()[:10]
            remote_image = f"/tmp/cpr_ref_{digest}.jpg"
            log(f"uploading reference image ({os.path.getsize(prepared) / 1024:.0f} KB) -> {remote_image}")
            try:
                upload_file(session, prepared, remote_image)
            finally:
                if local_tmp_image:
                    try:
                        os.remove(local_tmp_image)
                    except OSError:
                        pass
                    local_tmp_image = None

    parts = []
    if args.remix:
        parts.append(build_remix_note(load_dice()))
    if instruction:
        parts.append(instruction)
    elif args.image:
        parts.append("Reverse-engineer this image into a detailed English prompt.")
    user_text = "\n".join(parts)

    messages = [{"role": "system", "content": system_prompt}]
    for m in history:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_text})

    remember_user = ("[reference image attached]\n" + user_text) if args.image else user_text
    params = {"temperature": 0.35, "top_p": 0.85, "min_p": 0.05, "max_tokens": 1024, "no_think": True}

    log(
        f"requesting prompt ({'vision' if (remote_image or tunnel_image) else 'text'}, "
        f"{len(history) // 2} history turns{', via webui tunnel' if tunnel else ''}) ..."
    )
    t0 = time.time()
    try:
        if tunnel:
            res = call_infer_tunnel(int(tunnel["port"]), messages, params, image_path=tunnel_image)
        else:
            res = call_infer(session, messages, params, image_path=remote_image)
    finally:
        if local_tmp_image:
            try:
                os.remove(local_tmp_image)
            except OSError:
                pass
    prompt = clean_prompt_output(res.get("content") or "")
    if not prompt:
        raise RuntimeError(
            "model returned empty prompt (finish_reason=%r, reasoning_len=%s, content_len=%s)"
            % (res.get("finish_reason"), res.get("reasoning_len"), res.get("content_raw_len"))
        )
    elapsed = time.time() - t0
    log(
        f"inference done in {elapsed:.1f}s "
        f"(finish={res.get('finish_reason')}, reasoning_len={res.get('reasoning_len')})"
    )

    history.append({"role": "user", "content": remember_user})
    history.append({"role": "assistant", "content": prompt})
    if len(history) > DEFAULT_MAX_HISTORY_MESSAGES:
        keep = DEFAULT_MAX_HISTORY_MESSAGES - 2
        history = history[:2] + history[-keep:] if keep > 0 else history[-DEFAULT_MAX_HISTORY_MESSAGES:]
        log(f"history truncated to {len(history)} messages (first turn preserved)")
    atomic_write_json(history_path, {"session": session, "updated_at": iso_now(), "messages": history})

    print("<<<PROMPT_START>>>")
    print(prompt)
    print("<<<PROMPT_END>>>")


def _idea_call_and_parse(session: str, system_prompt: str, user_prompt: str, count: int) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    tunnel = active_webui_tunnel()
    if tunnel:
        log("idea: webui tunnel active, calling llama-server via local forward (no ssh)")
        res = call_infer_tunnel(int(tunnel["port"]), messages, idea_params(count))
    else:
        res = call_infer(session, messages, idea_params(count))
    log(
        f"idea call done in {res.get('elapsed_s')}s finish={res.get('finish_reason')} "
        f"reasoning_len={res.get('reasoning_len')} raw_len={res.get('content_raw_len')}"
    )
    return parse_idea_json(res.get("content") or "")


def cmd_idea(args: argparse.Namespace) -> None:
    state = require_state()
    session = state.get("session") or get_session_name()
    count = int(args.count)
    if count < 1:
        die("--count must be >= 1")
    if count > 15:
        log(f"warning: count={count} is large for an 8192-token context; results may be truncated")
    brainstorm_path = os.path.join(ASSETS_DIR, "brainstorm_prompt.txt")
    if not os.path.isfile(brainstorm_path):
        die("missing assets/brainstorm_prompt.txt")
    system_prompt = read_text(brainstorm_path).strip()
    dice = load_dice()

    base_draft = find_draft(int(args.from_draft)) if args.from_draft is not None else None

    def make_seeds(n: int, offset: int = 0) -> list[dict]:
        if base_draft is not None:
            return build_mutation_seeds(dice, n, offset=offset)
        return build_idea_seeds(dice, n, args.theme)

    seeds = make_seeds(count)
    prompt = build_idea_user_prompt(seeds, count, args.theme, base_draft)
    items = _idea_call_and_parse(session, system_prompt, prompt, count)
    if len(items) > count:
        items = items[:count]

    if len(items) < count:
        missing = count - len(items)
        log(f"idea parse returned {len(items)}/{count}; retrying once for {missing} missing entries")
        retry_seeds = make_seeds(missing, offset=len(items))
        if not items:
            retry_prompt = prompt + (
                "\n\nIMPORTANT: Your previous response was not a valid JSON array. "
                f"Output ONLY raw JSON with exactly {count} objects, starting with '[' and ending with ']'."
            )
        else:
            retry_prompt = build_idea_user_prompt(retry_seeds, missing, args.theme, base_draft)
        extra = _idea_call_and_parse(session, system_prompt, retry_prompt, missing)
        if items:
            items.extend(extra[:missing])
        else:
            items = extra[:count]

    if not items:
        raise RuntimeError("failed to obtain valid idea JSON after retry")
    if len(items) < count:
        log(f"warning: only {len(items)}/{count} valid entries obtained after retry")

    if args.save:
        saved, saved_path = append_drafts(items)
        try:
            display_path = os.path.relpath(saved_path, SKILL_ROOT)
            if display_path.startswith(".."):
                display_path = saved_path
        except ValueError:
            display_path = saved_path
        print(f"drafts_saved: {len(saved)} (ids {saved[0]['id']}-{saved[-1]['id']}) -> {display_path}")
        for rec in saved:
            tags = ", ".join(rec["tags"])
            print(f"#{rec['id']} | {rec['title_zh']} | tags: {tags}")
            print(rec["prompt"])
            print()
    else:
        print(f"drafts_saved: 0 (--no-save, {len(items)} entries)")
        for i, rec in enumerate(items, 1):
            tags = ", ".join(rec["tags"])
            print(f"#- ({i}/{len(items)}) | {rec['title_zh']} | tags: {tags}")
            print(rec["prompt"])
            print()
