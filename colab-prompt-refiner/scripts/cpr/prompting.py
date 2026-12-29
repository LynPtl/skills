"""Prompt post-processing, JSON idea extraction, local image prep, and dice/seed builders."""

from __future__ import annotations

import json
import os
import random
import re
import tempfile

from .config import (
    ASSETS_DIR,
    DICE_DIMS,
    IDEA_MUTATION_DIRECTIONS,
    MAX_IMAGE_EDGE,
    die,
    log,
    read_json,
)


def strip_thinking(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = re.sub(r"<\s*think\s*>.*?<\s*/\s*think\s*>", " ", text, flags=re.S | re.I)
    t = re.sub(r"<\s*/?\s*think\s*>", " ", t, flags=re.I)
    t = re.sub(r"<\|[^|>]*\|>", " ", t)
    return t.strip()


def _strip_outer_quotes(t: str) -> str:
    for _ in range(2):
        if len(t) >= 2 and t[0] == t[-1] and t[0] in ("'", '"'):
            t = t[1:-1].strip()
        if len(t) >= 2 and t[0] == "\u201c" and t[-1] == "\u201d":
            t = t[1:-1].strip()
    return t


def clean_prompt_output(text: str) -> str:
    t = strip_thinking(text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    t = _strip_outer_quotes(t)
    t = re.sub(r"^(?:(?:final\s+)?(?:english\s+)?prompt|answer)\s*:\s*", "", t, flags=re.I | re.M)
    t = _strip_outer_quotes(t.strip())
    t = re.sub(r"\s*\n+\s*", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def sanitize_json_controls(s: str) -> str:
    out = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
                out.append(ch)
            elif ch == "\\":
                esc = True
                out.append(ch)
            elif ch == '"':
                in_str = False
                out.append(ch)
            elif ch in "\n\r\t":
                out.append(" ")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def fix_trailing_commas(s: str) -> str:
    prev = None
    cur = s
    while cur != prev:
        prev = cur
        cur = re.sub(r",(\s*[\]}])", r"\1", cur)
    return cur


def normalize_idea_items(arr) -> list[dict]:
    out = []
    if not isinstance(arr, list):
        return out
    for x in arr:
        if not isinstance(x, dict):
            continue
        prompt = x.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        prompt = re.sub(r"\s*\n+\s*", " ", prompt.strip())
        prompt = strip_thinking(prompt)
        if not prompt:
            continue
        title = x.get("title_zh") or x.get("title") or ""
        title = str(title).strip().strip("\"'")
        if not title:
            title = prompt[:14]
        tags = x.get("tags") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in re.split(r"[,，;；]", tags) if t.strip()]
        if not isinstance(tags, list):
            tags = []
        tags = [str(t).strip() for t in tags if str(t).strip()][:5]
        out.append({"title_zh": title[:30], "tags": tags, "prompt": prompt})
    return out


def parse_idea_json(text: str) -> list[dict]:
    t = strip_thinking(text or "").strip()
    if not t:
        return []
    t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()

    candidates: list[str] = []
    start = t.find("[")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        candidates.append(t[start : i + 1])
                        break
        if not candidates:
            candidates.append(t[start:])
    if t.startswith("{"):
        candidates.append(t)
    if not candidates:
        candidates.append(t)

    for cand in candidates:
        tries = [
            cand,
            fix_trailing_commas(cand),
            sanitize_json_controls(fix_trailing_commas(cand)),
        ]
        for trial in tries:
            try:
                data = json.loads(trial)
            except Exception:
                continue
            if isinstance(data, dict):
                for key in ("ideas", "items", "results", "data"):
                    if isinstance(data.get(key), list):
                        items = normalize_idea_items(data[key])
                        if items:
                            return items
                if "title_zh" in data and "prompt" in data:
                    items = normalize_idea_items([data])
                    if items:
                        return items
            elif isinstance(data, list):
                items = normalize_idea_items(data)
                if items:
                    return items
    return []


def prepare_local_image(src: str) -> str:
    if not os.path.isfile(src):
        die(f"image not found: {src}")
    try:
        from PIL import Image
    except ImportError:
        log("Pillow not installed locally; uploading original image without compression")
        return src
    try:
        img = Image.open(src)
        img.load()
    except Exception as e:
        die(f"cannot open image {src}: {e}")
    if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    w, h = img.size
    long_edge = max(w, h)
    if long_edge > MAX_IMAGE_EDGE:
        scale = MAX_IMAGE_EDGE / float(long_edge)
        img = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.LANCZOS,
        )
    fd, tmp = tempfile.mkstemp(prefix="cpr_img_", suffix=".jpg")
    os.close(fd)
    img.save(tmp, "JPEG", quality=85, optimize=True)
    return tmp


def load_dice() -> dict:
    dice = read_json(os.path.join(ASSETS_DIR, "dice.json"))
    if not isinstance(dice, dict):
        die("assets/dice.json is missing or invalid JSON")
    for dim in DICE_DIMS:
        if not isinstance(dice.get(dim), list) or not dice[dim]:
            die(f"assets/dice.json missing non-empty dimension '{dim}'")
    return dice


def draw_random_seed(dice: dict) -> dict:
    return {dim: random.choice(dice[dim]) for dim in DICE_DIMS}


def build_remix_note(dice: dict) -> str:
    remix = draw_random_seed(dice)
    picks = {
        "setting": remix["setting"],
        "lighting": remix["lighting"],
        "texture_state": remix["texture_state"],
    }
    return (
        "Remix directive: keep ONLY the original composition and pose from the reference image; "
        "reimagine everything else as an original hybrid using these randomized variations: "
        + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in picks.items())
        + "."
    )


def build_idea_seeds(dice: dict, count: int, theme: str | None) -> list[dict]:
    seeds = []
    for _ in range(count):
        seed = draw_random_seed(dice)
        if theme:
            seed = {"theme": theme, **seed}
        seeds.append(seed)
    return seeds


def build_mutation_seeds(dice: dict, count: int, offset: int = 0) -> list[dict]:
    out = []
    for i in range(count):
        direction = IDEA_MUTATION_DIRECTIONS[(offset + i) % len(IDEA_MUTATION_DIRECTIONS)]
        extras = random.sample(DICE_DIMS, 2)
        twist = {k: random.choice(dice[k]) for k in extras}
        out.append({"direction": direction, "twist": twist})
    return out


def build_idea_user_prompt(
    seeds: list[dict],
    count: int,
    theme: str | None,
    from_draft: dict | None,
) -> str:
    lines = []
    if from_draft is not None:
        lines.append("Base prompt to mutate (keep the core subject recognizable):")
        lines.append(from_draft.get("prompt", ""))
        base_title = from_draft.get("title_zh")
        if base_title:
            lines.append(f"Base Chinese title (reference only): {base_title}")
        lines.append("")
        lines.append(
            f"Create exactly {count} variants. For variant i, apply seeds[i].direction "
            "(directions cycle if count > 5). Use seeds[i].twist as optional inspiration. "
            "Each variant must clearly differ from the base and from the other variants."
        )
    elif theme:
        lines.append(f"Mandatory theme for every entry: {theme}")
        lines.append(
            "Use the randomized seed combinations below as complementary inspiration; "
            "resolve clashes naturally."
        )
    else:
        lines.append(
            "Expand each randomized seed combination below into its own original prompt; "
            "resolve clashes naturally."
        )
    lines.append("")
    lines.append("Seeds (one output entry per seed, in the same order):")
    lines.append(json.dumps(seeds, ensure_ascii=False))
    lines.append("")
    lines.append(
        f"Return ONLY a valid JSON array of exactly {count} objects. Each object must have keys "
        '"title_zh" (<=15 Chinese characters), "tags" (3-5 short English strings), '
        '"prompt" (one cohesive English natural-language paragraph, 60-110 words). '
        "No markdown fences, no commentary, no trailing commas."
    )
    return "\n".join(lines)


def idea_params(count: int) -> dict:
    return {
        "temperature": 1.0,
        "top_p": 0.94,
        "min_p": 0.06,
        "presence_penalty": 0.5,
        "max_tokens": min(6000, max(1024, 750 * count)),
        "no_think": True,
    }
