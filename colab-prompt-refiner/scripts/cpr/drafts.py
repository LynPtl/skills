"""Offline drafts JSONL storage, clipboard integration, and `draft` subcommand."""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import shutil
import subprocess
import sys
import time

from .config import die, get_drafts_dir, iso_now, log


def load_all_drafts() -> list[dict]:
    drafts_dir = get_drafts_dir()
    entries = []
    for path in sorted(glob.glob(os.path.join(drafts_dir, "*.jsonl"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception as e:
                        log(f"skip corrupt draft line {os.path.basename(path)}:{lineno}: {e}")
                        continue
                    if isinstance(obj, dict) and "id" in obj:
                        entries.append(obj)
        except Exception as e:
            log(f"cannot read drafts file {path}: {e}")
    entries.sort(key=lambda x: int(x.get("id", 0)))
    return entries


def find_draft(draft_id: int) -> dict:
    for e in load_all_drafts():
        if int(e.get("id", -1)) == draft_id:
            return e
    die(f"draft ID {draft_id} not found in {get_drafts_dir()}")


def next_draft_id() -> int:
    ids = []
    for e in load_all_drafts():
        try:
            ids.append(int(e.get("id")))
        except Exception:
            pass
    return (max(ids) + 1) if ids else 1


def append_drafts(items: list[dict]) -> tuple[list[dict], str]:
    drafts_dir = get_drafts_dir()
    os.makedirs(drafts_dir, exist_ok=True)
    today = datetime.date.today().isoformat()
    path = os.path.join(drafts_dir, f"{today}.jsonl")
    start_id = next_draft_id()
    saved = []
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for i, item in enumerate(items):
            rec = {
                "id": start_id + i,
                "title_zh": item["title_zh"],
                "tags": item["tags"],
                "prompt": item["prompt"],
                "created_at": iso_now(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            saved.append(rec)
    return saved, path


def _copy_windows_unicode(text: str) -> None:
    import ctypes

    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p

    data = (text + "\0").encode("utf-16-le")
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    if not handle:
        raise OSError("GlobalAlloc failed")
    ptr = kernel32.GlobalLock(handle)
    if not ptr:
        kernel32.GlobalFree(handle)
        raise OSError("GlobalLock failed")
    ctypes.memmove(ptr, data, len(data))
    kernel32.GlobalUnlock(handle)
    for _ in range(20):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        kernel32.GlobalFree(handle)
        raise OSError("OpenClipboard failed")
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            kernel32.GlobalFree(handle)
            raise OSError("SetClipboardData failed")
    finally:
        user32.CloseClipboard()


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    last_err = ""
    if sys.platform == "win32":
        try:
            _copy_windows_unicode(text)
            return True, "win32-clipboard"
        except Exception as e:
            last_err = f"win32 clipboard failed: {e}"
            try:
                res = subprocess.run(["clip"], input=text.encode("utf-8"), capture_output=True, timeout=15)
                if res.returncode == 0:
                    return True, "clip"
                last_err += f"; clip rc={res.returncode}"
            except Exception as e2:
                last_err += f"; clip failed: {e2}"
            return False, last_err
    candidates: list[list[str]] = []
    if sys.platform == "darwin":
        candidates = [["pbcopy"]]
    else:
        if shutil.which("wl-copy"):
            candidates.append(["wl-copy"])
        if shutil.which("xclip"):
            candidates.append(["xclip", "-selection", "clipboard"])
        if shutil.which("xsel"):
            candidates.append(["xsel", "--clipboard", "--input"])
    if not candidates:
        return False, "no clipboard command found (pbcopy/wl-copy/xclip/xsel)"
    for cmd in candidates:
        try:
            res = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, timeout=15)
            if res.returncode == 0:
                return True, cmd[0]
            last_err = f"{cmd[0]} rc={res.returncode}: {res.stderr.decode('utf-8', 'replace')[:200]}"
        except Exception as e:
            last_err = f"{cmd[0]} failed: {e}"
    return False, last_err


def cmd_draft(args: argparse.Namespace) -> None:
    action = args.draft_cmd
    if action == "list":
        entries = load_all_drafts()
        if not entries:
            print(f"(no drafts in {get_drafts_dir()})")
            return
        for rec in entries:
            tags = ", ".join(rec.get("tags") or [])
            print(f"#{rec.get('id')} | {rec.get('title_zh', '')} | tags: {tags} | {rec.get('created_at', '')}")
            print(rec.get("prompt", ""))
        return
    draft_id = int(args.draft_id)
    rec = find_draft(draft_id)
    prompt = rec.get("prompt", "")
    if action == "get":
        print(prompt)
    elif action == "copy":
        ok, info = copy_to_clipboard(prompt)
        if not ok:
            die(f"clipboard copy failed: {info}")
        print(f"COPIED #{draft_id} via {info}")
