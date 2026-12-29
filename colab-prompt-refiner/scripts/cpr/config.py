"""Shared configuration, constants, path resolution, and small local helpers."""

from __future__ import annotations

import datetime
import json
import os
import re
import sys

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
ASSETS_DIR = os.path.join(SKILL_ROOT, "assets")
LOCAL_REMOTE_BUNDLE_PATH = os.path.join(SCRIPTS_DIR, "remote_bundle.py")

DEFAULT_SESSION = "vlm"
DEFAULT_PORT = 9931
DEFAULT_WEBUI_PORT = 9931
DEFAULT_IDLE_TIMEOUT = 1500          # 25 minutes
DEFAULT_WATCHDOG_INTERVAL = 60       # seconds
DEFAULT_HEALTH_TIMEOUT = 900         # seconds to wait for llama-server /health
DEFAULT_UP_TIMEOUT = 2400            # seconds for whole remote bootstrap
DEFAULT_NEW_TIMEOUT = 90             # seconds per `colab new` attempt
DEFAULT_MAX_HISTORY_MESSAGES = 12    # 6 turns; first turn always preserved
MAX_IMAGE_EDGE = 1536

REMOTE_DIR = "/content/cpr"
REMOTE_BUNDLE_PATH = REMOTE_DIR + "/remote_bundle.py"
REMOTE_HF_TOKEN_PATH = "/tmp/cpr_hf_token"
MARK_START = "<<<CPR_JSON_START>>>"
MARK_END = "<<<CPR_JSON_END>>>"

MODEL_SPECS = {
    # gpu tier -> HF repo + quant keyword; filenames are resolved dynamically via list_repo_files()
    "l4": {"repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF", "quant": "Q4_K_M"},
    "a100": {"repo": "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF", "quant": "IQ4_XS"},
    "t4": {"repo": "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive", "quant": "Q4_K_M"},
}

DICE_DIMS = ["framing", "setting", "lighting", "texture_state", "action_mood", "medium"]

IDEA_MUTATION_DIRECTIONS = [
    "换机位 (change camera framing / angle / lens perspective while keeping the subject)",
    "换材质服饰 (change wardrobe, fabric, materials and surface textures)",
    "拉高情绪张力 (heighten emotional tension, gaze and body language)",
    "改环境光影 (change environment, time of day and lighting design)",
    "转视频运镜 (turn into a cinematic video-still with a dynamic camera move)",
]

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def get_session_name() -> str:
    return (os.environ.get("COLAB_VLM_SESSION") or "").strip() or DEFAULT_SESSION


def get_drafts_dir() -> str:
    override = (os.environ.get("COLAB_VLM_DRAFTS_DIR") or "").strip()
    return os.path.abspath(override) if override else os.path.join(SKILL_ROOT, "drafts")


def get_runtime_dir() -> str:
    override = (os.environ.get("COLAB_VLM_RUNTIME_DIR") or "").strip()
    return os.path.abspath(override) if override else os.path.join(SKILL_ROOT, ".runtime")


def get_state_path() -> str:
    return os.path.join(get_runtime_dir(), "state.json")


def get_history_path() -> str:
    return os.path.join(get_runtime_dir(), "history.json")


def get_webui_path() -> str:
    return os.path.join(get_runtime_dir(), "webui.json")


def get_webui_log_path() -> str:
    return os.path.join(get_runtime_dir(), "webui.log")


def resolve_hf_token(env_name: str = "HF_TOKEN") -> tuple[str | None, str | None]:
    """Return (token_value, source_env_name) without ever logging the secret."""
    primary = (env_name or "HF_TOKEN").strip()
    val = (os.environ.get(primary) or "").strip()
    if val:
        return val, primary
    if primary == "HF_TOKEN":
        fallback = (os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        if fallback:
            return fallback, "HUGGING_FACE_HUB_TOKEN"
    return None, None


def format_hf_token_status(source_env: str | None) -> str:
    return f"set (from {source_env})" if source_env else "unset (anonymous)"


def log(msg: str) -> None:
    print(f"[colab_vlm] {msg}", file=sys.stderr, flush=True)


def die(msg: str, code: int = 2) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def iso_now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path: str, obj) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))


def tail_text(text: str, n: int = 400) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else "..." + text[-n:]
