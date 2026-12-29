#!/usr/bin/env python3
"""colab-prompt-refiner CLI: headless llama-server VLM on Google Colab via Colab CLI.

Subcommands:
  up     [--gpu l4|t4|a100] [--no-vision] [--hf-token-env NAME]
  ask    [--image PATH] [--reset] [--remix] "<instruction>"
  idea   [--count N] [--theme TEXT] [--from-draft ID] [--save|--no-save]
  draft  list | get <ID> | copy <ID>
  webui  [--port N] [--open] | --stop (alias: webui stop)
  status
  down

stdout carries only pure results (prompt wrapped in <<<PROMPT_START>>>/<<<PROMPT_END>>>
or human-readable summaries); all progress and diagnostics go to stderr.
Everything is resolved relative to the skill root (parent of this script's dir).
"""

from __future__ import annotations

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from cpr.config import die  # noqa: E402
from cpr.drafts import cmd_draft  # noqa: E402
from cpr.infer_cmds import cmd_ask, cmd_idea  # noqa: E402
from cpr.session_cmds import cmd_down, cmd_status, cmd_up  # noqa: E402
from cpr.tunnel import cmd_webui  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="colab_vlm.py",
        description=(
            "Headless llama-server VLM on Google Colab for ComfyUI prompt "
            "reverse-engineering, refinement, and brainstorming."
        ),
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("up", help="Start a Colab GPU session and bootstrap llama-server + watchdog")
    p_up.add_argument(
        "--gpu",
        default="l4",
        choices=["l4", "t4", "a100"],
        help="Requested GPU tier (default: l4, falls back to t4 on failure)",
    )
    p_up.add_argument("--no-vision", action="store_true", help="Skip mmproj (text-only, smaller/faster bootstrap)")
    p_up.add_argument(
        "--hf-token-env",
        default="HF_TOKEN",
        metavar="NAME",
        help="Local env var holding Hugging Face token (default: HF_TOKEN; falls back to HUGGING_FACE_HUB_TOKEN)",
    )
    p_up.set_defaults(func=cmd_up)

    p_ask = sub.add_parser("ask", help="Reverse-engineer an image or refine the prompt with Chinese instructions")
    p_ask.add_argument("--image", help="Reference image path (compressed locally to JPEG and uploaded)")
    p_ask.add_argument("--reset", action="store_true", help="Clear multi-turn history before this request")
    p_ask.add_argument(
        "--remix",
        action="store_true",
        help="Inject randomized dice slots for an original remix while keeping composition/pose",
    )
    p_ask.add_argument("instruction", nargs="*", help="Instruction text (Chinese or English)")
    p_ask.set_defaults(func=cmd_ask)

    p_idea = sub.add_parser("idea", help="Batch brainstorm prompts with randomized local seeds; saves to drafts/ by default")
    p_idea.add_argument("--count", type=int, default=8, help="Number of prompts to generate (default: 8)")
    p_idea.add_argument("--theme", help="Lock a theme for every generated entry")
    p_idea.add_argument("--from-draft", type=int, dest="from_draft", help="Mutate an existing draft ID in 5 directions")
    p_idea.add_argument(
        "--save",
        dest="save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append results to drafts/YYYY-MM-DD.jsonl (default: on)",
    )
    p_idea.set_defaults(func=cmd_idea)

    p_draft = sub.add_parser("draft", help="Offline drafts pool: list, get <ID>, copy <ID>")
    draft_sub = p_draft.add_subparsers(dest="draft_cmd", required=True)
    p_dl = draft_sub.add_parser("list", help="List all saved drafts")
    p_dl.set_defaults(func=cmd_draft)
    p_dg = draft_sub.add_parser("get", help="Print the English prompt for a draft ID")
    p_dg.add_argument("draft_id", help="Draft ID")
    p_dg.set_defaults(func=cmd_draft)
    p_dc = draft_sub.add_parser("copy", help="Copy a draft's prompt to the system clipboard")
    p_dc.add_argument("draft_id", help="Draft ID")
    p_dc.set_defaults(func=cmd_draft)

    p_webui = sub.add_parser(
        "webui",
        help="Start a local 127.0.0.1 SSH tunnel to the remote llama-server WebUI (or --stop it)",
    )
    p_webui.add_argument("action", nargs="?", choices=["stop"], help="Use `webui stop` (alias of `webui --stop`)")
    p_webui.add_argument(
        "--port",
        type=int,
        default=None,
        help="Local port to bind on 127.0.0.1 (default: 9931, or a free port if 9931 is busy)",
    )
    p_webui.add_argument("--open", action="store_true", help="Open the WebUI URL in the local default browser")
    p_webui.add_argument("--stop", action="store_true", help="Stop the local webui tunnel and release its port")
    p_webui.set_defaults(func=cmd_webui)

    p_status = sub.add_parser("status", help="Show local state, Colab session status, GPU/repo, and remote /health")
    p_status.set_defaults(func=cmd_status)

    p_down = sub.add_parser("down", help="Delete remote temp files, stop the Colab session, clear .runtime/ (keeps drafts/)")
    p_down.set_defaults(func=cmd_down)

    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        die("interrupted", 130)
    except FileNotFoundError as e:
        die(str(e), 2)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
