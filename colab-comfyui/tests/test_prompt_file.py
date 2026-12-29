#!/usr/bin/env python3
"""Stdlib unit tests for recipe.py --prompt-file / --prompt-from-draft injection."""

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import recipe  # noqa: E402

SECRET_PROMPT = "UNIQUE_SENTINEL_PRIVATE_PROMPT_TEXT_847291"


def _write_workflow(path: str, two_clip_nodes: bool = True) -> None:
    wf = {
        "3": {"class_type": "KSampler", "inputs": {"seed": 123}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": "old positive"}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "demo"}},
    }
    if two_clip_nodes:
        wf["7"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "old negative"}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(wf, f)


def _save_args(recipes_dir: str, outputs_dir: str, src_wf: str, prompt_target: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        recipes_dir=recipes_dir,
        outputs_dir=outputs_dir,
        name="demo-recipe",
        source=src_wf,
        sources=None,
        hf=[],
        civitai=[],
        preview=None,
        tag=[],
        prompt_target=prompt_target,
        note="demo",
    )


def _build_args(recipes_dir: str, outputs_dir: str, out_dir: str, **overrides) -> argparse.Namespace:
    defaults = {
        "recipes_dir": recipes_dir,
        "outputs_dir": outputs_dir,
        "name": "demo-recipe",
        "out_dir": out_dir,
        "count": 1,
        "seed_list": "42",
        "keep_seed": False,
        "prefix": None,
        "seed_node": None,
        "prefix_node": None,
        "sweep": [],
        "set": [],
        "set_file": [],
        "prompt_file": None,
        "prompt_from_draft": None,
        "prompt_target": None,
        "drafts_dir": None,
        "resolve_civitai": False,
        "host": "civitai.red",
        "cookie_stdin": False,
        "cookie_json_stdin": False,
        "api_key_env": None,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestRecipePromptFile(unittest.TestCase):
    def test_save_and_build_prompt_file_never_echoes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = os.path.join(td, "recipes")
            odir = os.path.join(td, "outputs")
            batch_dir = os.path.join(td, "batch")
            src_wf = os.path.join(td, "wf.json")
            prompt_txt = os.path.join(td, "prompt.txt")
            _write_workflow(src_wf, two_clip_nodes=True)
            with open(prompt_txt, "w", encoding="utf-8") as f:
                f.write(SECRET_PROMPT)

            with contextlib.redirect_stdout(io.StringIO()):
                recipe.cmd_save(_save_args(rdir, odir, src_wf, prompt_target="8.text"))

            with open(os.path.join(rdir, "demo-recipe", "sources.json"), "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["prompt_target"], "8.text")

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                recipe.cmd_build(_build_args(rdir, odir, batch_dir, prompt_file=prompt_txt))

            self.assertNotIn(SECRET_PROMPT, out_buf.getvalue())
            self.assertNotIn(SECRET_PROMPT, err_buf.getvalue())
            self.assertIn("PROMPT_INJECTED target=8.text source=file (prompt.txt)", out_buf.getvalue())
            with open(os.path.join(batch_dir, "wf_01.json"), "r", encoding="utf-8") as f:
                wf_out = json.load(f)
            self.assertEqual(wf_out["8"]["inputs"]["text"], SECRET_PROMPT)
            self.assertEqual(wf_out["7"]["inputs"]["text"], "old negative")

    def test_build_prompt_from_draft_never_echoes_and_cleans_temp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = os.path.join(td, "recipes")
            odir = os.path.join(td, "outputs")
            batch_dir = os.path.join(td, "batch")
            drafts_dir = os.path.join(td, "drafts")
            os.makedirs(drafts_dir, exist_ok=True)
            src_wf = os.path.join(td, "wf.json")
            _write_workflow(src_wf, two_clip_nodes=True)
            with open(os.path.join(drafts_dir, "2026-12-29.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": 12, "title_zh": "test", "prompt": SECRET_PROMPT}) + "\n")

            with contextlib.redirect_stdout(io.StringIO()):
                recipe.cmd_save(_save_args(rdir, odir, src_wf, prompt_target="8.text"))

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                recipe.cmd_build(
                    _build_args(rdir, odir, batch_dir, prompt_from_draft=12, drafts_dir=drafts_dir)
                )

            self.assertNotIn(SECRET_PROMPT, out_buf.getvalue())
            self.assertNotIn(SECRET_PROMPT, err_buf.getvalue())
            self.assertIn("source=draft#12", out_buf.getvalue())
            with open(os.path.join(batch_dir, "wf_01.json"), "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["8"]["inputs"]["text"], SECRET_PROMPT)

    def test_single_clip_autodetect_and_error_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = os.path.join(td, "recipes")
            odir = os.path.join(td, "outputs")
            batch_dir = os.path.join(td, "batch")
            prompt_txt = os.path.join(td, "prompt.txt")
            with open(prompt_txt, "w", encoding="utf-8") as f:
                f.write(SECRET_PROMPT)

            # Single CLIPTextEncode auto-detects without prompt_target
            src_single = os.path.join(td, "wf_single.json")
            _write_workflow(src_single, two_clip_nodes=False)
            with contextlib.redirect_stdout(io.StringIO()):
                recipe.cmd_save(_save_args(rdir, odir, src_single))
            with contextlib.redirect_stdout(io.StringIO()):
                recipe.cmd_build(_build_args(rdir, odir, batch_dir, prompt_file=prompt_txt))
            with open(os.path.join(batch_dir, "wf_01.json"), "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["8"]["inputs"]["text"], SECRET_PROMPT)

            # Ambiguous two CLIPTextEncode without prompt_target must fail cleanly
            src_two = os.path.join(td, "wf_two.json")
            _write_workflow(src_two, two_clip_nodes=True)
            with contextlib.redirect_stdout(io.StringIO()):
                recipe.cmd_save(_save_args(rdir, odir, src_two))
            with self.assertRaises(RuntimeError):
                recipe.cmd_build(_build_args(rdir, odir, batch_dir, prompt_file=prompt_txt))

            # Explicit --prompt-target overrides ambiguity
            with contextlib.redirect_stdout(io.StringIO()):
                recipe.cmd_build(
                    _build_args(rdir, odir, batch_dir, prompt_file=prompt_txt, prompt_target="8.text")
                )

            # Mutually exclusive flags fail cleanly
            with self.assertRaises(RuntimeError):
                recipe.cmd_build(
                    _build_args(rdir, odir, batch_dir, prompt_file=prompt_txt, prompt_from_draft=1)
                )


if __name__ == "__main__":
    unittest.main()
