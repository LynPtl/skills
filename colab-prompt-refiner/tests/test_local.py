#!/usr/bin/env python3
"""Pure-stdlib local unit tests for colab-prompt-refiner (no Colab GPU required)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import colab_vlm  # noqa: E402
import remote_bundle  # noqa: E402
from cpr import colab_io, config, drafts, prompting, session_cmds, tunnel  # noqa: E402


class TestPromptCleaningAndParsing(unittest.TestCase):
    def test_strip_thinking_and_special_tokens(self):
        raw = "<think>internal chain\nof thought</think>Hello <|im_end|> world </think> <think>"
        self.assertEqual(prompting.strip_thinking(raw), "Hello   world")

    def test_clean_prompt_output_variants(self):
        raw = (
            "<think>plan</think>\n"
            "```text\n"
            'Final English Prompt: "A cinematic low-angle shot,\n'
            'warm golden-hour rim light."\n'
            "```"
        )
        cleaned = prompting.clean_prompt_output(raw)
        self.assertEqual(cleaned, "A cinematic low-angle shot, warm golden-hour rim light.")

        curly = "\u201cAn intimate portrait in soft window light.\u201d"
        self.assertEqual(prompting.clean_prompt_output(curly), "An intimate portrait in soft window light.")

    def test_parse_idea_json_fences_trailing_commas_and_controls(self):
        raw = (
            "<think>brainstorming</think>\n"
            "Here are the ideas:\n"
            "```json\n"
            "[\n"
            "  {\n"
            '    "title_zh": "雨夜霓虹街角",\n'
            '    "tags": ["rain", "neon", "street",],\n'
            '    "prompt": "A low-angle candid shot\nunder rain-slicked neon signs.",\n'
            "  },\n"
            "  {\n"
            '    "title": "玻璃温室晨光",\n'
            '    "tags": "greenhouse, sunlight，film",\n'
            '    "prompt": "Medium close-up inside a sunlit overgrown greenhouse.",\n'
            "  },\n"
            "]\n"
            "```"
        )
        items = prompting.parse_idea_json(raw)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["title_zh"], "雨夜霓虹街角")
        self.assertEqual(items[0]["tags"], ["rain", "neon", "street"])
        self.assertNotIn("\n", items[0]["prompt"])
        self.assertEqual(items[1]["title_zh"], "玻璃温室晨光")
        self.assertEqual(items[1]["tags"], ["greenhouse", "sunlight", "film"])

    def test_parse_idea_json_wrapped_dict_and_single_object(self):
        wrapped = json.dumps({"ideas": [{"title_zh": "窗边侧影", "tags": ["window"], "prompt": "Soft window light."}]})
        items = prompting.parse_idea_json(wrapped)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title_zh"], "窗边侧影")

        single = json.dumps({"title_zh": "镜中剪影", "tags": ["mirror"], "prompt": "Mirror reflection portrait."})
        items2 = prompting.parse_idea_json(single)
        self.assertEqual(len(items2), 1)
        self.assertEqual(items2[0]["prompt"], "Mirror reflection portrait.")


class TestDraftsAndOverrides(unittest.TestCase):
    def test_drafts_crud_global_increment_and_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"COLAB_VLM_DRAFTS_DIR": td}):
                self.assertEqual(config.get_drafts_dir(), os.path.abspath(td))
                self.assertEqual(drafts.load_all_drafts(), [])
                self.assertEqual(drafts.next_draft_id(), 1)

                # Seed an older date file + a corrupt line to test cross-file global ID increment
                older = os.path.join(td, "2026-01-01.jsonl")
                with open(older, "w", encoding="utf-8") as f:
                    f.write(json.dumps({"id": 5, "title_zh": "旧草稿", "tags": ["old"], "prompt": "Old prompt."}) + "\n")
                    f.write("{corrupt json line\n")

                saved, saved_path = drafts.append_drafts(
                    [
                        {"title_zh": "新草稿一", "tags": ["a"], "prompt": "First new prompt."},
                        {"title_zh": "新草稿二", "tags": ["b"], "prompt": "Second new prompt."},
                    ]
                )
                self.assertTrue(os.path.isfile(saved_path))
                self.assertEqual([r["id"] for r in saved], [6, 7])
                self.assertEqual(drafts.next_draft_id(), 8)

                all_entries = drafts.load_all_drafts()
                self.assertEqual([e["id"] for e in all_entries], [5, 6, 7])
                self.assertEqual(drafts.find_draft(6)["prompt"], "First new prompt.")

                buf = io.StringIO()
                with redirect_stdout(buf):
                    drafts.cmd_draft(colab_vlm.build_parser().parse_args(["draft", "get", "7"]))
                self.assertEqual(buf.getvalue().strip(), "Second new prompt.")

    def test_runtime_dir_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"COLAB_VLM_RUNTIME_DIR": td}):
                self.assertEqual(config.get_runtime_dir(), os.path.abspath(td))
                self.assertEqual(config.get_state_path(), os.path.join(os.path.abspath(td), "state.json"))
                self.assertEqual(config.get_history_path(), os.path.join(os.path.abspath(td), "history.json"))
                self.assertEqual(config.get_webui_path(), os.path.join(os.path.abspath(td), "webui.json"))


class TestDiceRemixAndIdeaPrompts(unittest.TestCase):
    def test_remix_note_uses_subset_and_preserves_composition_directive(self):
        dice = prompting.load_dice()
        note = prompting.build_remix_note(dice)
        self.assertIn("keep ONLY the original composition and pose", note)
        self.assertIn("setting:", note)
        self.assertIn("lighting:", note)
        self.assertIn("texture state:", note)

    def test_from_draft_mutation_cycles_five_directions_and_builds_prompt(self):
        dice = prompting.load_dice()
        seeds = prompting.build_mutation_seeds(dice, 7, offset=0)
        self.assertEqual(len(seeds), 7)
        self.assertEqual(seeds[0]["direction"], config.IDEA_MUTATION_DIRECTIONS[0])
        self.assertEqual(seeds[5]["direction"], config.IDEA_MUTATION_DIRECTIONS[0])
        for s in seeds:
            self.assertEqual(len(s["twist"]), 2)

        base = {"id": 12, "title_zh": "原图", "prompt": "A woman standing on a rainy balcony at twilight."}
        user_prompt = prompting.build_idea_user_prompt(seeds[:2], 2, None, base)
        self.assertIn("Base prompt to mutate", user_prompt)
        self.assertIn(base["prompt"], user_prompt)
        self.assertIn("exactly 2 variants", user_prompt)

    def test_themed_idea_prompt(self):
        dice = prompting.load_dice()
        seeds = prompting.build_idea_seeds(dice, 3, "雨夜霓虹")
        self.assertEqual(len(seeds), 3)
        for s in seeds:
            self.assertEqual(s["theme"], "雨夜霓虹")
            for dim in config.DICE_DIMS:
                self.assertIn(dim, s)
        user_prompt = prompting.build_idea_user_prompt(seeds, 3, "雨夜霓虹", None)
        self.assertIn("Mandatory theme for every entry: 雨夜霓虹", user_prompt)


class TestHfTokenSecurity(unittest.TestCase):
    def test_resolve_hf_token_priority_and_formatting(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config.resolve_hf_token(), (None, None))
            self.assertEqual(config.format_hf_token_status(None), "unset (anonymous)")

        with mock.patch.dict(os.environ, {"HUGGING_FACE_HUB_TOKEN": "hf_fallback_secret"}, clear=True):
            tok, src = config.resolve_hf_token("HF_TOKEN")
            self.assertEqual((tok, src), ("hf_fallback_secret", "HUGGING_FACE_HUB_TOKEN"))
            status_str = config.format_hf_token_status(src)
            self.assertIn("HUGGING_FACE_HUB_TOKEN", status_str)
            self.assertNotIn("hf_fallback_secret", status_str)

        with mock.patch.dict(
            os.environ,
            {"HF_TOKEN": "hf_primary_secret", "HUGGING_FACE_HUB_TOKEN": "hf_fallback_secret"},
            clear=True,
        ):
            tok, src = config.resolve_hf_token("HF_TOKEN")
            self.assertEqual((tok, src), ("hf_primary_secret", "HF_TOKEN"))

        with mock.patch.dict(os.environ, {"CUSTOM_HF": "hf_custom_secret"}, clear=True):
            tok, src = config.resolve_hf_token("CUSTOM_HF")
            self.assertEqual((tok, src), ("hf_custom_secret", "CUSTOM_HF"))
            # Non-default env var should NOT fall back to HUGGING_FACE_HUB_TOKEN
            self.assertEqual(config.resolve_hf_token("MISSING_VAR"), (None, None))

    def test_upload_transient_secret_deletes_temp_file_even_on_error(self):
        secret = "hf_super_secret_token_987654321"
        seen_paths: list[str] = []

        def fake_upload_ok(session, local_path, remote_path):
            seen_paths.append(local_path)
            with open(local_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), secret)
            self.assertEqual(remote_path, config.REMOTE_HF_TOKEN_PATH)

        with mock.patch.object(colab_io, "upload_file", side_effect=fake_upload_ok):
            colab_io.upload_transient_secret("vlm", secret, config.REMOTE_HF_TOKEN_PATH)
        self.assertEqual(len(seen_paths), 1)
        self.assertFalse(os.path.exists(seen_paths[0]))

        seen_paths.clear()

        def fake_upload_fail(session, local_path, remote_path):
            seen_paths.append(local_path)
            raise RuntimeError("simulated upload failure")

        with mock.patch.object(colab_io, "upload_file", side_effect=fake_upload_fail):
            with self.assertRaises(RuntimeError):
                colab_io.upload_transient_secret("vlm", secret, config.REMOTE_HF_TOKEN_PATH)
        self.assertEqual(len(seen_paths), 1)
        self.assertFalse(os.path.exists(seen_paths[0]))

    def test_remote_consume_hf_token_file_and_redaction_on_failure(self):
        secret = "hf_remote_secret_abcdef123456"
        with tempfile.TemporaryDirectory() as td:
            tok_path = os.path.join(td, "cpr_hf_token")
            with open(tok_path, "w", encoding="utf-8") as f:
                f.write(secret + "\n")
            got = remote_bundle.consume_hf_token_file(tok_path)
            self.assertEqual(got, secret)
            self.assertFalse(os.path.exists(tok_path))

            # Verify cmd_up scrubs token file & redacts secret on failure
            tok_path2 = os.path.join(td, "cpr_hf_token_2")
            with open(tok_path2, "w", encoding="utf-8") as f:
                f.write(secret)
            cfg_path = os.path.join(td, "up_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "repo": "example/model",
                        "quant": "Q4_K_M",
                        "hf_token_file": tok_path2,
                        "hf_token_source": "HF_TOKEN",
                    },
                    f,
                )

            out_buf = io.StringIO()
            with mock.patch.object(remote_bundle, "CPR_DIR", td), \
                 mock.patch.object(remote_bundle, "ensure_hf", side_effect=RuntimeError(f"auth failed for {secret}")), \
                 redirect_stdout(out_buf):
                with self.assertRaises(SystemExit) as ctx:
                    remote_bundle.cmd_up(remote_bundle.build_parser().parse_args(["up", "--config", cfg_path]))
                self.assertEqual(ctx.exception.code, 1)

            self.assertFalse(os.path.exists(tok_path2))
            with open(os.path.join(td, "up_status.json"), "r", encoding="utf-8") as f:
                status_text = f.read()
            self.assertNotIn(secret, status_text)
            self.assertIn("<REDACTED>", status_text)
            self.assertNotIn(secret, out_buf.getvalue())

    def test_cmd_up_never_leaks_secret_to_config_state_or_logs(self):
        secret = "hf_local_up_secret_xyz999"
        uploaded_cfg_contents: list[str] = []

        def fake_upload_file(session, local_path, remote_path):
            if remote_path.endswith("up_config.json"):
                with open(local_path, "r", encoding="utf-8") as f:
                    uploaded_cfg_contents.append(f.read())

        fake_summary = {
            "gpu_name": "Tesla T4",
            "nvidia_smi": "Tesla T4, 15360 MiB, 6000 MiB, 550.0",
            "repo": config.MODEL_SPECS["t4"]["repo"],
            "quant": config.MODEL_SPECS["t4"]["quant"],
            "model_path": "/content/models/m.gguf",
            "model_files": ["/content/models/m.gguf"],
            "mmproj_path": "/content/models/mmproj.gguf",
            "vision": True,
            "hf_token_set": True,
            "llama_server_version": "1.2.0",
            "extra_flags": ["--reasoning-budget", "0"],
            "timings": {"total_s": 10.0},
            "offload_lines": [],
        }

        with tempfile.TemporaryDirectory() as rt_dir:
            with mock.patch.dict(
                os.environ,
                {"HF_TOKEN": secret, "COLAB_VLM_RUNTIME_DIR": rt_dir, "COLAB_VLM_SESSION": "vlm"},
                clear=False,
            ), \
                 mock.patch.object(session_cmds, "list_sessions", return_value=[{"name": "vlm", "id": "gpu-t4-1", "hardware": "T4"}]), \
                 mock.patch.object(session_cmds, "get_balance", return_value=100.0), \
                 mock.patch.object(session_cmds, "wait_ssh_ready"), \
                 mock.patch.object(session_cmds, "ssh_run", side_effect=[
                     subprocess.CompletedProcess(["colab"], 0, "Tesla T4\n", ""),
                     subprocess.CompletedProcess(
                         ["colab"], 0,
                         f"{config.MARK_START}\n{json.dumps({'stage': 'done', 'ok': True, 'summary': fake_summary, 'log_tail': []})}\n{config.MARK_END}\n",
                         "",
                     ),
                 ]), \
                 mock.patch.object(session_cmds, "upload_remote_bundle"), \
                 mock.patch.object(session_cmds, "upload_transient_secret") as mock_upload_secret, \
                 mock.patch.object(session_cmds, "upload_file", side_effect=fake_upload_file), \
                 mock.patch.object(session_cmds, "ssh_json", return_value={"ok": True, "pid": 123, "log": "/content/cpr/up.log"}), \
                 mock.patch("time.sleep"):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    session_cmds.cmd_up(colab_vlm.build_parser().parse_args(["up", "--gpu", "t4"]))

            mock_upload_secret.assert_called_once_with("vlm", secret, config.REMOTE_HF_TOKEN_PATH)
            self.assertEqual(len(uploaded_cfg_contents), 1)
            self.assertNotIn(secret, uploaded_cfg_contents[0])
            self.assertIn(config.REMOTE_HF_TOKEN_PATH, uploaded_cfg_contents[0])

            with open(os.path.join(rt_dir, "state.json"), "r", encoding="utf-8") as f:
                state_text = f.read()
            self.assertNotIn(secret, state_text)
            self.assertIn('"hf_token_set": true', state_text)
            self.assertNotIn(secret, out_buf.getvalue())
            self.assertNotIn(secret, err_buf.getvalue())
            self.assertIn("hf_token: set (from HF_TOKEN)", out_buf.getvalue())
            self.assertIn("hf_token: set (from HF_TOKEN)", err_buf.getvalue())


class TestRemoteBundleAndCLI(unittest.TestCase):
    def test_select_model_files_single_and_split(self):
        files = [
            "Model-Q4_K_M.gguf",
            "Model-Q8_0.gguf",
            "mmproj-Q8_0.gguf",
            "mmproj-BF16.gguf",
        ]
        parts, mm = remote_bundle.select_model_files(files, {}, "Q4_K_M", True)
        self.assertEqual(parts, ["Model-Q4_K_M.gguf"])
        self.assertEqual(mm, "mmproj-BF16.gguf")

        split_files = [
            "Big-IQ4_XS-00001-of-00002.gguf",
            "Big-IQ4_XS-00002-of-00002.gguf",
        ]
        parts2, mm2 = remote_bundle.select_model_files(split_files, {}, "IQ4_XS", False)
        self.assertEqual(parts2, split_files)
        self.assertIsNone(mm2)

    def test_cli_help_from_external_cwd(self):
        cwd = tempfile.gettempdir()
        main_script = os.path.join(SCRIPTS_DIR, "colab_vlm.py")
        remote_script = os.path.join(SCRIPTS_DIR, "remote_bundle.py")

        for sub in ([], ["up"], ["ask"], ["idea"], ["draft"], ["webui"], ["status"], ["down"]):
            res = subprocess.run(
                [sys.executable, main_script] + sub + ["--help"],
                cwd=cwd,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"failed for {sub}: {res.stderr}")

        res_remote = subprocess.run(
            [sys.executable, remote_script, "--help"],
            cwd=cwd,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_remote.returncode, 0, res_remote.stderr)

    def test_proxy_command_msys_bypasses_cmd_wrapper(self):
        with mock.patch.object(tunnel.os, "name", "nt"), mock.patch.object(
            tunnel, "resolve_colab_cmd", return_value=["cmd.exe", "/c", r"C:\Users\demo\bin\colab.cmd"]
        ):
            with mock.patch.object(tunnel, "_ssh_is_msys", return_value=True):
                self.assertEqual(
                    tunnel._proxy_command_string("vlm"),
                    "C:/Users/demo/bin/colab.cmd ssh --proxy-mode -s vlm",
                )
            with mock.patch.object(tunnel, "_ssh_is_msys", return_value=False):
                self.assertEqual(
                    tunnel._proxy_command_string("vlm"),
                    "cmd.exe /c C:/Users/demo/bin/colab.cmd ssh --proxy-mode -s vlm",
                )


if __name__ == "__main__":
    unittest.main()
