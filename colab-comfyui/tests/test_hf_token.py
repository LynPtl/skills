#!/usr/bin/env python3
"""Stdlib unit tests for secure HF_TOKEN forwarding, scrubbing, and fallback."""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import colab_session  # noqa: E402
import recipe  # noqa: E402
import run_comfy  # noqa: E402

SENTINEL_TOKEN = "unit-test-secret-token-value-987654321"


class TestColabSessionUploadManifest(unittest.TestCase):
    def _make_args(self, local_path: str, **overrides) -> argparse.Namespace:
        defaults = {
            "colab": "fake-colab",
            "session": "comfy",
            "local_path": local_path,
            "remote_path": "/content/manifest.json",
            "keep": False,
            "hf_token_env": None,
            "no_hf_token": False,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_forwards_hf_token_via_transient_copy_and_never_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local_manifest = os.path.join(td, "manifest.json")
            with open(local_manifest, "w", encoding="utf-8") as f:
                json.dump({"hf": [{"repo": "org/repo", "filename": "m.safetensors"}], "urls": []}, f)

            captured = {}

            def fake_run_colab(base_cmd, args, timeout=None):
                captured["base_cmd"] = base_cmd
                captured["args"] = list(args)
                uploaded_path = args[3]
                captured["uploaded_path"] = uploaded_path
                captured["uploaded_exists_during_call"] = os.path.exists(uploaded_path)
                with open(uploaded_path, "r", encoding="utf-8") as uf:
                    captured["uploaded_json"] = json.load(uf)
                # Ensure original local manifest was NOT mutated to contain the token
                with open(local_manifest, "r", encoding="utf-8") as lf:
                    captured["local_during_call"] = json.load(lf)
                return subprocess.CompletedProcess(base_cmd + args, 0, f"uploaded {SENTINEL_TOKEN}\n", "")

            buf_out = io.StringIO()
            buf_err = io.StringIO()
            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            env["HF_TOKEN"] = SENTINEL_TOKEN
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                colab_session, "run_colab", side_effect=fake_run_colab
            ), contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                colab_session.cmd_upload_manifest(self._make_args(local_manifest, keep=True))

            self.assertTrue(captured["uploaded_exists_during_call"])
            self.assertNotEqual(captured["uploaded_path"], local_manifest)
            self.assertEqual(captured["uploaded_json"].get("hf_token"), SENTINEL_TOKEN)
            self.assertNotIn("hf_token", captured["local_during_call"])
            # Transient temp file & directory must be removed after upload
            self.assertFalse(os.path.exists(captured["uploaded_path"]))
            self.assertFalse(os.path.exists(os.path.dirname(captured["uploaded_path"])))
            # Kept local manifest must still exist and stay free of hf_token
            self.assertTrue(os.path.exists(local_manifest))
            with open(local_manifest, "r", encoding="utf-8") as lf:
                self.assertNotIn("hf_token", json.load(lf))
            # Token must never appear in CLI args, stdout, or stderr
            self.assertNotIn(SENTINEL_TOKEN, " ".join(captured["args"]))
            self.assertNotIn(SENTINEL_TOKEN, buf_out.getvalue())
            self.assertNotIn(SENTINEL_TOKEN, buf_err.getvalue())
            self.assertIn("hf_token=set (HF_TOKEN)", buf_out.getvalue())
            self.assertIn("[REDACTED]", buf_out.getvalue())

    def test_fallback_to_hugging_face_hub_token_and_deletes_local_on_success(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local_manifest = os.path.join(td, "manifest.json")
            with open(local_manifest, "w", encoding="utf-8") as f:
                json.dump({"hf": [], "urls": []}, f)

            captured = {}

            def fake_run_colab(base_cmd, args, timeout=None):
                with open(args[3], "r", encoding="utf-8") as uf:
                    captured["uploaded_json"] = json.load(uf)
                captured["uploaded_path"] = args[3]
                return subprocess.CompletedProcess(base_cmd + args, 0, "ok\n", "")

            buf_out = io.StringIO()
            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            env["HUGGING_FACE_HUB_TOKEN"] = SENTINEL_TOKEN
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                colab_session, "run_colab", side_effect=fake_run_colab
            ), contextlib.redirect_stdout(buf_out):
                colab_session.cmd_upload_manifest(self._make_args(local_manifest, keep=False))

            self.assertEqual(captured["uploaded_json"].get("hf_token"), SENTINEL_TOKEN)
            self.assertFalse(os.path.exists(captured["uploaded_path"]))
            self.assertFalse(os.path.exists(local_manifest))
            self.assertIn("hf_token=set (HUGGING_FACE_HUB_TOKEN)", buf_out.getvalue())
            self.assertNotIn(SENTINEL_TOKEN, buf_out.getvalue())

    def test_anonymous_when_unset_and_no_hf_token_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in ("unset", "disabled"):
                local_manifest = os.path.join(td, f"manifest_{mode}.json")
                with open(local_manifest, "w", encoding="utf-8") as f:
                    json.dump({"hf": [{"repo": "org/repo", "filename": "m.bin"}], "urls": []}, f)

                captured = {}

                def fake_run_colab(base_cmd, args, timeout=None):
                    captured["uploaded_path"] = args[3]
                    with open(args[3], "r", encoding="utf-8") as uf:
                        captured["uploaded_json"] = json.load(uf)
                    return subprocess.CompletedProcess(base_cmd + args, 0, "", "")

                env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
                if mode == "disabled":
                    env["HF_TOKEN"] = SENTINEL_TOKEN
                buf_out = io.StringIO()
                with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                    colab_session, "run_colab", side_effect=fake_run_colab
                ), contextlib.redirect_stdout(buf_out):
                    colab_session.cmd_upload_manifest(
                        self._make_args(local_manifest, no_hf_token=(mode == "disabled"))
                    )

                self.assertEqual(captured["uploaded_path"], local_manifest)
                self.assertNotIn("hf_token", captured["uploaded_json"])
                self.assertIn("hf_token=unset", buf_out.getvalue())
                self.assertNotIn(SENTINEL_TOKEN, buf_out.getvalue())
                self.assertFalse(os.path.exists(local_manifest))

    def test_custom_hf_token_env_and_missing_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local_manifest = os.path.join(td, "manifest.json")
            with open(local_manifest, "w", encoding="utf-8") as f:
                json.dump({"hf": [], "urls": []}, f)

            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "CUSTOM_HF")}
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(RuntimeError):
                    colab_session.cmd_upload_manifest(
                        self._make_args(local_manifest, hf_token_env="CUSTOM_HF")
                    )

            env["CUSTOM_HF"] = SENTINEL_TOKEN
            captured = {}

            def fake_run_colab(base_cmd, args, timeout=None):
                with open(args[3], "r", encoding="utf-8") as uf:
                    captured["uploaded_json"] = json.load(uf)
                return subprocess.CompletedProcess(base_cmd + args, 0, "", "")

            buf_out = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                colab_session, "run_colab", side_effect=fake_run_colab
            ), contextlib.redirect_stdout(buf_out):
                colab_session.cmd_upload_manifest(
                    self._make_args(local_manifest, hf_token_env="CUSTOM_HF")
                )
            self.assertEqual(captured["uploaded_json"].get("hf_token"), SENTINEL_TOKEN)
            self.assertIn("hf_token=set (CUSTOM_HF)", buf_out.getvalue())
            self.assertNotIn(SENTINEL_TOKEN, buf_out.getvalue())

    def test_transient_copy_deleted_even_on_upload_failure_or_exception(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local_manifest = os.path.join(td, "manifest.json")
            with open(local_manifest, "w", encoding="utf-8") as f:
                json.dump({"hf": [], "urls": []}, f)

            seen_paths = []

            def failing_rc(base_cmd, args, timeout=None):
                seen_paths.append(args[3])
                return subprocess.CompletedProcess(base_cmd + args, 1, "", f"err {SENTINEL_TOKEN}\n")

            def raising_call(base_cmd, args, timeout=None):
                seen_paths.append(args[3])
                raise RuntimeError("network error")

            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            env["HF_TOKEN"] = SENTINEL_TOKEN

            buf_err = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                colab_session, "run_colab", side_effect=failing_rc
            ), contextlib.redirect_stderr(buf_err), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    colab_session.cmd_upload_manifest(self._make_args(local_manifest))
            self.assertEqual(cm.exception.code, 1)
            self.assertNotIn(SENTINEL_TOKEN, buf_err.getvalue())
            self.assertFalse(os.path.exists(seen_paths[-1]))
            self.assertFalse(os.path.exists(os.path.dirname(seen_paths[-1])))

            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                colab_session, "run_colab", side_effect=raising_call
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    colab_session.cmd_upload_manifest(self._make_args(local_manifest))
            self.assertFalse(os.path.exists(seen_paths[-1]))
            self.assertFalse(os.path.exists(os.path.dirname(seen_paths[-1])))


class TestRunComfyHfToken(unittest.TestCase):
    def test_load_manifest_scrubs_token_file_and_ignores_keep_when_secret_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = os.path.join(td, "manifest.json")
            with open(mpath, "w", encoding="utf-8") as f:
                json.dump({"hf": [{"repo": "a/b", "filename": "f.bin"}], "hf_token": SENTINEL_TOKEN}, f)

            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            with mock.patch.dict(os.environ, env, clear=True):
                manifest, token, src = run_comfy.load_manifest_and_token(mpath, keep_manifest=True)

            self.assertEqual(token, SENTINEL_TOKEN)
            self.assertEqual(src, "manifest")
            self.assertNotIn("hf_token", manifest)
            # Even with keep_manifest=True, a manifest that carried hf_token MUST be deleted
            self.assertFalse(os.path.exists(mpath))

    def test_load_manifest_keeps_when_no_secret_and_deletes_on_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean = os.path.join(td, "clean.json")
            with open(clean, "w", encoding="utf-8") as f:
                json.dump({"hf": [], "urls": []}, f)
            broken = os.path.join(td, "broken.json")
            with open(broken, "w", encoding="utf-8") as f:
                f.write("{invalid-json")

            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            with mock.patch.dict(os.environ, env, clear=True):
                manifest, token, src = run_comfy.load_manifest_and_token(clean, keep_manifest=True)
                self.assertEqual(manifest, {"hf": [], "urls": []})
                self.assertIsNone(token)
                self.assertIsNone(src)
                self.assertTrue(os.path.exists(clean))

                with self.assertRaises(json.JSONDecodeError):
                    run_comfy.load_manifest_and_token(broken, keep_manifest=True)
                self.assertFalse(os.path.exists(broken))

    def test_load_manifest_supports_token_file_and_env_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tpath = os.path.join(td, "hf.token")
            with open(tpath, "w", encoding="utf-8") as f:
                f.write(f"  {SENTINEL_TOKEN}\n")

            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            with mock.patch.dict(os.environ, env, clear=True):
                _, tok, src = run_comfy.load_manifest_and_token(None, hf_token_file=tpath)
            self.assertEqual(tok, SENTINEL_TOKEN)
            self.assertEqual(src, "token-file")
            self.assertFalse(os.path.exists(tpath))

            env["HF_TOKEN"] = SENTINEL_TOKEN
            with mock.patch.dict(os.environ, env, clear=True):
                _, tok2, src2 = run_comfy.load_manifest_and_token(None)
            self.assertEqual(tok2, SENTINEL_TOKEN)
            self.assertEqual(src2, "env:HF_TOKEN")

    def test_download_hf_passes_token_or_anonymous_and_redacts_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            calls = []

            def fake_hf_hub_download(**kwargs):
                calls.append(dict(kwargs))
                dst = os.path.join(kwargs["local_dir"], kwargs["filename"])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(b"x" * 16)
                return dst

            fake_mod = types.ModuleType("huggingface_hub")
            fake_mod.hf_hub_download = fake_hf_hub_download

            item1 = {"repo": "org/gated", "filename": "a.safetensors", "min_bytes": 1}
            item2 = {"repo": "org/open", "filename": "b.safetensors", "min_bytes": 1}
            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}

            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_mod}), mock.patch.dict(
                os.environ, env, clear=True
            ), contextlib.redirect_stdout(io.StringIO()) as out:
                run_comfy.download_hf(item1, td, 0.0, hf_token=SENTINEL_TOKEN)
                run_comfy.download_hf(item2, td, 0.0, hf_token=None)

            self.assertEqual(calls[0].get("token"), SENTINEL_TOKEN)
            self.assertNotIn("token", calls[1])
            self.assertNotIn(SENTINEL_TOKEN, out.getvalue())

            # Error redaction test
            def exploding_download(**kwargs):
                raise RuntimeError(f"auth failed for bearer {SENTINEL_TOKEN}")

            fake_mod.hf_hub_download = exploding_download
            item3 = {"repo": "org/gated", "filename": "c.safetensors", "min_bytes": 1}
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_mod}), mock.patch.dict(
                os.environ, env, clear=True
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError) as cm:
                    run_comfy.download_hf(item3, td, 0.0, hf_token=SENTINEL_TOKEN)
            self.assertNotIn(SENTINEL_TOKEN, str(cm.exception))
            self.assertIn("[REDACTED]", str(cm.exception))

    def test_main_scrubs_manifest_before_clone_and_env_before_comfy_start(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = os.path.join(td, "manifest.json")
            wf_path = os.path.join(td, "wf.json")
            comfy_dir = os.path.join(td, "ComfyUI")
            with open(mpath, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "hf": [{"repo": "org/model", "filename": "m.safetensors", "min_bytes": 1}],
                        "urls": [],
                        "hf_token": SENTINEL_TOKEN,
                    },
                    f,
                )
            with open(wf_path, "w", encoding="utf-8") as f:
                json.dump({}, f)

            observed = {}

            def fake_clone(cdir, t0):
                observed["manifest_exists_at_clone"] = os.path.exists(mpath)
                os.makedirs(os.path.join(cdir, "models"), exist_ok=True)

            def fake_hf_hub_download(**kwargs):
                observed["env_during_download"] = os.environ.get("HF_TOKEN")
                observed["kwarg_token"] = kwargs.get("token")
                dst = os.path.join(kwargs["local_dir"], kwargs["filename"])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(b"0" * 16)
                return dst

            def fake_comfy_running(cdir, clog, port, t0):
                observed["env_at_comfy_start"] = os.environ.get("HF_TOKEN")

            def fake_submit(wf, idx, total_n, port, client_id, t0):
                return ["out.png"]

            fake_mod = types.ModuleType("huggingface_hub")
            fake_mod.hf_hub_download = fake_hf_hub_download

            argv = [
                "run_comfy.py",
                "--manifest",
                mpath,
                "--workflow",
                wf_path,
                "--comfy-dir",
                comfy_dir,
                "--skip-deps",
            ]
            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            buf_out = io.StringIO()
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_mod}), mock.patch.dict(
                os.environ, env, clear=True
            ), mock.patch.object(sys, "argv", argv), mock.patch.object(
                run_comfy, "ensure_comfy_cloned", side_effect=fake_clone
            ), mock.patch.object(
                run_comfy, "ensure_comfy_running", side_effect=fake_comfy_running
            ), mock.patch.object(
                run_comfy, "submit_and_wait", side_effect=fake_submit
            ), contextlib.redirect_stdout(buf_out):
                run_comfy.main()

            self.assertFalse(observed["manifest_exists_at_clone"])
            self.assertEqual(observed["env_during_download"], SENTINEL_TOKEN)
            self.assertEqual(observed["kwarg_token"], SENTINEL_TOKEN)
            self.assertIsNone(observed["env_at_comfy_start"])
            self.assertIsNone(os.environ.get("HF_TOKEN"))
            self.assertIn("HF_AUTH hf_token=set (manifest)", buf_out.getvalue())
            self.assertNotIn(SENTINEL_TOKEN, buf_out.getvalue())

    def test_main_deletes_manifest_even_if_clone_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = os.path.join(td, "manifest.json")
            with open(mpath, "w", encoding="utf-8") as f:
                json.dump({"hf": [], "urls": [], "hf_token": SENTINEL_TOKEN}, f)

            argv = ["run_comfy.py", "--manifest", mpath, "--comfy-dir", os.path.join(td, "ComfyUI")]
            env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                sys, "argv", argv
            ), mock.patch.object(run_comfy, "ensure_comfy_cloned", side_effect=RuntimeError("clone failed")):
                with self.assertRaises(RuntimeError):
                    run_comfy.main()
            self.assertFalse(os.path.exists(mpath))


class TestRecipeNoTokenPersistence(unittest.TestCase):
    def test_save_and_build_never_persist_hf_token(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            recipes_dir = os.path.join(td, "recipes")
            outputs_dir = os.path.join(td, "outputs")
            run_dir = os.path.join(td, "run")
            src_wf = os.path.join(td, "wf.json")
            src_sources = os.path.join(td, "sources_in.json")
            with open(src_wf, "w", encoding="utf-8") as f:
                json.dump({"1": {"class_type": "KSampler", "inputs": {"seed": 1}}}, f)
            with open(src_sources, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "hf": [{"repo": "org/model", "filename": "m.safetensors"}],
                        "civitai": [],
                        "hf_token": SENTINEL_TOKEN,
                        "urls": [{"url": "https://signed.example/x"}],
                    },
                    f,
                )

            save_args = argparse.Namespace(
                recipes_dir=recipes_dir,
                outputs_dir=outputs_dir,
                name="flux-demo",
                source=src_wf,
                sources=src_sources,
                hf=[],
                civitai=[],
                preview=None,
                tag=[],
                note="demo",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                recipe.cmd_save(save_args)

            with open(os.path.join(recipes_dir, "flux-demo", "sources.json"), encoding="utf-8") as sf:
                saved_src = json.load(sf)
            self.assertNotIn("hf_token", saved_src)
            self.assertNotIn("urls", saved_src)

            build_args = argparse.Namespace(
                recipes_dir=recipes_dir,
                outputs_dir=outputs_dir,
                name="flux-demo",
                out_dir=run_dir,
                count=1,
                seed_list=None,
                keep_seed=True,
                prefix=None,
                seed_node=None,
                prefix_node=None,
                sweep=[],
                set=[],
                set_file=[],
                resolve_civitai=False,
                host="civitai.red",
                cookie_stdin=False,
                cookie_json_stdin=False,
                api_key_env=None,
            )
            env = dict(os.environ)
            env["HF_TOKEN"] = SENTINEL_TOKEN
            with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()):
                recipe.cmd_build(build_args)

            with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as mf:
                built_manifest = json.load(mf)
            self.assertNotIn("hf_token", built_manifest)


if __name__ == "__main__":
    unittest.main()
