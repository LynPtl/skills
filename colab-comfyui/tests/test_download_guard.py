#!/usr/bin/env python3
"""Stdlib unit tests for colab_session stop-before-download guardrails."""

import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import colab_session  # noqa: E402


class _FakePopen:
    def __init__(self, lines: list[str], rc: int = 0) -> None:
        self.stdout = io.StringIO("".join(lines))
        self._rc = rc

    def wait(self) -> int:
        return self._rc


class TestDownloadGuard(unittest.TestCase):
    def test_attach_records_pending_downloads_and_warns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = os.path.join(td, "sessions.json")
            out_lines = [
                "=== DONE ===\n",
                "ALL_JOBS_DONE count=2 total=10.0s\n",
                "FILE: img_01.png\n",
                "FILE: sub/img_02.png\n",
                "FILE: img_01.png\n",  # duplicate
                "FILE: ../escape.png\n",  # unsafe, must be ignored
            ]
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            with mock.patch.object(subprocess, "Popen", return_value=_FakePopen(out_lines, rc=0)), contextlib.redirect_stderr(buf_err):
                colab_session.run_attach_ssh(
                    base=["colab"],
                    session="comfy",
                    remote=["bash", "/content/watch_gen.sh"],
                    out_stream=buf_out,
                    state_file=state_file,
                )

            st = colab_session.load_state(state_file)
            self.assertEqual(st["sessions"]["comfy"]["pending_downloads"], ["img_01.png", "sub/img_02.png"])
            self.assertIn("DOWNLOAD_REQUIRED: 2 file(s) pending download on [comfy]", buf_err.getvalue())

    def test_stop_refuses_while_pending_unless_force_or_downloaded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = os.path.join(td, "sessions.json")
            out_dir = os.path.join(td, "out")
            colab_session.save_state(
                state_file,
                {
                    "sessions": {
                        "comfy": {
                            "started_at": 1000.0,
                            "start_balance": 100.0,
                            "pending_downloads": ["img_01.png", "sub/img_02.png"],
                        }
                    }
                },
            )
            calls: list[list[str]] = []

            def fake_run_colab(base, args, timeout=None):
                calls.append(list(args))
                if args == ["sessions"]:
                    return subprocess.CompletedProcess(base + args, 0, "[comfy] id1 | Hardware: T4\n", "")
                if args == ["usage"]:
                    return subprocess.CompletedProcess(
                        base + args, 0, "Current balance: 99.50 compute units\nUsage rate: 1.32/hr\n", ""
                    )
                if args[0] == "download":
                    local_path = args[4]
                    if local_path.endswith("img_02.png"):
                        return subprocess.CompletedProcess(base + args, 1, "", "network error\n")
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    with open(local_path, "wb") as f:
                        f.write(b"pngbytes")
                    return subprocess.CompletedProcess(base + args, 0, "ok\n", "")
                return subprocess.CompletedProcess(base + args, 0, "", "")

            # Status shows pending downloads
            buf_status = io.StringIO()
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), contextlib.redirect_stdout(buf_status):
                colab_session.cmd_status(
                    argparse.Namespace(colab="colab", state_file=state_file, session="comfy")
                )
            self.assertIn("pending downloads: 2 (img_01.png, sub/img_02.png)", buf_status.getvalue())

            # Stop without --force MUST refuse before calling colab stop
            calls.clear()
            buf_err = io.StringIO()
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), contextlib.redirect_stderr(buf_err):
                with self.assertRaises(SystemExit) as ctx:
                    colab_session.cmd_stop(
                        argparse.Namespace(colab="colab", state_file=state_file, session="comfy", all=False, force=False)
                    )
            self.assertEqual(ctx.exception.code, 2)
            self.assertFalse(any(c[0] == "stop" for c in calls))
            self.assertIn("REFUSED: session [comfy] has 2 unverified output file(s)", buf_err.getvalue())

            # Stop --all without --force MUST also refuse before calling colab stop
            calls.clear()
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx_all:
                    colab_session.cmd_stop(
                        argparse.Namespace(colab="colab", state_file=state_file, session="comfy", all=True, force=False)
                    )
            self.assertEqual(ctx_all.exception.code, 2)
            self.assertFalse(any(c[0] == "stop" for c in calls))

            # Partial download failure clears only the verified file
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), contextlib.redirect_stdout(
                io.StringIO()
            ), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    colab_session.cmd_download(
                        argparse.Namespace(
                            colab="colab",
                            state_file=state_file,
                            session="comfy",
                            output_dir=out_dir,
                            file=[],
                            remote_output_dir="/content/ComfyUI/output",
                            keep_pending=False,
                        )
                    )
            st_mid = colab_session.load_state(state_file)
            self.assertEqual(st_mid["sessions"]["comfy"]["pending_downloads"], ["sub/img_02.png"])

            # Now stop --force succeeds with a warning
            calls.clear()
            buf_force_err = io.StringIO()
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), contextlib.redirect_stdout(
                io.StringIO()
            ), contextlib.redirect_stderr(buf_force_err):
                colab_session.cmd_stop(
                    argparse.Namespace(colab="colab", state_file=state_file, session="comfy", all=False, force=True)
                )
            self.assertTrue(any(c[:2] == ["stop", "-s"] for c in calls))
            self.assertIn("WARN: force-stopping [comfy] with 1 unconfirmed download(s)", buf_force_err.getvalue())
            self.assertNotIn("comfy", colab_session.load_state(state_file)["sessions"])

    def test_download_all_clears_guard_so_stop_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = os.path.join(td, "sessions.json")
            out_dir = os.path.join(td, "out")
            colab_session.save_state(
                state_file,
                {"sessions": {"comfy": {"pending_downloads": ["sub/ok.png"]}}},
            )

            def fake_run_colab(base, args, timeout=None):
                if args[0] == "download":
                    local_path = args[4]
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    with open(local_path, "wb") as f:
                        f.write(b"data")
                    return subprocess.CompletedProcess(base + args, 0, "ok\n", "")
                if args == ["sessions"]:
                    return subprocess.CompletedProcess(base + args, 0, "[comfy] id1 | Hardware: T4\n", "")
                if args == ["usage"]:
                    return subprocess.CompletedProcess(base + args, 0, "Current balance: 50.00 compute units\n", "")
                return subprocess.CompletedProcess(base + args, 0, "", "")

            buf_dl = io.StringIO()
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), contextlib.redirect_stdout(buf_dl):
                colab_session.cmd_download(
                    argparse.Namespace(
                        colab="colab",
                        state_file=state_file,
                        session="comfy",
                        output_dir=out_dir,
                        file=[],
                        remote_output_dir="/content/ComfyUI/output",
                        keep_pending=False,
                    )
                )
            self.assertIn("ALL_DOWNLOADED [comfy]", buf_dl.getvalue())
            self.assertNotIn("pending_downloads", colab_session.load_state(state_file)["sessions"]["comfy"])

            # Stop without --force now succeeds cleanly
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), contextlib.redirect_stdout(io.StringIO()):
                colab_session.cmd_stop(
                    argparse.Namespace(colab="colab", state_file=state_file, session="comfy", all=False, force=False)
                )

    def test_download_rejects_empty_file_and_traversal(self) -> None:
        with self.assertRaises(ValueError):
            colab_session.normalize_rel_output_path("../secret.png")
        with self.assertRaises(ValueError):
            colab_session.normalize_rel_output_path("/etc/passwd")
        self.assertEqual(colab_session.normalize_rel_output_path(r".\sub\a.png"), "sub/a.png")

        with tempfile.TemporaryDirectory() as td:
            state_file = os.path.join(td, "sessions.json")
            out_dir = os.path.join(td, "out")
            colab_session.save_state(state_file, {"sessions": {"comfy": {"pending_downloads": ["empty.png"]}}})

            def fake_empty(base, args, timeout=None):
                local_path = args[4]
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                open(local_path, "wb").close()
                return subprocess.CompletedProcess(base + args, 0, "ok\n", "")

            with mock.patch.object(colab_session, "run_colab", side_effect=fake_empty), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    colab_session.cmd_download(
                        argparse.Namespace(
                            colab="colab",
                            state_file=state_file,
                            session="comfy",
                            output_dir=out_dir,
                            file=[],
                            remote_output_dir="/content/ComfyUI/output",
                            keep_pending=False,
                        )
                    )
            self.assertEqual(colab_session.load_state(state_file)["sessions"]["comfy"]["pending_downloads"], ["empty.png"])

    def test_stop_allows_cleanup_when_session_already_gone_and_watchdog_logs_pending(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = os.path.join(td, "sessions.json")
            colab_session.save_state(
                state_file,
                {"sessions": {"comfy": {"ttl_token": "tok1", "pending_downloads": ["lost.png"]}}},
            )

            def fake_gone(base, args, timeout=None):
                if args == ["sessions"]:
                    return subprocess.CompletedProcess(base + args, 0, "", "")
                return subprocess.CompletedProcess(base + args, 0, "Current balance: 80.00 compute units\n", "")

            with mock.patch.object(colab_session, "run_colab", side_effect=fake_gone), contextlib.redirect_stdout(io.StringIO()):
                colab_session.cmd_stop(
                    argparse.Namespace(colab="colab", state_file=state_file, session="comfy", all=False, force=False)
                )
            self.assertNotIn("comfy", colab_session.load_state(state_file)["sessions"])

            # Watchdog MUST stay unblocked for cost safety and note unverified pending downloads
            colab_session.save_state(
                state_file,
                {"sessions": {"comfy": {"ttl_token": "tok2", "pending_downloads": ["forgot.png"]}}},
            )

            def fake_wd(base, args, timeout=None):
                if args == ["sessions"]:
                    return subprocess.CompletedProcess(base + args, 0, "[comfy] id1 | Hardware: T4\n", "")
                if args == ["usage"]:
                    return subprocess.CompletedProcess(base + args, 0, "Current balance: 79.00 compute units\n", "")
                return subprocess.CompletedProcess(base + args, 0, "", "")

            with mock.patch.object(colab_session, "run_colab", side_effect=fake_wd), mock.patch.object(
                colab_session.time, "sleep"
            ):
                colab_session.cmd_watchdog(
                    argparse.Namespace(colab="colab", state_file=state_file, session="comfy", token="tok2", seconds=1)
                )
            receipt = os.path.join(td, "last_autostop.txt")
            with open(receipt, "r", encoding="utf-8") as f:
                text = f.read()
            self.assertIn("auto-stopped [comfy]", text)
            self.assertIn("unverified_pending_downloads=1 (forgot.png)", text)


if __name__ == "__main__":
    unittest.main()
