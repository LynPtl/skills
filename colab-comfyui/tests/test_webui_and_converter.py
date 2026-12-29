#!/usr/bin/env python3
"""Stdlib unit tests for loopback WebUI tunnel, run_comfy --preview-only, and api_to_ui."""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import api_to_ui  # noqa: E402
import colab_session  # noqa: E402
import run_comfy  # noqa: E402
import webui_tunnel  # noqa: E402


MOCK_OBJECT_INFO = {
    "UNETLoader": {
        "input": {
            "required": {
                "unet_name": [["krea2_turbo_int8_convrot.safetensors"]],
                "weight_dtype": [["default", "fp8_e4m3fn"]],
            }
        },
        "input_order": {"required": ["unet_name", "weight_dtype"]},
        "output": ["MODEL"],
        "output_name": ["MODEL"],
    },
    "CLIPLoader": {
        "input": {
            "required": {
                "clip_name": [["qwen3vl_4b_int8_convrot.safetensors"]],
                "type": [["krea2", "sdxl", "flux"]],
            },
            "optional": {
                "device": [["default", "cpu"]],
            },
        },
        "input_order": {"required": ["clip_name", "type"], "optional": ["device"]},
        "output": ["CLIP"],
        "output_name": ["CLIP"],
    },
    "VAELoader": {
        "input": {
            "required": {
                "vae_name": [["qwen_image_vae.safetensors"]],
            }
        },
        "input_order": {"required": ["vae_name"]},
        "output": ["VAE"],
        "output_name": ["VAE"],
    },
    "LoraLoaderModelOnly": {
        "input": {
            "required": {
                "model": ["MODEL"],
                "lora_name": [["a.safetensors", "b.safetensors"]],
                "strength_model": ["FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0}],
            }
        },
        "input_order": {"required": ["model", "lora_name", "strength_model"]},
        "output": ["MODEL"],
        "output_name": ["MODEL"],
    },
    "CLIPTextEncode": {
        "input": {
            "required": {
                "text": ["STRING", {"multiline": True, "dynamicPrompts": True}],
                "clip": ["CLIP"],
            }
        },
        "input_order": {"required": ["text", "clip"]},
        "output": ["CONDITIONING"],
        "output_name": ["CONDITIONING"],
    },
    "ConditioningZeroOut": {
        "input": {
            "required": {
                "conditioning": ["CONDITIONING"],
            }
        },
        "input_order": {"required": ["conditioning"]},
        "output": ["CONDITIONING"],
        "output_name": ["CONDITIONING"],
    },
    "EmptyLatentImage": {
        "input": {
            "required": {
                "width": ["INT", {"default": 512}],
                "height": ["INT", {"default": 512}],
                "batch_size": ["INT", {"default": 1}],
            }
        },
        "input_order": {"required": ["width", "height", "batch_size"]},
        "output": ["LATENT"],
        "output_name": ["LATENT"],
    },
    "KSampler": {
        "input": {
            "required": {
                "model": ["MODEL"],
                "seed": ["INT", {"default": 0, "control_after_generate": True}],
                "steps": ["INT", {"default": 20}],
                "cfg": ["FLOAT", {"default": 8.0}],
                "sampler_name": [["euler", "euler_ancestral"]],
                "scheduler": [["simple", "normal"]],
                "positive": ["CONDITIONING"],
                "negative": ["CONDITIONING"],
                "latent_image": ["LATENT"],
                "denoise": ["FLOAT", {"default": 1.0}],
            }
        },
        "input_order": {
            "required": [
                "model",
                "seed",
                "steps",
                "cfg",
                "sampler_name",
                "scheduler",
                "positive",
                "negative",
                "latent_image",
                "denoise",
            ]
        },
        "output": ["LATENT"],
        "output_name": ["LATENT"],
    },
    "KSamplerAdvanced": {
        "input": {
            "required": {
                "model": ["MODEL"],
                "add_noise": [["enable", "disable"]],
                "noise_seed": ["INT", {"default": 0}],
                "steps": ["INT", {"default": 20}],
                "cfg": ["FLOAT", {"default": 8.0}],
                "sampler_name": [["euler"]],
                "scheduler": [["simple"]],
                "positive": ["CONDITIONING"],
                "negative": ["CONDITIONING"],
                "latent_image": ["LATENT"],
                "start_at_step": ["INT", {"default": 0}],
                "end_at_step": ["INT", {"default": 10000}],
                "return_with_leftover_noise": [["disable", "enable"]],
            }
        },
        "input_order": {
            "required": [
                "model",
                "add_noise",
                "noise_seed",
                "steps",
                "cfg",
                "sampler_name",
                "scheduler",
                "positive",
                "negative",
                "latent_image",
                "start_at_step",
                "end_at_step",
                "return_with_leftover_noise",
            ]
        },
        "output": ["LATENT"],
        "output_name": ["LATENT"],
    },
    "VAEDecode": {
        "input": {
            "required": {
                "samples": ["LATENT"],
                "vae": ["VAE"],
            }
        },
        "input_order": {"required": ["samples", "vae"]},
        "output": ["IMAGE"],
        "output_name": ["IMAGE"],
    },
    "SaveImage": {
        "input": {
            "required": {
                "images": ["IMAGE"],
                "filename_prefix": ["STRING", {"default": "ComfyUI"}],
            }
        },
        "input_order": {"required": ["images", "filename_prefix"]},
        "output": [],
        "output_name": [],
    },
}


REALISTIC_API_WORKFLOW = {
    "1": {
        "class_type": "UNETLoader",
        "inputs": {"unet_name": "krea2_turbo_int8_convrot.safetensors", "weight_dtype": "default"},
    },
    "2": {
        "class_type": "CLIPLoader",
        "inputs": {"clip_name": "qwen3vl_4b_int8_convrot.safetensors", "type": "krea2", "device": "default"},
    },
    "3": {
        "class_type": "VAELoader",
        "inputs": {"vae_name": "qwen_image_vae.safetensors"},
    },
    "4": {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": ["1", 0], "lora_name": "lora_a.safetensors", "strength_model": 1.2},
    },
    "5": {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": ["4", 0], "lora_name": "lora_b.safetensors", "strength_model": 0.6},
    },
    "6": {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": "moonlit forest painterly illustration", "clip": ["2", 0]},
    },
    "7": {
        "class_type": "ConditioningZeroOut",
        "inputs": {"conditioning": ["6", 0]},
    },
    "8": {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": 928, "height": 1152, "batch_size": 1},
    },
    "9": {
        "class_type": "KSampler",
        "inputs": {
            "seed": 424242,
            "steps": 14,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
            "model": ["5", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["8", 0],
        },
    },
    "10": {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["9", 0], "vae": ["3", 0]},
    },
    "11": {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": "unit-test", "images": ["10", 0]},
    },
}


class TestApiToUiConverter(unittest.TestCase):
    def test_realistic_multi_node_graph_conversion_and_topology(self) -> None:
        warn_buf = io.StringIO()
        ui = api_to_ui.convert_api_to_ui(REALISTIC_API_WORKFLOW, MOCK_OBJECT_INFO, warn_stream=warn_buf)

        self.assertEqual(warn_buf.getvalue(), "")
        self.assertEqual(ui["version"], 0.4)
        self.assertEqual(len(ui["nodes"]), 11)
        self.assertEqual(len(ui["links"]), 11)
        self.assertEqual(ui["last_node_id"], 11)
        self.assertEqual(ui["last_link_id"], 11)

        nodes_by_id = {n["id"]: n for n in ui["nodes"]}
        links_by_id = {l[0]: l for l in ui["links"]}

        # Verify KSampler widgets include hidden control_after_generate="fixed" right after seed
        ks = nodes_by_id[9]
        self.assertEqual(ks["widgets_values"], [424242, "fixed", 14, 1.0, "euler", "simple", 1.0])
        self.assertEqual([inp["name"] for inp in ks["inputs"]], ["model", "positive", "negative", "latent_image"])

        # Verify every link's ID, slot indices, origin outputs, target inputs, and strict left-to-right x ordering
        for lid, src_id, src_slot, dst_id, dst_slot, ltype in ui["links"]:
            src = nodes_by_id[src_id]
            dst = nodes_by_id[dst_id]
            self.assertIn(lid, src["outputs"][src_slot]["links"])
            self.assertEqual(dst["inputs"][dst_slot]["link"], lid)
            self.assertEqual(src["outputs"][src_slot]["type"], ltype)
            self.assertLess(
                src["pos"][0],
                dst["pos"][0],
                f"Expected strict left-to-right x order for edge {src_id}->{dst_id}: {src['pos']} vs {dst['pos']}",
            )
            self.assertLess(src["order"], dst["order"])

        # Verify reverse consistency: every linked input slot references a valid link in links_by_id
        for node in ui["nodes"]:
            for slot_idx, inp in enumerate(node["inputs"]):
                lid = inp.get("link")
                if lid is not None:
                    self.assertIn(lid, links_by_id)
                    _, _, _, dst_id, dst_slot, _ = links_by_id[lid]
                    self.assertEqual(dst_id, node["id"])
                    self.assertEqual(dst_slot, slot_idx)

    def test_ksampler_advanced_fallback_control_after_generate_and_linked_widget(self) -> None:
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "CustomIntSource", "inputs": {"val": 123}},
            "3": {
                "class_type": "KSamplerAdvanced",
                "inputs": {
                    "model": ["1", 0],
                    "add_noise": "enable",
                    "noise_seed": ["2", 0],
                    "steps": 12,
                    "cfg": 4.5,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "start_at_step": 0,
                    "end_at_step": 12,
                    "return_with_leftover_noise": "disable",
                },
            },
        }
        warn_buf = io.StringIO()
        ui = api_to_ui.convert_api_to_ui(wf, MOCK_OBJECT_INFO, warn_stream=warn_buf)
        # Unknown CustomIntSource warns cleanly without crashing
        self.assertIn("CustomIntSource", warn_buf.getvalue())

        nodes = {n["id"]: n for n in ui["nodes"]}
        ksa = nodes[3]
        # Linked widget `noise_seed` must have a widget descriptor slot
        noise_seed_slot = next(i for i in ksa["inputs"] if i["name"] == "noise_seed")
        self.assertEqual(noise_seed_slot["widget"], {"name": "noise_seed"})
        self.assertIsNotNone(noise_seed_slot["link"])
        # control_after_generate="fixed" must still follow noise_seed's placeholder slot
        self.assertEqual(ksa["widgets_values"][:4], ["enable", 0, "fixed", 12])

    def test_ui_format_passthrough_detection_and_target_names(self) -> None:
        ui_sample = {"nodes": [], "links": [], "version": 0.4}
        self.assertEqual(api_to_ui.detect_workflow_format(ui_sample), "ui")
        self.assertEqual(api_to_ui.detect_workflow_format(REALISTIC_API_WORKFLOW), "api")
        with self.assertRaises(ValueError):
            api_to_ui.detect_workflow_format({"foo": "bar"})

        self.assertEqual(
            api_to_ui.target_ui_filename("/tmp/recipes/krea2-jp-painterly/workflow.json", "api"),
            "krea2-jp-painterly-ui.json",
        )
        self.assertEqual(
            api_to_ui.target_ui_filename("/tmp/my-graph.json", "ui"),
            "my-graph.json",
        )
        self.assertEqual(
            api_to_ui.target_ui_filename("/tmp/recipes/krea2-jp-painterly/workflow.json", "api", explicit_name="custom"),
            "custom-ui.json",
        )


class TestRunComfyPreviewOnly(unittest.TestCase):
    def test_preview_only_and_no_run_arg_parsing_and_skip_submission(self) -> None:
        parser = run_comfy.build_arg_parser()
        args1 = parser.parse_args(["--preview-only"])
        self.assertTrue(args1.preview_only)
        self.assertIsNone(args1.manifest)
        self.assertIsNone(args1.workflow)

        args2 = parser.parse_args(["--no-run", "--port", "8199"])
        self.assertTrue(args2.preview_only)
        self.assertEqual(args2.port, 8199)

        with tempfile.TemporaryDirectory() as td:
            comfy_dir = os.path.join(td, "ComfyUI")
            submitted = []
            buf_out = io.StringIO()
            argv = ["run_comfy.py", "--preview-only", "--comfy-dir", comfy_dir, "--skip-deps"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                run_comfy, "ensure_comfy_cloned"
            ) as m_clone, mock.patch.object(
                run_comfy, "ensure_comfy_running"
            ) as m_run, mock.patch.object(
                run_comfy, "submit_and_wait", side_effect=lambda *a, **k: submitted.append(a)
            ), contextlib.redirect_stdout(buf_out):
                run_comfy.main()

            m_clone.assert_called_once()
            m_run.assert_called_once()
            self.assertEqual(submitted, [])
            self.assertIn("PREVIEW_READY port=8188", buf_out.getvalue())


class TestWebuiTunnelBuilderAndLifecycle(unittest.TestCase):
    def test_tunnel_cmd_windows_quoting_forward_slashes_and_null_device(self) -> None:
        cmd = webui_tunnel.build_tunnel_cmd(
            session="comfy",
            local_port=8188,
            remote_port=8188,
            colab_cmd=[r"C:\Program Files\Colab CLI\colab.exe"],
            platform_name="nt",
            ssh_path=r"C:\Windows\System32\OpenSSH\ssh.exe",
            key_args=[],
        )
        # Strictly 127.0.0.1 binding
        l_idx = cmd.index("-L")
        self.assertEqual(cmd[l_idx + 1], "127.0.0.1:8188:127.0.0.1:8188")
        self.assertNotIn("0.0.0.0", " ".join(cmd))

        # ProxyCommand quotes ONLY executable path with forward slashes, NOT the whole string
        proxy_opt = next(a for a in cmd if a.startswith("ProxyCommand="))
        proxy_val = proxy_opt[len("ProxyCommand="):]
        self.assertEqual(proxy_val, '"C:/Program Files/Colab CLI/colab.exe" ssh --proxy-mode -s comfy')
        self.assertNotIn("\\", proxy_val)
        self.assertFalse(proxy_val.endswith('"'))

        # Native Windows OpenSSH uses nul
        self.assertIn("UserKnownHostsFile=nul", cmd)

    def test_tunnel_cmd_msys_and_posix_null_device(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_ssh = os.path.join(td, "ssh.exe")
            open(fake_ssh, "w").close()
            open(os.path.join(td, "msys-2.0.dll"), "w").close()
            cmd_msys = webui_tunnel.build_tunnel_cmd(
                session="comfy",
                local_port=8190,
                remote_port=8188,
                colab_cmd=[r"C:\Users\demo\colab.exe"],
                platform_name="nt",
                ssh_path=fake_ssh,
                key_args=[],
            )
            self.assertIn("UserKnownHostsFile=/dev/null", cmd_msys)

        cmd_posix = webui_tunnel.build_tunnel_cmd(
            session="comfy",
            local_port=8191,
            remote_port=8188,
            colab_cmd=["/usr/local/bin/colab"],
            platform_name="posix",
            key_args=[],
        )
        self.assertIn("UserKnownHostsFile=/dev/null", cmd_posix)
        proxy_opt = next(a for a in cmd_posix if a.startswith("ProxyCommand="))
        self.assertEqual(proxy_opt, 'ProxyCommand="/usr/local/bin/colab" ssh --proxy-mode -s comfy')

    def test_proxy_command_msys_bypasses_cmd_wrapper_for_batch_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            msys_ssh = os.path.join(td, "ssh.exe")
            open(msys_ssh, "w").close()
            open(os.path.join(td, "msys-2.0.dll"), "w").close()

            # Pre-wrapped ["cmd.exe", "/c", "...colab.cmd"] must drop cmd.exe /c under MSYS ssh
            proxy_msys = webui_tunnel.proxy_command_string(
                session="comfy",
                colab_cmd=["cmd.exe", "/c", r"C:\Users\demo\bin\colab.cmd"],
                platform_name="nt",
                ssh_path=msys_ssh,
            )
            self.assertEqual(
                proxy_msys,
                '"C:/Users/demo/bin/colab.cmd" ssh --proxy-mode -s comfy',
            )
            self.assertNotIn("cmd.exe", proxy_msys.lower())

            # Default resolution via COLAB_CLI must also avoid cmd.exe /c under MSYS ssh
            with mock.patch.dict(os.environ, {"COLAB_CLI": r"C:\Users\demo\bin\colab.cmd"}):
                proxy_msys_env = webui_tunnel.proxy_command_string(
                    session="comfy",
                    colab_cmd=None,
                    platform_name="nt",
                    ssh_path=msys_ssh,
                )
            self.assertEqual(
                proxy_msys_env,
                '"C:/Users/demo/bin/colab.cmd" ssh --proxy-mode -s comfy',
            )

        with tempfile.TemporaryDirectory() as td:
            native_ssh = os.path.join(td, "ssh.exe")
            open(native_ssh, "w").close()
            proxy_native = webui_tunnel.proxy_command_string(
                session="comfy",
                colab_cmd=["cmd.exe", "/c", r"C:\Users\demo\bin\colab.cmd"],
                platform_name="nt",
                ssh_path=native_ssh,
            )
            self.assertEqual(
                proxy_native,
                'cmd.exe /c "C:/Users/demo/bin/colab.cmd" ssh --proxy-mode -s comfy',
            )

    def test_windows_pid_check_never_calls_os_kill(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-specific PID check test")
        with mock.patch.object(os, "kill", side_effect=AssertionError("os.kill MUST NOT be called on Windows!")):
            self.assertTrue(webui_tunnel.local_pid_alive(os.getpid()))
            self.assertFalse(webui_tunnel.local_pid_alive(99999999))

    def test_status_and_stop_integrate_with_webui_tunnel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = os.path.join(td, "sessions.json")
            rec_path = webui_tunnel.webui_record_path(td, "comfy")
            webui_tunnel.atomic_write_json(
                rec_path,
                {
                    "pid": 123456,
                    "port": 8188,
                    "remote_port": 8188,
                    "url": "http://127.0.0.1:8188",
                    "session": "comfy",
                },
            )

            def fake_run_colab(base, args, timeout=None):
                if args == ["sessions"]:
                    return subprocess.CompletedProcess(base + args, 0, "[comfy] id1 | Hardware: T4\n", "")
                if args == ["usage"]:
                    return subprocess.CompletedProcess(
                        base + args, 0, "Current balance: 100.00 compute units\nUsage rate: 1.32/hr\n", ""
                    )
                return subprocess.CompletedProcess(base + args, 0, "", "")

            buf = io.StringIO()
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), mock.patch.object(
                webui_tunnel, "local_pid_alive", return_value=True
            ), contextlib.redirect_stdout(buf):
                colab_session.cmd_status(
                    argparse.Namespace(colab="colab", state_file=state_file, session="comfy")
                )
            self.assertIn("webui: running (http://127.0.0.1:8188, pid=123456)", buf.getvalue())

            # Stale check when PID is dead
            buf_stale = io.StringIO()
            with mock.patch.object(colab_session, "run_colab", side_effect=fake_run_colab), mock.patch.object(
                webui_tunnel, "local_pid_alive", return_value=False
            ), contextlib.redirect_stdout(buf_stale):
                colab_session.cmd_status(
                    argparse.Namespace(colab="colab", state_file=state_file, session="comfy")
                )
            self.assertIn("webui: stale (pid=123456)", buf_stale.getvalue())

            # Idempotent webui --stop cleans stale record and reports WEBUI_NOT_RUNNING
            buf_stop = io.StringIO()
            with mock.patch.object(webui_tunnel, "local_pid_alive", return_value=False), contextlib.redirect_stdout(
                buf_stop
            ):
                colab_session.cmd_webui(
                    argparse.Namespace(
                        colab="colab",
                        state_file=state_file,
                        session="comfy",
                        action=None,
                        stop=True,
                        port=None,
                        remote_port=8188,
                        setup=False,
                        skip_deps=False,
                        workflow=None,
                        workflow_name=None,
                        open=False,
                        timeout=45.0,
                    )
                )
            self.assertIn("WEBUI_NOT_RUNNING", buf_stop.getvalue())
            self.assertFalse(os.path.exists(rec_path))


if __name__ == "__main__":
    unittest.main()
