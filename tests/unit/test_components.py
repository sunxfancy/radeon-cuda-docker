# SPDX-License-Identifier: MPL-2.0
import argparse
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import rcd_components as rcd


class Components(unittest.TestCase):
    def test_dependencies(self):
        self.assertEqual(
            rcd.needs(["libcudart.so.12", "libcuda.so.1", "libcublas.so.bad"]), set()
        )
        self.assertEqual(rcd.needs(["/usr/lib/libcublasLt.so.12"]), {"blas"})
        self.assertEqual(
            rcd.closure(rcd.needs(["libMIOpen.so.1"])), rcd.CORE | {"blas", "dnn"}
        )
        self.assertEqual(rcd.needs(["libcufft.so.11"]), {"math"})
        with self.assertRaises(ValueError):
            rcd.closure({"../../etc"})

    @patch("subprocess.run")
    def test_recursive_loader(self, run):
        run.return_value = subprocess.CompletedProcess(
            [],
            127,
            "",
            "/app: error while loading shared libraries: librocblas.so.5: cannot open shared object file",
        )
        self.assertEqual(rcd.scan([], rcd.CORE), {"blas"})
        with self.assertRaises(RuntimeError):
            rcd.scan([], rcd.CORE | {"blas"})

    def test_core_mounts(self):
        cmd = rcd.command("example", {"rcd": "a", "hook": "b"}, ["/app"], True, True)
        self.assertIn("--list", cmd)
        self.assertNotIn("--device", cmd)
        self.assertNotIn("/blas", " ".join(cmd))
        self.assertNotIn("docker.sock", " ".join(cmd))

    def test_cache_identity(self):
        k = rcd.key("sha", ["/app"], {}, True)
        self.assertNotEqual(k, rcd.key("sha", ["/app", "a"], {}, True))
        self.assertNotEqual(k, rcd.key("sha2", ["/app"], {}, True))
        self.assertNotEqual(k, rcd.key("sha", ["/app"], {"rcd": "v2"}, True))

    @patch.object(rcd, "import_stream")
    @patch("tools.packages.archives.acquire")
    @patch.object(rcd, "provision_lock")
    @patch.object(rcd, "docker")
    def test_locked_group(self, docker, lock, acquire, stream):
        acquire.return_value = {"rocblas.deb": Path("rocblas.deb")}
        rcd.locked_layer("helper", "blas", "local:blas")
        self.assertEqual(acquire.call_args.args[1], {"blas"})
        self.assertEqual(stream.call_args.args[0][-1], "blas")
        self.assertIn("--platform=linux/amd64", stream.call_args.args[0])
        self.assertIn("--pull=never", docker.call_args.args)
        with self.assertRaises(ValueError):
            rcd.locked_layer("helper", "math", "local:math")
        self.assertEqual(acquire.call_count, 1)

    @patch.object(rcd, "provision_lock")
    @patch.object(rcd, "provision")
    @patch.object(rcd, "inspect", side_effect=[None, "already-imported"])
    def test_concurrent_import(self, inspect, provision, lock):
        self.assertEqual(
            rcd.ensure({"images": {"blas": "local:blas"}}, "blas"), "already-imported"
        )
        lock.assert_called_once_with("local:blas")
        provision.assert_not_called()

    @patch.object(rcd, "provision_lock")
    @patch.object(rcd, "docker")
    @patch.object(rcd, "inspect")
    def test_immutable_remote(self, inspect, docker, lock):
        ref = "example.org/rcd/blas@sha256:" + "1" * 64
        inspect.side_effect = [None, None, "image", None, None]
        self.assertEqual(rcd.ensure({"images": {"blas": ref}}, "blas"), "image")
        docker.assert_called_once_with("pull", "--platform", "linux/amd64", ref)
        with self.assertRaises(ValueError):
            rcd.ensure({"images": {"blas": "example.org/rcd/blas:latest"}}, "blas")
        self.assertEqual(docker.call_count, 1)


class Launch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"images": {}}))
        self.opts = argparse.Namespace(
            cache=root,
            manifest=manifest,
            platform="wsl2",
            include=[],
            volume=[],
            image="app",
            command=["/app"],
            refresh=False,
            plan=False,
            retry=False,
        )
        self.enterContext(patch.object(rcd, "inspect", return_value="sha"))
        self.layers = self.enterContext(
            patch.object(rcd, "ensure", side_effect=lambda config, group: group)
        )
        self.scan = self.enterContext(patch.object(rcd, "scan", return_value=set()))
        self.execute = self.enterContext(
            patch.object(rcd, "execute", return_value=(0, set()))
        )

    def test_no_optional_install(self):
        self.execute.return_value = (0, {"blas"})
        for _ in range(2):
            self.assertEqual(rcd.launch(self.opts), 0)
        self.assertEqual(self.scan.call_count, 1)
        self.assertEqual({c.args[1] for c in self.layers.call_args_list}, rcd.CORE)

    def test_static_and_plan(self):
        self.opts.plan = True
        self.scan.return_value = {"dnn"}
        self.assertEqual(rcd.launch(self.opts), 0)
        self.execute.assert_not_called()
        self.assertEqual(
            {c.args[1] for c in self.layers.call_args_list}, rcd.CORE | {"dnn", "blas"}
        )

    def test_no_implicit_replay(self):
        self.execute.side_effect = [(4, {"blas"}), (0, set())]
        self.assertEqual(rcd.launch(self.opts), 4)
        self.assertEqual(self.execute.call_count, 1)
        self.assertEqual(rcd.launch(self.opts), 0)
        self.assertIn("target=/blas", " ".join(self.execute.call_args.args[0]))

    def test_retry_bounded(self):
        self.opts.retry = True
        self.execute.return_value = (4, {"blas"})
        self.assertEqual(rcd.launch(self.opts), 4)
        self.assertEqual(self.execute.call_count, 2)

    def test_read_only_mounts_in_probe_and_run(self):
        self.opts.volume = ["/host:/probe:ro"]
        self.assertEqual(rcd.launch(self.opts), 0)
        for call in (self.scan.call_args, self.execute.call_args):
            self.assertIn("/host:/probe:ro", call.args[0])
        self.opts.volume = ["/host:/probe:rw"]
        with self.assertRaises(ValueError):
            rcd.launch(self.opts)


class ComponentInstall(unittest.TestCase):
    def test_install_survives_extraction_cleanup(self):
        from installer import install_components as installer

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with tempfile.TemporaryDirectory() as unpacked:
                core = Path(unpacked)
                (core / "platform").write_text("wsl2")
                for group in rcd.CORE:
                    (core / (group + ".tar")).write_bytes(group.encode())
                with patch.object(installer.rcd, "ensure") as ensure:
                    installer.install_core(installer.ROOT, home, "wsl2", core)
                self.assertEqual(
                    [c.args[1] for c in ensure.call_args_list], ["hook", "rcd"]
                )
                with self.assertRaises(ValueError):
                    installer.install_core(installer.ROOT, home, "linux", core)
            config = json.loads((home / "components.json").read_text())
            self.assertTrue((home / "run.py").exists())
            self.assertTrue((home / "packages/components.lock.json").exists())
            for group in rcd.CORE:
                self.assertEqual(
                    Path(config["sources"][group]).read_bytes(), group.encode()
                )
            self.assertEqual(config["sources"]["blas"], "locked")
            self.assertEqual(config["sources"]["dnn"], "locked")

    @patch.object(rcd, "provision_lock")
    @patch("tools.packages.archives.acquire")
    @patch.object(
        rcd, "docker", side_effect=subprocess.CalledProcessError(125, "docker")
    )
    def test_cold_helper(self, docker, acquire, lock):
        config = {
            "helper": "ubuntu:24.04",
            "pull_helper": True,
            "sources": {"blas": "locked"},
        }
        with self.assertRaises(subprocess.CalledProcessError):
            rcd.provision(config, "blas", "local:blas")
        self.assertIn("--platform=linux/amd64", docker.call_args.args)
        self.assertIn("--pull=missing", docker.call_args.args)
        self.assertIn("ubuntu:24.04", docker.call_args.args)
        acquire.assert_not_called()


class CommandResolution(unittest.TestCase):
    @patch.object(rcd, "docker")
    def test_image_default_and_override(self, docker):
        docker.return_value = json.dumps(
            {
                "Entrypoint": ["python"],
                "Cmd": ["main.py"],
                "Env": ["PATH=/first:relative:/second:/first"],
            }
        )
        self.assertEqual(
            rcd.candidates("sha", []),
            [["/first/python", "main.py"], ["/second/python", "main.py"]],
        )
        self.assertEqual(
            rcd.candidates("sha", ["other", "--help"])[0], ["/first/other", "--help"]
        )
        with self.assertRaises(ValueError):
            rcd.candidates("sha", ["./relative"])

    @patch("subprocess.run")
    def test_missing_command_and_dependency_are_distinct(self, run):
        run.return_value = subprocess.CompletedProcess(
            [],
            127,
            "",
            "/no: error while loading shared libraries: /no: cannot open shared object file: No such file or directory",
        )
        with self.assertRaises(rcd.MissingExecutable):
            rcd.scan(["--list", "/no"], rcd.CORE)
        run.return_value.stderr = run.return_value.stderr.replace(
            "libraries: /no", "libraries: libother.so"
        )
        with self.assertRaises(RuntimeError) as result:
            rcd.scan(["--list", "/no"], rcd.CORE)
        self.assertNotIsInstance(result.exception, rcd.MissingExecutable)

    @patch.dict(rcd.os.environ, {"RCD_SOFT_TEXTURE": "0"})
    def test_disable_texture(self):
        cmd = rcd.command("sha", {}, ["/base"], True, False)
        self.assertEqual(cmd[cmd.index("--preload") + 1], "/hook/register.so")

    @patch.dict(rcd.os.environ, {"RCD_SOFT_TEXTURE": "1"})
    def test_blas_preload_is_scoped(self):
        for exe, blas, enabled in [
            ("/opt/conda/bin/python", True, True),
            ("/bin/python3", False, False),
            ("/base", True, False),
        ]:
            cmd = rcd.command("sha", {"blas": "id"} if blas else {}, [exe], True, False)
            self.assertIn("/hook/texture.so", cmd[cmd.index("--preload") + 1].split(":"))
            self.assertEqual(
                "libcublas.so.12" in cmd[cmd.index("--preload") + 1], enabled
            )

    def test_targeted_errors(self):
        self.assertEqual(
            rcd.failure_groups(b"CUDA error: CUBLAS_STATUS_ALLOC_FAILED"), {"blas"}
        )
        self.assertEqual(
            rcd.failure_groups(b"libMIOpen.so.1: cannot open shared object file"),
            {"dnn"},
        )
        self.assertFalse(rcd.failure_groups(b"CUBLAS_STATUS_SUCCESS"))
