# SPDX-License-Identifier: MPL-2.0
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from installer import dispatch, install_components
from tools import component_registry as registry
from tools import rcd_components as rcd

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ROOT / "tools/packages"
DIGEST = "sha256:" + "a" * 64
REF = "ghcr.io/example/rcd@" + DIGEST


def manifest(version="0.4.0"):
    return {
        "version": version,
        "schema": 1,
        "architecture": "linux/amd64",
        "lock_sha256": registry.sha(PACKAGES / "components.lock.json"),
        "runtime_lock_sha256": registry.sha(PACKAGES / "runtime.lock.json"),
        "components": {
            group: {
                "image": REF,
                "id": "b" * 64,
                "depends": ["blas"] if group == "dnn" else [],
            }
            for group in ("rcd-linux", "rcd-wsl2", "hook", "blas", "dnn")
        },
    }


class Registry(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ, RCD_REGISTRY="", RCD_DOWNLOAD_SOURCE="auto", RCD_VERSION=""
            )
        )
        self.config = rcd.registry_config(manifest(), "linux", PACKAGES)

    def test_cache_key_scope(self):
        inputs = [{"file": "blas.deb", "sha256": "a"}]
        ident = registry.optional_id("blas", inputs)
        with patch.object(registry, "publish"):
            self.assertEqual(registry.optional_id("blas", inputs), ident)
        with patch.object(registry, "ROCM", "next"):
            self.assertNotEqual(registry.optional_id("blas", inputs), ident)
        self.assertNotEqual(
            registry.optional_id("blas", inputs + [{"file": "more.deb"}]), ident
        )
        with patch.object(registry, "optional_layers", registry.copy_layers):
            self.assertNotEqual(registry.optional_id("blas", inputs), ident)

    def test_validation(self):
        for key, value in [
            ("version", "../bad"),
            ("schema", 2),
            ("lock_sha256", "bad"),
        ]:
            with self.assertRaises(ValueError):
                rcd.registry_config({**manifest(), key: value}, "linux", PACKAGES)
        for key, value in [("image", "example:latest"), ("depends", [])]:
            data = manifest()
            data["components"]["dnn"][key] = value
            with self.assertRaises(ValueError):
                rcd.registry_config(data, "linux", PACKAGES)

    @patch.object(rcd, "inspect", return_value=None)
    @patch.object(rcd, "ensure_one")
    def test_mirror_then_public_then_amd(self, ensure, inspect):
        os.environ["RCD_REGISTRY"] = "localhost:5000/mirror"
        failed = subprocess.CalledProcessError(1, ["docker", "pull"])
        ensure.side_effect = [failed, failed, "image"]
        self.assertEqual(rcd.ensure(self.config, "blas"), "image")
        self.assertEqual(
            [call.args[0]["images"]["blas"] for call in ensure.call_args_list],
            ["localhost:5000/mirror@" + DIGEST, REF, self.config["fallback"]["blas"]],
        )

    @patch.object(rcd, "inspect", return_value=None)
    @patch.object(rcd, "ensure_one")
    def test_strict_modes(self, ensure, inspect):
        os.environ["RCD_DOWNLOAD_SOURCE"] = "amd"
        rcd.ensure(self.config, "dnn")
        self.assertEqual(
            ensure.call_args.args[0]["images"]["dnn"], self.config["fallback"]["dnn"]
        )
        os.environ["RCD_DOWNLOAD_SOURCE"] = "registry"
        ensure.side_effect = subprocess.CalledProcessError(1, ["docker", "pull"])
        with self.assertRaises(subprocess.CalledProcessError):
            rcd.ensure(self.config, "dnn")

    @patch.object(registry, "remote_digest", return_value=DIGEST)
    def test_reuse_without_download(self, lookup):
        self.assertEqual(
            registry.publish("localhost:5000/test", "hook-key", self.fail),
            "localhost:5000/test@" + DIGEST,
        )
        self.assertNotEqual(
            registry.fingerprint("blas", ["a"]), registry.fingerprint("blas", ["b"])
        )

    @patch.object(install_components.rcd, "ensure")
    def test_rollback_and_idempotent_install(self, ensure):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            core = Path(tmp) / "core"
            core.mkdir()
            (core / "platform").write_text("linux")
            for version in ("0.4.0", "0.4.1", "0.4.1"):
                (core / "manifest.json").write_text(json.dumps(manifest(version)))
                install_components.install_core(ROOT, home, "linux", core)
            self.assertEqual(dispatch.select(home, []).name, "0.4.1")
            dispatch.select(home, ["--use-version", "0.4.0"])
            self.assertEqual(dispatch.select(home, []).name, "0.4.0")
            with self.assertRaises(SystemExit):
                dispatch.select(home, ["--use-version", "../invalid"])
            self.assertEqual(dispatch.select(home, []).name, "0.4.0")

    def test_slim_release_and_verifier(self):
        import runpy
        import shutil
        import sys
        import zipfile
        from contextlib import chdir

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            for folder in ("installer", "tools", "docs"):
                shutil.copytree(
                    ROOT / folder, folder, ignore=shutil.ignore_patterns("__pycache__")
                )
            for name in (
                "LICENSE",
                "THIRD_PARTY.md",
                "lift/LICENSE-APACHE",
                "lift/LICENSE-MIT",
            ):
                Path(name).parent.mkdir(exist_ok=True)
                shutil.copyfile(ROOT / name, name)
            Path("runtime").mkdir()
            Path("runtime/Cargo.toml").write_text('[package]\nversion="0.4.0"\n')
            with (
                patch.dict(
                    os.environ,
                    RCD_PUBLISH_REPOSITORY="localhost:5000/test",
                    RCD_FULL_PACKAGE="false",
                ),
                patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]),
                patch.object(sys, "argv", ["tools/release.py", "v0.4.0"]),
                patch("component_registry.build_manifest", return_value=manifest()),
            ):
                runpy.run_path("tools/release.py")
            publish = Path("dist/publish")
            self.assertEqual(len(list(publish.glob("*.zip"))), 2)
            for archive in publish.glob("*.zip"):
                with zipfile.ZipFile(archive) as z:
                    self.assertFalse(any(p.endswith(".tar") for p in z.namelist()))
                    self.assertEqual(
                        z.read(archive.stem + "/core/manifest.json"),
                        (publish / "manifest.json").read_bytes(),
                    )
                script = "ps1" if "wsl2" in archive.name else "sh"
                self.assertIn(
                    registry.sha(archive),
                    (publish / ("install-radeon-cuda." + script)).read_text(),
                )
            subprocess.run([sys.executable, "tools/verify_packages.py"], check=True)
