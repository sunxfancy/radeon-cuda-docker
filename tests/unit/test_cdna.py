# SPDX-License-Identifier: MPL-2.0
"""Exercise the CDNA driver overlay without Docker, ROCm or a GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from installer import prepare


class CdnaProvider(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.payload = self.root / "payload"
        self.payload.mkdir()
        self.stage = self.root / "stage"
        self.driver = Path("rcd/zluda/libnvcuda.so")
        self.elf = b"\x7fELF\x02\x01" + bytes(12) + b"\x3e\x00"

    def unpack(self, stage, files, system):
        target = stage / self.driver
        target.parent.mkdir(parents=True)
        target.write_bytes(self.elf + b"archive")

    def variant(self, name):
        src = self.payload / name / "libnvcuda.so"
        src.parent.mkdir()
        src.write_bytes(self.elf + name.encode())
        return {"cpu": "x86_64", "zluda_feature": name,
                "sha256": {name + "/libnvcuda.so": prepare.sha(src)}}

    def test_full_package(self):
        for mode in (None, "cdna", "cdna-mfma"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.payload = root / "payload"
                (self.payload / "hook").mkdir(parents=True)
                (self.payload / "hook/texture.so").write_bytes(self.elf)
                meta = self.variant(mode) if mode else {"cpu": "x86_64", "sha256": {}}
                dst = root / "out"
                with patch.object(prepare, "ROOT", root), patch.object(
                    prepare, "dependencies", self.unpack
                ), patch.object(prepare, "check_deps"):
                    prepare.prepare(dst, meta, {"z.tar.gz": None}, "linux", None)
                self.assertEqual((dst / self.driver).read_bytes(), self.elf + (mode or "archive").encode())
                if mode:
                    self.assertFalse((dst / mode).exists())

    def test_core_overlay(self):
        self.variant("cdna-mfma")
        self.unpack(self.stage, {}, "linux")
        prepare.install_provider(self.payload, self.stage)
        self.assertEqual((self.stage / self.driver).read_bytes(), self.elf + b"cdna-mfma")

    def test_reject_invalid_providers(self):
        self.unpack(self.stage, {}, "linux")
        info = self.variant("cdna")
        with self.assertRaises(ValueError):
            prepare.install_provider(self.payload, self.stage, {"sha256": {}})
        info["sha256"]["cdna/libnvcuda.so"] = "bad"
        with self.assertRaises(ValueError):
            prepare.install_provider(self.payload, self.stage, info)
        self.variant("cdna-mfma")
        with self.assertRaises(ValueError):
            prepare.install_provider(self.payload, self.stage)
        self.assertEqual((self.stage / self.driver).read_bytes(), self.elf + b"archive")

    def test_image_pins(self):
        records = json.loads((prepare.ROOT / "tools/packages/components.lock.json").read_text())
        images = [r for r in records if r["group"] == "images-cdna"]
        self.assertEqual(sorted(r["file"] for r in images),
                         [f"aotriton-images-amd-{gpu}.tar.gz" for gpu in ("gfx942", "gfx950")])
        for record in images:
            self.assertRegex(record["sha256"], "^[0-9a-f]{64}$")
