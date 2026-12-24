# SPDX-License-Identifier: MPL-2.0
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import rcd


class Tests(unittest.TestCase):
    def test_run(self):
        args = rcd.launch('sha256:abc', ['LD_LIBRARY_PATH=/existing'],
                          [('/libs', '/opt/gpu-compat')], ['python', '-V'])
        self.assertEqual(args[-3:], ['sha256:abc', 'python', '-V'])
        self.assertTrue(args[-4].endswith(':/existing'))
        self.assertIn('type=bind,src=/libs,dst=/opt/gpu-compat,readonly', args)

    def test_default_command(self):
        self.assertEqual(rcd.launch('image', [], [], [])[-1], 'image')

    def test_incomplete_lift(self):
        def stub(cmd, check):
            Path(cmd[-1]).write_text('.entry kernel() { // unsupported op\n}')
        with tempfile.TemporaryDirectory() as tmp, patch('rcd.subprocess.run', stub):
            out = Path(tmp) / 'out.ptx'
            with self.assertRaises(ValueError):
                rcd.recover('input', out, 'lift', 'asm', 'sm_80')
            self.assertFalse(out.exists())
