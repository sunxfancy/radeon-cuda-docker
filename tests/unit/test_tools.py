# SPDX-License-Identifier: MPL-2.0
"""Portable parts of the lift developer tools. No CUDA tools, Docker or GPU."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest import mock

import matrix

import compare_sass
import differential

REFERENCE = """
.kernel: first
    .param 0, ARG_0, c[0x0][0x160],   4 # Align:0
    .param 1, ARG_1, c[0x0][0x164],   4 # Align:0
    /*0000*/  --:--:-:-:-:2       MOV R1, c[STACK];        /* 0x0 */ # ----
    /*0010*/  --:--:-:-:-:2   @P0 MOV R2.reuse, c[ARG_1+0];  /* 0x0 */ # ----
L_0:
    /*0020*/  --:--:-:-:Y:0       BRA `(L_0);              /* 0x0 */ # ----

.kernel: second
    .param 0, ARG_0, c[0x0][0x160],   8 # Align:0
L_0:
    /*0000*/  --:--:-:-:Y:0       BRA `(L_0);              /* 0x0 */ # ----
    /*0010*/  --:--:-:-:-:2       MOV R3, c[ARG_0+4];      /* 0x0 */ # ----
"""
NATIVE = """Function : first
/*0000*/ MOV R1, c[0x0][0x28];
/*0010*/ @P0 MOV R2, c[0x0][0x164];
/*0020*/ BRA 0x20;
Function : second
/*0000*/ BRA 0x0;
/*0010*/ MOV R3, c[0x0][0x164];
"""


class ToolTests(unittest.TestCase):
    def test_listing_scopes(self):
        # Labels, PCs and argument offsets restart in every kernel.
        parsed = compare_sass.parse(REFERENCE)
        self.assertEqual(parsed, compare_sass.parse(NATIVE))
        self.assertEqual([len(rows) for rows in parsed.values()], [3, 2])
        self.assertNotEqual(parsed, compare_sass.parse(NATIVE.replace('BRA 0x20', 'BRA 0x10')))

    def test_default_tool(self):
        for platform, name in [('win32', 'rcd-het.exe'), ('linux', 'rcd-het')]:
            with mock.patch.object(sys, 'platform', platform), \
                 mock.patch.dict(os.environ, CARGO_TARGET_DIR='elsewhere'):
                self.assertEqual(compare_sass.default_tool(), Path('elsewhere/debug', name))

    def test_gpu_selection(self):
        def options(platform, *devices):
            with mock.patch.object(sys, 'platform', platform), \
                 mock.patch.object(Path, 'exists', lambda p: p.as_posix() in devices):
                return differential.gpu_options()
        wsl = options('linux', '/dev/dxg')
        self.assertEqual(wsl, options('win32'))
        self.assertIn('--device=/dev/dxg', wsl[0])
        native, libs = options('linux', '/dev/kfd')
        self.assertEqual(native, ['--device=/dev/kfd', '--device=/dev/dri'])
        self.assertEqual(libs, [])
        with self.assertRaisesRegex(RuntimeError, 'No GPU device'):
            options('linux')

    def test_compiler_command(self):
        for platform, first in [('win32', ['wsl', '-d', 'Debian', '--', 'gcc']), ('linux', ['gcc'])]:
            with mock.patch.object(sys, 'platform', platform), \
                 mock.patch.object(differential.subprocess, 'run') as run:
                differential.build_check(matrix.ROOT/'.local/x/check', 'Debian')
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[:len(first)], first)
            self.assertEqual(cmd[-1], '.local/x/check')

    def test_missing_tool_is_named(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, PATH=tmp):
            with self.assertRaisesRegex(RuntimeError, 'no-such-assembler'):
                matrix.use_tools('no-such-assembler')


if __name__ == '__main__':
    unittest.main()
