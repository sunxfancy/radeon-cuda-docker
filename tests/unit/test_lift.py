# SPDX-License-Identifier: MPL-2.0
import unittest
from pathlib import Path
from het_lift import lower


class LiftTests(unittest.TestCase):
    def setUp(self):
        self.sass = (Path(__file__).resolve().parents[2] / 'examples/store_tid.sass').read_text()
        self.elf = ('EIATTR_PARAM_CBANK Format: EIFMT_SVAL Value: 0x2 0x80160\n'
                    'EIATTR_KPARAM_INFO Ordinal : 0x0 Offset : 0x0 Size : 0x8')

    def emit(self):
        rows = []
        for line in self.sass.splitlines():
            if ';' in line:
                op = line.split()[1].split('.')[0]
                rows.append([16*len(rows), op, line, 'ret;' if op=='EXIT' else ''])
        return lower(self.sass, self.elf, rows)

    def test_data_flow(self):
        self.sass = self.sass.replace('R5,', 'R7,').replace('R5 ;', 'R7 ;').replace('store_tid','other')
        ptx = self.emit()
        self.assertIn('other(.param .u64', ptx)
        self.assertIn('%a2, %r7, 4, %base;', ptx)
        self.assertIn('[%a2], %r7;', ptx)
        self.assertNotIn('<256>,', ptx)

    def test_unmatched_high_half(self):
        self.sass = self.sass.replace('0x164', '0x168')
        with self.assertRaises(ValueError):
            self.emit()

    def test_bad_abi(self):
        self.elf = self.elf.replace('0x80160', '0x40160')
        with self.assertRaises(ValueError):
            self.emit()

    def test_unsupported(self):
        self.sass = self.sass.replace('STG.E', 'ATOM')
        with self.assertRaises(ValueError):
            self.emit()
