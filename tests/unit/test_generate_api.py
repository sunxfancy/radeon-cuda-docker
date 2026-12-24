# SPDX-License-Identifier: MPL-2.0
import unittest

from hook.tools.generate_api import wrapper


class GeneratorTests(unittest.TestCase):
    def test_reject_abi_mismatch(self):
        for other in (None, "CUstream, unsigned int"):
            with self.assertRaises(ValueError):
                wrapper("cuStreamQuery", "CUstream", other)

    def test_reject_unknown_stream(self):
        for sig in ("CUstream, CUstream", "void *"):
            with self.assertRaises(ValueError):
                wrapper("unknown", sig, sig)

    def test_nonfinal_stream(self):
        sig = "CUevent, CUstream, unsigned int"
        self.assertIn("WithFlags, a1,", wrapper("cuEventRecordWithFlags", sig, sig))

    def test_row_adapter_requires_exact_types(self):
        sig = "CUdeviceptr, size_t, unsigned char, size_t, size_t, CUstream"
        with self.assertRaises(ValueError):
            wrapper("cuMemsetD2D32Async", sig, sig)


class SourceRoutes(unittest.TestCase):
    def test_boundaries(self):
        from hook.tools.zluda_routes import parse
        routes = parse("""    (b"cuExample", 2) => {
        if version >= 12030 {
            return cuExample_v3_ptsz as _;
        }
        if version >= 11030 {
            return cuExample_v2_ptsz as _;
        }
    }""")
        self.assertEqual(routes["cuExample", 2], [
            (12030, 12081, "cuExample_v3_ptsz"),
            (11030, 12030, "cuExample_v2_ptsz")])

    def test_unknown_format(self):
        from hook.tools.zluda_routes import parse
        with self.assertRaises(ValueError):
            parse('    (b"cuExample", 2) => {\n        return unknown;\n    }')
