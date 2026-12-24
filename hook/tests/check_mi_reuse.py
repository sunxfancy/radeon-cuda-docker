# SPDX-License-Identifier: MPL-2.0
"""Linux-only lifecycle test with fake MIOpen, no GPU required."""
from pathlib import Path
import ctypes as c
import sys


def check(shim, provider):
    # Preload the test provider by SONAME. No search path to the test
    # directory should be embedded in any of the production libraries.
    fake = c.CDLL(str(provider))
    lib = c.CDLL(str(shim), mode=1)
    live=c.c_int.in_dll(fake,"live")
    def acquire(ctx,stream):
        token,handle=c.c_void_p(),c.c_void_p()
        assert lib.rcdMiAcquire(c.c_void_p(ctx),c.c_void_p(stream),c.byref(token),c.byref(handle))==0
        return token,handle.value
    first,a=acquire(1,1)
    second,b=acquire(1,2)
    assert a!=b and live.value==2
    assert lib.rcdMiRelease(first,0)==lib.rcdMiRelease(second,0)==0
    assert live.value==1
    third,h=acquire(1,3)
    assert h==a
    other,t=acquire(2,3)
    assert h!=t and live.value==2
    assert lib.rcdMiRelease(third,0)==lib.rcdMiRelease(other,1)==0
    assert live.value==1
    assert lib.rcdMiAcquire(c.c_void_p(1),c.c_void_p(99),None,None)==8
    assert live.value==0
    last,_=acquire(1,1)
    assert lib.rcdMiRelease(last,0)==0
    assert lib.cudnnDestroy(c.c_void_p(1))==0
    assert live.value==0 and c.c_int.in_dll(fake,"destroyed").value==1
    print("PASS MIOpen handle lifecycle")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        check(*sys.argv[1:])
    else:
        import subprocess
        import tempfile
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["cmake", "-S", str(root), "-B", tmp,
                            "-DRCD_BUILD_DRIVER=OFF", "-DRCD_TESTS=ON"], check=True)
            subprocess.run(["cmake", "--build", tmp, "--target", "mi_test"], check=True)
            check(Path(tmp)/"tests/mi-test.so", Path(tmp)/"tests/libfake_mi.so")
