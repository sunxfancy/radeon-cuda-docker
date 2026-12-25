// SPDX-License-Identifier: MPL-2.0
// Minimal provider so the hook can load without ZLUDA. Each export is the
// x86-64 constant 801 stub that the shim recognizes.
#define STUB(name) \
    __attribute__((naked)) int name(void) { __asm__("mov $801, %eax; ret"); }
STUB(cuInit)
STUB(cuGetErrorName)
STUB(cuOccupancyMaxActiveBlocksPerMultiprocessor)
STUB(cuMemAdvise)
STUB(cuModuleGetFunction)
STUB(cuCtxGetCurrent)
STUB(cuModuleUnload)
STUB(cuStreamBeginCapture_v2)
STUB(cuStreamGetCaptureInfo_v2)
