// SPDX-License-Identifier: MPL-2.0
// Minimal provider so the hook can load without ZLUDA. Each export is the
// exact x86-64 constant 801 stub that the shim recognizes.
#define STUB(name) \
    __attribute__((naked)) int name(void) { \
        __asm__ volatile(".byte 0xb8,0x21,0x03,0x00,0x00,0xc3"); \
    }
STUB(cuInit)
STUB(cuGetErrorName)
STUB(cuOccupancyMaxActiveBlocksPerMultiprocessor)
STUB(cuMemAdvise)
STUB(cuModuleGetFunction)
STUB(cuCtxGetCurrent)
STUB(cuModuleUnload)
STUB(cuStreamBeginCapture_v2)
STUB(cuStreamGetCaptureInfo_v2)
STUB(cuStreamSynchronize_ptsz)
STUB(cuLinkCreate_v2)
STUB(cuLinkAddData_v2)
STUB(cuLinkComplete)
STUB(cuLinkDestroy)
STUB(cuLaunchKernelEx_ptsz)
void *last_stream;
int cuStreamSynchronize(void *stream) {
    last_stream = stream;
    return 600;
}
struct config_prefix { unsigned grid[3], block[3], shared; void *stream; };
int cuLaunchKernelEx(const struct config_prefix *config, void *fn, void **params, void **extra) {
    (void)fn; (void)params; (void)extra;
    last_stream = config->stream;
    return 701;
}
