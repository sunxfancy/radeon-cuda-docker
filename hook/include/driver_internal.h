// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

// The module shim intentionally uses opaque handles. Only stream and HIP
// adapters include cuda.h, which remaps several public entry point names.
#define REAL(name) ((__typeof__(&name))dlsym(RTLD_NEXT, #name))
struct specialization;
#pragma GCC visibility push(hidden)
int rcd_read_at(int, uint64_t, void *, size_t);
int rcd_convert(const void *, int, char **, const char *,
                struct specialization *);
int rcd_load_view(void **, const char *);
#ifdef RCD_DEFERRED_TEST
int rcd_defer_fat(void **, const void *);
#endif
#pragma GCC visibility pop

int cuModuleLoadData(void **, const void *);
int cuLibraryLoadData(void **, const void *, int *, void **, unsigned, int *,
                      void **, unsigned);
int cuLibraryGetModule(void **, void *);
int cuLibraryGetKernel(void **, void *, const char *);
int cuKernelGetFunction(void **, void *);
int cuLibraryUnload(void *);
#if defined(RCD_DEFERRED_TEST) || defined(RCD_SM90_PROBE)
int cuDeviceGetAttribute(int *, int, int);
#endif
#ifdef RCD_SM90_PROBE
int cuDeviceComputeCapability(int *, int *, int);
#endif
#ifdef RCD_DEFERRED_TEST
int cuModuleGetGlobal_v2(uint64_t *, size_t *, void *, const char *);
int cuModuleGetFunction(void **, void *, const char *);
int cuModuleUnload(void *);
int cuFuncGetAttribute(int *, int, void *);
int cuFuncSetAttribute(void *, int, int);
int cuLaunchKernel(void *, unsigned, unsigned, unsigned, unsigned, unsigned,
                   unsigned, unsigned, void *, void **, void **);
int cuLaunchKernelEx(void *, void *, void **, void **);
#endif
