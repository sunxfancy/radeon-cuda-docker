// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#include "driver_internal.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
// Opt-in for isolated tests only. This changes the CUDA device
// properties seen by the entire process. It does not implement Hopper ISA.
static int sm90_probe(void) {
    const char *profile = getenv("RCD_EXPERIMENTAL_SM90");
    return profile && !strcmp(profile, "1");
}
// The WSL provider advertises 8.5, which CUDA 12.4 NVRTC rejects.
// Select the lifter's SM80 baseline only for that exact capability.
static int nvrtc_sm80(void) {
    const char *profile = getenv("RCD_NVRTC_SM80");
    return profile && !strcmp(profile, "1");
}
int cuDeviceGetAttribute(int *out, int attr, int dev) {
    int status = REAL(cuDeviceGetAttribute)(out, attr, dev);
    if (!status && out && (attr == 75 || attr == 76) && sm90_probe())
        *out = attr == 75 ? 9 : 0;
    else if (!status && out && attr == 76 && *out == 5 && nvrtc_sm80()) {
        int major;
        if (!REAL(cuDeviceGetAttribute)(&major, 75, dev) && major == 8)
            *out = 0;
    }
    return status;
}
int cuDeviceComputeCapability(int *major, int *minor, int dev) {
    int status = REAL(cuDeviceComputeCapability)(major, minor, dev);
    if (!status && major && minor && sm90_probe()) {
        *major = 9;
        *minor = 0;
    } else if (!status && major && minor && *major == 8 && *minor == 5 && nvrtc_sm80()) {
        *minor = 0;
    }
    return status;
}
