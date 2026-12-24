// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#include "driver_internal.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
// Opt-in for isolated SDPA tests only. This changes the CUDA device
// properties seen by the entire process. It does not implement Hopper ISA.
static int sm90_probe(void) {
    const char *profile = getenv("RCD_EXPERIMENTAL_SM90");
    return profile && !strcmp(profile, "1");
}
int cuDeviceGetAttribute(int *out, int attr, int dev) {
    int status = REAL(cuDeviceGetAttribute)(out, attr, dev);
    if (!status && out && (attr == 75 || attr == 76) && sm90_probe())
        *out = attr == 75 ? 9 : 0;
    return status;
}
int cuDeviceComputeCapability(int *major, int *minor, int dev) {
    int status = REAL(cuDeviceComputeCapability)(major, minor, dev);
    if (!status && major && minor && sm90_probe()) {
        *major = 9;
        *minor = 0;
    }
    return status;
}
