// SPDX-License-Identifier: MPL-2.0
// Optional adapter for the single-device cuFFT Xt subset used by torch.fft.
// Load immediately before ZLUDA libcufft.so.11. Keep plan ownership, stream,
// workspace and transforms in the same provider.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>

typedef long long i64;
struct plan { int handle, type; struct plan *next; };
static struct plan *plans;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static struct plan **find(int h) {
    struct plan **p = &plans;
    while (*p && (*p)->handle != h) p = &(*p)->next;
    return p;
}

// CUDA_R_32F=0, CUDA_R_64F=1, CUDA_C_32F=4, CUDA_C_64F=5.
enum { R2C=0x2a, C2R=0x2c, C2C=0x29, D2Z=0x6a, Z2D=0x6c, Z2Z=0x69 };
static int transform(int in, int out, int compute) {
    if (compute == 4 && in == 0 && out == 4) return R2C;
    if (compute == 4 && in == 4 && out == 0) return C2R;
    if (compute == 4 && in == 4 && out == 4) return C2C;
    if (compute == 5 && in == 1 && out == 5) return D2Z;
    if (compute == 5 && in == 5 && out == 1) return Z2D;
    if (compute == 5 && in == 5 && out == 5) return Z2Z;
    return 0;
}

int cufftXtMakePlanMany(int h, int rank, i64 *dims, i64 *ie, i64 is, i64 id, int in,
                        i64 *oe, i64 os, i64 od, int out, i64 batch, size_t *bytes, int compute) {
    int type = transform(in, out, compute);
    int (*make)(int,int,i64*,i64*,i64,i64,i64*,i64,i64,int,i64,size_t*) =
        dlsym(RTLD_NEXT, "cufftMakePlanMany64");
    if (!type || !make) return 16;
    struct plan *p = malloc(sizeof(*p));
    if (!p) return 2;
    int rc = make(h, rank, dims, ie, is, id, oe, os, od, type, batch, bytes);
    if (rc) { free(p); return rc; }
    pthread_mutex_lock(&lock);
    struct plan **slot = find(h);
    if (*slot) { (*slot)->type = type; free(p); }
    else { *p = (struct plan){h, type, NULL}; *slot = p; }
    pthread_mutex_unlock(&lock);
    return 0;
}

int cufftXtExec(int h, void *in, void *out, int direction) {
    pthread_mutex_lock(&lock);
    struct plan *p = *find(h);
    int type = p ? p->type : 0;
    pthread_mutex_unlock(&lock);
    if (!type) return 1;
    if (type == C2C || type == Z2Z) {
        int (*exec)(int,void*,void*,int) =
            dlsym(RTLD_NEXT, type == C2C ? "cufftExecC2C" : "cufftExecZ2Z");
        return exec ? exec(h, in, out, direction) : 16;
    }
    if (direction != ((type == R2C || type == D2Z) ? -1 : 1)) return 4;
    const char *name = type == R2C ? "cufftExecR2C" : type == C2R ? "cufftExecC2R" :
                       type == D2Z ? "cufftExecD2Z" : "cufftExecZ2D";
    int (*exec)(int,void*,void*) = dlsym(RTLD_NEXT, name);
    return exec ? exec(h, in, out) : 16;
}

int cufftDestroy(int h) {
    int (*destroy)(int) = dlsym(RTLD_NEXT, "cufftDestroy");
    if (!destroy) return 16;
    pthread_mutex_lock(&lock);
    int rc = destroy(h);
    struct plan **slot = find(h), *p = *slot;
    if (!rc && p) { *slot = p->next; free(p); }
    pthread_mutex_unlock(&lock);
    return rc;
}
