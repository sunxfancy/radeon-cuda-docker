// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
// ZLUDA ddfd719e uses native MIOpen tensor descriptors and HIP streams.
// Its cuDNN context is opaque. Use a separate MIOpen handle on the same stream.
#include "dnn_internal.h"
extern int miopenCreate(Ptr *);
extern int miopenSetStream(Ptr, Ptr);
extern int miopenDestroy(Ptr);
extern int miopenBatchNormalizationForwardInference(Ptr,int,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,double);

#include <stdlib.h>
#include <dlfcn.h>
#include <pthread.h>

// Keep at most one idle MIOpen handle per cuDNN context. Check it out
// exclusively so independent calls never race while setting the stream.
typedef struct Idle { Ptr ctx, mi; struct Idle *next; } Idle;
static pthread_mutex_t idle_lock = PTHREAD_MUTEX_INITIALIZER;
static Idle *idle_list;

static Idle *take_idle(Ptr ctx) {
    pthread_mutex_lock(&idle_lock);
    Idle **p = &idle_list;
    while (*p && (*p)->ctx != ctx) p = &(*p)->next;
    Idle *slot = *p;
    if (slot) *p = slot->next;
    pthread_mutex_unlock(&idle_lock);
    return slot;
}

static int release_idle(Idle *slot, int discard) {
    if (!discard) {
        pthread_mutex_lock(&idle_lock);
        Idle *old = idle_list;
        while (old && old->ctx != slot->ctx) old = old->next;
        if (!old) {
            slot->next = idle_list;
            idle_list = slot;
        }
        pthread_mutex_unlock(&idle_lock);
        if (!old) return 0;
    }
    int rc = miopenDestroy(slot->mi);
    free(slot);
    return rc;
}

int cudnnDestroy(Ptr ctx) {
    int (*destroy)(Ptr) = dlsym(RTLD_NEXT,"cudnnDestroy");
    if (!destroy) return 1;
    Idle *slot = take_idle(ctx);
    if (slot) release_idle(slot,1);
    return destroy(ctx);
}

int rcdMiAcquire(Ptr ctx, Ptr stream, Ptr *token, Ptr *handle) {
    Idle *slot = take_idle(ctx);
    if (!slot) {
        slot = calloc(1,sizeof(*slot));
        if (!slot) return 2;
        slot->ctx = ctx;
        if (miopenCreate(&slot->mi)) { free(slot); return 1; }
    }
    if (miopenSetStream(slot->mi, stream)) {
        release_idle(slot,1);
        return 8;
    }
    *token = slot;
    *handle = slot->mi;
    return 0;
}

int rcdMiRelease(Ptr token, int discard) {
    return release_idle(token, discard || getenv("RCD_NO_MI_REUSE"));
}

int cudnnBatchNormalizationForwardInference(Ptr ctx, int mode, Ptr alpha, Ptr beta,
    Ptr xd, Ptr x, Ptr yd, Ptr y, Ptr bd, Ptr scale, Ptr bias, Ptr mean, Ptr variance, double eps) {
    if (mode != 1) return 9; // spatial inference only
    Ptr stream = 0, handle = 0;
    int status = cudnnGetStream(ctx, &stream);
    if (status) return status;
    Ptr token = 0;
    status = rcdMiAcquire(ctx,stream,&token,&handle);
    if (status) return status;
    status = miopenBatchNormalizationForwardInference(handle, 1, alpha, beta,
            xd, x, yd, y, bd, scale, bias, mean, variance, eps);
    int cleanup = rcdMiRelease(token,status);
    return status || cleanup ? 8 : 0;
}
// ZLUDA ignores math mode. Track explicit FMA requests per descriptor.
typedef struct Entry { Ptr desc; struct Entry *next; } Entry;
static Entry *strict;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static Entry **lookup(Ptr desc) {
    Entry **p = &strict;
    while (*p && (*p)->desc != desc) p = &(*p)->next;
    return p;
}
static void forget(Entry **p) {
    if (*p) {
        Entry *old = *p;
        *p = old->next;
        free(old);
    }
}
int cudnnSetConvolutionMathType(Ptr desc,int mode) {
    int (*set)(Ptr,int) = dlsym(RTLD_NEXT,"cudnnSetConvolutionMathType");
    if (!set) return 1;
    int rc = set(desc,mode);
    if (rc) return rc;
    pthread_mutex_lock(&lock);
    Entry **p = lookup(desc);
    if (mode != 3) forget(p);
    else if (!*p) {
        *p = calloc(1,sizeof(Entry));
        if (*p) (*p)->desc = desc;
        else rc = 2;
    }
    pthread_mutex_unlock(&lock);
    return rc;
}
int cudnnDestroyConvolutionDescriptor(Ptr desc) {
    int (*destroy)(Ptr) = dlsym(RTLD_NEXT,"cudnnDestroyConvolutionDescriptor");
    if (!destroy) return 1;
    pthread_mutex_lock(&lock);
    forget(lookup(desc));
    pthread_mutex_unlock(&lock);
    return destroy(desc);
}
#include <stddef.h>

// cuDNN 9 forward perf ABI on x86_64.
typedef struct {
    int algo, status;
    float time;
    size_t memory;
    int determinism, mathType, reserved[3];
} Perf;
_Static_assert(sizeof(Perf)==48 && offsetof(Perf, mathType)==28, "cuDNN ABI");

int cudnnGetConvolutionForwardAlgorithm_v7(Ptr h, Ptr x, Ptr w, Ptr conv, Ptr y,
                                           int cap, int *count, Perf *results) {
    typedef int (*Query)(Ptr,Ptr,Ptr,Ptr,Ptr,int,int*,Perf*);
    Query query = (Query)dlsym(RTLD_NEXT,"cudnnGetConvolutionForwardAlgorithm_v7");
    if (!query) return 1;
    int rc = query(h,x,w,conv,y,cap,count,results);
    if (rc) return rc;
    pthread_mutex_lock(&lock);
    int requested = *lookup(conv) != NULL;
    pthread_mutex_unlock(&lock);
    if (!requested) return 0;
    int type, rank, dims[8], strides[8];
    if (cudnnGetTensorNdDescriptor(x,8,&type,&rank,dims,strides) || type != 0) return 9;
    // The pinned MIOpen float GEMM solver uses native FP32 on gfx1201.
    // Do not extend this mapping to tensor-core algorithms or reduced inputs.
    for (int i=0; i<*count && i<cap; i++)
        if (!results[i].status && results[i].algo==2 && results[i].mathType==0)
        {
            results[0] = results[i];
            results[0].mathType = 3;
            *count = 1;
            return 0;
        }
    *count = 0;
    return 9;
}
