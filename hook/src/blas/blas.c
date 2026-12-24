// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>

// ZLUDA ddfd719e implements SetPointerMode but leaves GetPointerMode as a stub.
// Mirror only successful changes. CUDA defaults to host pointers.
struct entry { void *handle; int mode; struct entry *next; };
static struct entry *head;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static struct entry **find(void *h) {
    struct entry **p = &head;
    while (*p && (*p)->handle != h) p = &(*p)->next;
    return p;
}
int cublasGetPointerMode_v2(void *h, int *mode) {
    if (!h) return 1;
    if (!mode) return 7;
    pthread_mutex_lock(&lock);
    struct entry *e = *find(h);
    *mode = e ? e->mode : 0;
    pthread_mutex_unlock(&lock);
    return 0;
}
int cublasSetPointerMode_v2(void *h, int mode) {
    int (*set)(void *,int) = dlsym(RTLD_NEXT, "cublasSetPointerMode_v2");
    if (!set) return 15;
    if (!h) return 1;
    if (mode != 0 && mode != 1) return 7;
    pthread_mutex_lock(&lock);
    struct entry **p = find(h);
    struct entry *e = *p ? *p : calloc(1,sizeof(*e));
    int rc = e ? set(h,mode) : 3;
    if (!rc) { e->handle=h; e->mode=mode; *p=e; }
    else if (!*p) free(e);
    pthread_mutex_unlock(&lock);
    return rc;
}
int cublasDestroy_v2(void *h) {
    int (*destroy)(void *) = dlsym(RTLD_NEXT, "cublasDestroy_v2");
    if (!destroy) return 15;
    pthread_mutex_lock(&lock);
    int rc = destroy(h);
    struct entry **p = find(h), *e = *p;
    if (!rc && e) { *p=e->next; free(e); }
    pthread_mutex_unlock(&lock);
    return rc;
}
