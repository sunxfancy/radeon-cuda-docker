// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>

// ZLUDA ddfd719e implements SetPointerMode but leaves GetPointerMode as a stub.
// Mirror only successful changes. CUDA defaults to host pointers.
struct entry { void *handle, *stream; int mode; struct entry *next; };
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
int cublasSetStream_v2(void *h, void *stream) {
    int (*set)(void *,void *) = dlsym(RTLD_NEXT, "cublasSetStream_v2");
    if (!h) return 1;
    if (!set) return 15;
    pthread_mutex_lock(&lock);
    struct entry **p = find(h);
    struct entry *e = *p ? *p : calloc(1,sizeof(*e));
    int rc = e ? set(h,stream) : 3;
    if (!rc) { e->handle=h; e->stream=stream; *p=e; }
    else if (!*p) free(e);
    pthread_mutex_unlock(&lock);
    return rc;
}
int cublasGetStream_v2(void *h, void **stream) {
    if (!h) return 1;
    if (!stream) return 7;
    int (*get)(void *,void **) = dlsym(RTLD_NEXT, "cublasGetStream_v2");
    int rc = get ? get(h,stream) : 15;
    if (rc != 15) return rc;
    pthread_mutex_lock(&lock);
    struct entry *e = *find(h);
    *stream = e ? e->stream : NULL;
    pthread_mutex_unlock(&lock);
    return 0;
}

// Use a separate rocBLAS handle only for unsupported operations. Never
// reinterpret an opaque cuBLAS handle as a rocBLAS handle.
struct vector_handle { void *raw; int (*destroy)(void *); };
static int vector_open(void *h, struct vector_handle *v) {
    void *stream = NULL, *r = NULL;
    int mode = 0;
    int rc = cublasGetStream_v2(h,&stream);
    if (rc) return rc;
    rc = cublasGetPointerMode_v2(h,&mode);
    if (rc) return rc;
    int (*create)(void **) = dlsym(RTLD_NEXT, "rocblas_create_handle");
    int (*destroy)(void *) = dlsym(RTLD_NEXT, "rocblas_destroy_handle");
    int (*set_stream)(void *,void *) = dlsym(RTLD_NEXT, "rocblas_set_stream");
    int (*set_mode)(void *,int) = dlsym(RTLD_NEXT, "rocblas_set_pointer_mode");
    if (!create || !destroy || !set_stream || !set_mode) return 15;
    if (create(&r)) return 3;
    rc = set_stream(r,stream);
    if (!rc) rc = set_mode(r,mode);
    if (rc) { destroy(r); return 13; }
    *v = (struct vector_handle){r,destroy};
    return 0;
}
#define VECTOR_CALL(api, symbol, args) do { \
    __typeof__(&api) op = dlsym(RTLD_NEXT, #symbol); \
    if (!op) return 15; \
    struct vector_handle v; \
    int status = vector_open(h,&v); \
    if (status) return status; \
    status = op args; \
    int cleanup = v.destroy(v.raw); \
    return status || cleanup ? 13 : 0; \
} while (0)
int cublasSnrm2_v2(void *h, int n, const float *x, int inc, float *out) {
    __typeof__(&cublasSnrm2_v2) next = dlsym(RTLD_NEXT, "cublasSnrm2_v2");
    if (!h) return 1;
    int rc = next ? next(h,n,x,inc,out) : 15;
    if (rc != 15) return rc;
    if (!out || (n > 0 && inc > 0 && !x)) return 7;
    VECTOR_CALL(cublasSnrm2_v2,rocblas_snrm2,(v.raw,n,x,inc,out));
}
int cublasSscal_v2(void *h, int n, const float *alpha, float *x, int inc) {
    __typeof__(&cublasSscal_v2) next = dlsym(RTLD_NEXT, "cublasSscal_v2");
    if (!h) return 1;
    int rc = next ? next(h,n,alpha,x,inc) : 15;
    if (rc != 15) return rc;
    if (n > 0 && inc > 0 && (!alpha || !x)) return 7;
    VECTOR_CALL(cublasSscal_v2,rocblas_sscal,(v.raw,n,alpha,x,inc));
}
int cublasSdot_v2(void *h, int n, const float *x, int i, const float *y, int j, float *out) {
    __typeof__(&cublasSdot_v2) next = dlsym(RTLD_NEXT, "cublasSdot_v2");
    if (!h) return 1;
    int rc = next ? next(h,n,x,i,y,j,out) : 15;
    if (rc != 15) return rc;
    if (!out || (n > 0 && (!x || !y))) return 7;
    VECTOR_CALL(cublasSdot_v2,rocblas_sdot,(v.raw,n,x,i,y,j,out));
}
int cublasDotEx(void *h, int n, const void *x, int xt, int i, const void *y, int yt, int j,
                void *out, int ot, int compute) {
    __typeof__(&cublasDotEx) next = dlsym(RTLD_NEXT, "cublasDotEx");
    if (!h) return 1;
    int rc = next ? next(h,n,x,xt,i,y,yt,j,out,ot,compute) : 15;
    // RAFT requests CUDA_R_32F (0) for inputs, result and accumulation.
    if (rc != 15 || xt || yt || ot || compute) return rc;
    return cublasSdot_v2(h,n,x,i,y,j,out);
}
int cublasSaxpy_v2(void *h, int n, const float *alpha, const float *x, int i, float *y, int j) {
    __typeof__(&cublasSaxpy_v2) next = dlsym(RTLD_NEXT, "cublasSaxpy_v2");
    if (!h) return 1;
    int rc = next ? next(h,n,alpha,x,i,y,j) : 15;
    if (rc != 15) return rc;
    if (n > 0 && (!alpha || !x || !y)) return 7;
    VECTOR_CALL(cublasSaxpy_v2,rocblas_saxpy,(v.raw,n,alpha,x,i,y,j));
}
int cublasSgemv_v2(void *h, int trans, int m, int n, const float *alpha, const float *a,
                   int lda, const float *x, int i, const float *beta, float *y, int j) {
    __typeof__(&cublasSgemv_v2) next = dlsym(RTLD_NEXT, "cublasSgemv_v2");
    if (!h) return 1;
    int rc = next ? next(h,trans,m,n,alpha,a,lda,x,i,beta,y,j) : 15;
    if (rc != 15) return rc;
    if (trans < 0 || trans > 2 || m < 0 || n < 0 || lda < 1 || lda < m || !i || !j) return 7;
    if (!m || !n) return 0;
    if (!alpha || !a || !x || !beta || !y) return 7;
    // rocblas_operation_none / transpose / conjugate_transpose.
    const int ops[] = {111,112,113};
    VECTOR_CALL(cublasSgemv_v2,rocblas_sgemv,(v.raw,ops[trans],m,n,alpha,a,lda,x,i,beta,y,j));
}
int cublasSgeam(void *h, int ta, int tb, int m, int n, const float *alpha, const float *a,
               int lda, const float *beta, const float *b, int ldb, float *c, int ldc) {
    __typeof__(&cublasSgeam) next = dlsym(RTLD_NEXT, "cublasSgeam");
    if (!h) return 1;
    int rc = next ? next(h,ta,tb,m,n,alpha,a,lda,beta,b,ldb,c,ldc) : 15;
    if (rc != 15) return rc;
    if (ta < 0 || ta > 2 || tb < 0 || tb > 2 || m < 0 || n < 0 ||
        lda < 1 || ldb < 1 || ldc < 1 || lda < (ta?n:m) || ldb < (tb?n:m) || ldc < m) return 7;
    if (!m || !n) return 0;
    if (!alpha || !beta || !c) return 7;
    // A zero coefficient allows a null input, e.g. RAFT's eigenvector transpose.
    const int ops[] = {111,112,113};
    VECTOR_CALL(cublasSgeam,rocblas_sgeam,(v.raw,ops[ta],ops[tb],m,n,alpha,a,lda,beta,b,ldb,c,ldc));
}
#undef VECTOR_CALL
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
