// SPDX-License-Identifier: MPL-2.0
// Optional CUDA 12 cuBLASLt interposer for PyTorch _int_mm on ROCm 7.2.
// Preload before the framework's Lt library (which owns the descriptors).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <stdint.h>
#include <stddef.h>

typedef int (*getter)(void *, int, void *, size_t, size_t *);
typedef struct { uint64_t rows, cols; int64_t ld; } layout;

static int attr(getter get, void *desc, int key, int expected) {
    int value;
    size_t n = 0;
    return !get(desc, key, &value, sizeof(value), &n) &&
           n == sizeof(value) && value == expected;
}

static int matrix(getter get, void *desc, int type, layout *out) {
    size_t n;
    // Type, column order, single batch. Reject padded strides outside rocBLAS int.
    return attr(get, desc, 0, type) && attr(get, desc, 1, 0) && attr(get, desc, 5, 1) &&
           !get(desc, 2, &out->rows, 8, &n) && n == 8 &&
           !get(desc, 3, &out->cols, 8, &n) && n == 8 &&
           !get(desc, 4, &out->ld, 8, &n) && n == 8 &&
           out->rows && out->cols && out->cols <= INT_MAX &&
           out->ld > 0 && out->ld <= INT_MAX && out->rows <= (uint64_t)out->ld;
}

int cublasLtMatmul(void *handle, void *op, const void *alpha,
                   const void *a, void *la, const void *b, void *lb,
                   const void *beta, const void *c, void *lc, void *d, void *ld,
                   const void *algo, void *workspace, size_t bytes, void *stream) {
    __typeof__(&cublasLtMatmul) next = dlsym(RTLD_NEXT, "cublasLtMatmul");
    getter get = dlsym(RTLD_NEXT, "cublasLtMatmulDescGetAttribute");
    getter mat = dlsym(RTLD_NEXT, "cublasLtMatrixLayoutGetAttribute");
    layout x, y, z;
    // Integer compute and scale, host scalars, T/N/N, default epilogue.
    if (!handle || !op || !get || !mat || !alpha || !beta || !a || !b || !d ||
        !la || !lb || !lc || c != d || lc != ld ||
        !attr(get, op, 0, 72) || !attr(get, op, 1, 10) || !attr(get, op, 2, 0) ||
        !attr(get, op, 3, 1) || !attr(get, op, 4, 0) || !attr(get, op, 5, 0) ||
        !attr(get, op, 7, 1) || !matrix(mat, la, 3, &x) ||
        !matrix(mat, lb, 3, &y) || !matrix(mat, ld, 10, &z) ||
        x.rows != y.rows || x.cols != z.rows || y.cols != z.cols)
        return next ? next(handle, op, alpha, a, la, b, lb, beta, c, lc, d, ld,
                           algo, workspace, bytes, stream) : 15;

    void *lib = dlopen("librocblas.so.5", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 15;
    int (*create)(void **) = dlsym(lib, "rocblas_create_handle");
    int (*destroy)(void *) = dlsym(lib, "rocblas_destroy_handle");
    int (*set)(void *, void *) = dlsym(lib, "rocblas_set_stream");
    int (*gemm)(void *, int, int, int, int, int, const void *, const void *, int, int,
                const void *, int, int, const void *, const void *, int, int, void *,
                int, int, int, int, int, unsigned) = dlsym(lib, "rocblas_gemm_ex");
    void *h = NULL;
    int status = 15;
    if (create && destroy && set && gemm && !create(&h)) {
        // rocblas_operation_transpose/none, i8_r inputs and i32_r accumulation.
        status = set(h, stream) || gemm(h, 112, 111, z.rows, z.cols, x.rows,
            alpha, a, 160, x.ld, b, 160, y.ld, beta, c, 162, z.ld,
            d, 162, z.ld, 162, 0, 0, 0) ? 13 : 0;
        destroy(h);
    }
    dlclose(lib);
    return status;
}
