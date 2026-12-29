// SPDX-License-Identifier: MPL-2.0
// Optional CuPy 13 CUDA 12 adapter. Only handles from hipSOLVER enter this DSO.
#include <limits.h>
#include <stddef.h>

extern int hipsolverDnCreate(void **);
extern int hipsolverDnDestroy(void *);
extern int hipsolverDnSetStream(void *,void *);

static int status(int hip){
    // cuSOLVER and hipSOLVER diverge after INTERNAL_ERROR.
    static const int codes[]={0,1,2,3,5,6,7,9,4,1,3,7,10,8};
    return (unsigned)hip<sizeof(codes)/sizeof(*codes)?codes[hip]:7;
}

int cusolverDnCreate(void **h){return status(hipsolverDnCreate(h));}
int cusolverDnDestroy(void *h){return status(hipsolverDnDestroy(h));}
int cusolverDnSetStream(void *h,void *stream){
    // A CUDA stream handle cannot be passed through as a HIP stream.
    if(stream)return 9;
    return status(hipsolverDnSetStream(h,NULL));
}

#define SVD(P,T) \
extern int hipsolverDn##P##gesvd_bufferSize(void *,int,int,int *); \
extern int hipsolverDn##P##gesvd(void *,signed char,signed char,int,int,T *,int,T *,T *,int,T *,int,T *,int,T *,int *); \
int cusolverDn##P##gesvd_bufferSize(void *h,int m,int n,int *count){ \
    if(!count)return 3; \
    int bytes=0,rc=hipsolverDn##P##gesvd_bufferSize(h,m,n,&bytes); \
    if(rc)return status(rc); \
    if(bytes<0)return 7; \
    *count=(int)(((size_t)bytes+sizeof(T)-1)/sizeof(T)); \
    return 0; \
} \
int cusolverDn##P##gesvd(void *h,signed char ju,signed char jv,int m,int n,T *a,int lda,T *s,T *u,int ldu,T *vt,int ldvt,T *work,int count,T *rwork,int *info){ \
    if(count<0 || (size_t)count>INT_MAX/sizeof(T))return 3; \
    return status(hipsolverDn##P##gesvd(h,ju,jv,m,n,a,lda,s,u,ldu,vt,ldvt,work,(int)(count*sizeof(T)),rwork,info)); \
}
SVD(S,float)
SVD(D,double)
