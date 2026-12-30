// SPDX-License-Identifier: MPL-2.0
// Opt-in cuTENSOR bridge for ZLUDA's heap-only cuBLASLt implementation.
// Stack descriptors must remain copyable and need no destructor. Materialize
// provider objects only for the duration of a heuristic query or matmul.
#define _GNU_SOURCE
#include <cublasLt.h>
#include <dlfcn.h>
#include <stdint.h>
#include <string.h>

#define NEXT(fn) ((__typeof__(&fn))dlsym(RTLD_NEXT, #fn))
#define BAD CUBLAS_STATUS_INVALID_VALUE
#define UNSUPPORTED CUBLAS_STATUS_NOT_SUPPORTED
#define OK CUBLAS_STATUS_SUCCESS
enum { LAYOUT=0x52434431, OP=0x52434432, PREF=0x52434433 };
struct layout { unsigned tag; cudaDataType type; uint64_t rows, cols; int64_t ld; };
struct operation { unsigned tag; cublasComputeType_t compute; cudaDataType scale; cublasOperation_t trans[2]; };
struct preference { unsigned tag, mask; uint64_t workspace; uint32_t align[4]; };

static unsigned tag(const void *p){
    unsigned v=0;
    if(p) memcpy(&v,p,sizeof v);
    return v;
}

// Advertise the compatibility ABI of the headers this adapter is built with.
cublasStatus_t cublasLtGetProperty(libraryPropertyType p,int *v){
    if(!v) return BAD;
    switch(p){
    case MAJOR_VERSION: *v=CUBLAS_VER_MAJOR; break;
    case MINOR_VERSION: *v=CUBLAS_VER_MINOR; break;
    case PATCH_LEVEL: *v=CUBLAS_VER_PATCH; break;
    default: return BAD;
    }
    return OK;
}

cublasStatus_t cublasLtMatrixLayoutInit_internal(cublasLtMatrixLayout_t l,size_t n,
        cudaDataType t,uint64_t rows,uint64_t cols,int64_t ld){
    struct layout v={LAYOUT,t,rows,cols,ld};
    if(!l || n<sizeof v || !rows || !cols || ld<0 || (uint64_t)ld<rows) return BAD;
    if(t!=CUDA_R_32F) return UNSUPPORTED;
    memcpy(l,&v,sizeof v);
    return OK;
}
cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l,
        cublasLtMatrixLayoutAttribute_t a,const void *p,size_t n){
    if(tag(l)==LAYOUT) return UNSUPPORTED;
    return NEXT(cublasLtMatrixLayoutSetAttribute)(l,a,p,n);
}
cublasStatus_t cublasLtMatmulDescInit_internal(cublasLtMatmulDesc_t l,size_t n,
        cublasComputeType_t t,cudaDataType_t scale){
    struct operation v={OP,t,scale,{CUBLAS_OP_N,CUBLAS_OP_N}};
    if(!l || n<sizeof v) return BAD;
    if(t!=CUBLAS_COMPUTE_32F || scale!=CUDA_R_32F) return UNSUPPORTED;
    memcpy(l,&v,sizeof v);
    return OK;
}
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t l,
        cublasLtMatmulDescAttributes_t a,const void *p,size_t n){
    if(tag(l)!=OP) return NEXT(cublasLtMatmulDescSetAttribute)(l,a,p,n);
    struct operation v;
    if(!p || n!=sizeof(v.trans[0])) return BAD;
    if(a!=CUBLASLT_MATMUL_DESC_TRANSA && a!=CUBLASLT_MATMUL_DESC_TRANSB) return UNSUPPORTED;
    memcpy(&v,l,sizeof v);
    memcpy(&v.trans[a==CUBLASLT_MATMUL_DESC_TRANSB],p,n);
    memcpy(l,&v,sizeof v);
    return OK;
}
cublasStatus_t cublasLtMatmulPreferenceInit_internal(cublasLtMatmulPreference_t l,size_t n){
    struct preference v={.tag=PREF};
    if(!l || n<sizeof v) return BAD;
    memcpy(l,&v,sizeof v);
    return OK;
}
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t l,
        cublasLtMatmulPreferenceAttributes_t a,const void *p,size_t n){
    if(tag(l)!=PREF) return NEXT(cublasLtMatmulPreferenceSetAttribute)(l,a,p,n);
    if(!p) return BAD;
    struct preference v;
    memcpy(&v,l,sizeof v);
    if(a==CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES){
        if(n!=sizeof v.workspace) return BAD;
        memcpy(&v.workspace,p,n);
        v.mask|=16;
    }else if(a>=CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES && a<=CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES){
        unsigned i=a-CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES;
        if(i>=4 || n!=sizeof v.align[i]) return BAD;
        memcpy(&v.align[i],p,n);
        v.mask|=1u<<i;
    }else return UNSUPPORTED;
    memcpy(l,&v,sizeof v);
    return OK;
}

struct handles {
    cublasLtMatrixLayout_t layout[4];
    cublasLtMatmulDesc_t op;
    cublasLtMatmulPreference_t pref;
};
static void release(struct handles *h){
    if(h->pref) NEXT(cublasLtMatmulPreferenceDestroy)(h->pref);
    if(h->op) NEXT(cublasLtMatmulDescDestroy)(h->op);
    for(int i=0;i<4;i++) if(h->layout[i]) NEXT(cublasLtMatrixLayoutDestroy)(h->layout[i]);
}
#define TRY(call) do { cublasStatus_t rc=(call); if(rc!=OK) return rc; } while(0)
static cublasStatus_t materialize(struct handles *h,cublasLtMatmulDesc_t op,
        cublasLtMatrixLayout_t a,cublasLtMatrixLayout_t b,cublasLtMatrixLayout_t c,
        cublasLtMatrixLayout_t d,cublasLtMatmulPreference_t pref){
    cublasLtMatrixLayout_t all[]={a,b,c,d};
    for(int i=0;i<4;i++){
        if(tag(all[i])!=LAYOUT) return UNSUPPORTED;
        struct layout l;
        memcpy(&l,all[i],sizeof l);
        TRY(NEXT(cublasLtMatrixLayoutCreate)(&h->layout[i],l.type,l.rows,l.cols,l.ld));
    }
    struct operation o;
    memcpy(&o,op,sizeof o);
    TRY(NEXT(cublasLtMatmulDescCreate)(&h->op,o.compute,o.scale));
    for(int i=0;i<2;i++)
        TRY(NEXT(cublasLtMatmulDescSetAttribute)(h->op,i?CUBLASLT_MATMUL_DESC_TRANSB:
                CUBLASLT_MATMUL_DESC_TRANSA,&o.trans[i],sizeof o.trans[i]));
    if(!pref) return OK;
    if(tag(pref)!=PREF) return UNSUPPORTED;
    struct preference v;
    memcpy(&v,pref,sizeof v);
    TRY(NEXT(cublasLtMatmulPreferenceCreate)(&h->pref));
    if(v.mask&16) TRY(NEXT(cublasLtMatmulPreferenceSetAttribute)(h->pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&v.workspace,sizeof v.workspace));
    for(int i=0;i<4;i++) if(v.mask&(1u<<i))
        TRY(NEXT(cublasLtMatmulPreferenceSetAttribute)(h->pref,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES+i,&v.align[i],sizeof v.align[i]));
    return OK;
}
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t handle,cublasLtMatmulDesc_t op,
        cublasLtMatrixLayout_t a,cublasLtMatrixLayout_t b,cublasLtMatrixLayout_t c,
        cublasLtMatrixLayout_t d,cublasLtMatmulPreference_t p,int n,
        cublasLtMatmulHeuristicResult_t *out,int *count){
    if(tag(op)!=OP) return NEXT(cublasLtMatmulAlgoGetHeuristic)(handle,op,a,b,c,d,p,n,out,count);
    if(!p || !out || !count || n<1) return BAD;
    struct handles h={0};
    cublasStatus_t rc=materialize(&h,op,a,b,c,d,p);
    if(rc==OK) rc=NEXT(cublasLtMatmulAlgoGetHeuristic)(handle,h.op,h.layout[0],h.layout[1],
            h.layout[2],h.layout[3],h.pref,n,out,count);
    release(&h);
    return rc;
}
cublasStatus_t cublasLtMatmulAlgoCapGetAttribute(const cublasLtMatmulAlgo_t *algo,
        cublasLtMatmulAlgoCapAttributes_t attr,void *p,size_t size,size_t *written){
    if(attr!=CUBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT)
        return NEXT(cublasLtMatmulAlgoCapGetAttribute)(algo,attr,p,size,written);
    // hipBLASLt accepts independent C and D buffers for the FP32 path.
    uint32_t supported=1;
    if(!algo || (size && (!p || size<sizeof supported))) return BAD;
    if(written) *written=sizeof supported;
    if(size) memcpy(p,&supported,sizeof supported);
    return OK;
}
cublasStatus_t cublasLtMatmul(cublasLtHandle_t handle,cublasLtMatmulDesc_t op,
        const void *alpha,const void *A,cublasLtMatrixLayout_t a,const void *B,
        cublasLtMatrixLayout_t b,const void *beta,const void *C,cublasLtMatrixLayout_t c,
        void *D,cublasLtMatrixLayout_t d,const cublasLtMatmulAlgo_t *algo,
        void *work,size_t size,cudaStream_t stream){
    if(tag(op)!=OP) return NEXT(cublasLtMatmul)(handle,op,alpha,A,a,B,b,beta,C,c,D,d,algo,work,size,stream);
    struct handles h={0};
    cublasStatus_t rc=materialize(&h,op,a,b,c,d,NULL);
    if(rc==OK) rc=NEXT(cublasLtMatmul)(handle,h.op,alpha,A,h.layout[0],B,h.layout[1],
            beta,C,h.layout[2],D,h.layout[3],algo,work,size,stream);
    release(&h);
    return rc;
}
