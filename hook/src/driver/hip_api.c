// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#define __CUDA_API_VERSION_INTERNAL
#include <cuda.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>
#include "redirect.h"
// Linux x86-64 ZLUDA ddfd719e uses native HIP stream, graph, event
// and device addresses. Only forward reviewed signatures and constant stubs.
#include <pthread.h>
static pthread_once_t hip_once=PTHREAD_ONCE_INIT;
static void *hip_lib;
static void hip_open(void){hip_lib=dlopen("libamdhip64.so.7",RTLD_NOW|RTLD_LOCAL);}
static void *hip_symbol(const char *name){
    pthread_once(&hip_once,hip_open);
    return hip_lib?dlsym(hip_lib,name):NULL;
}
static CUresult hip_status(int rc){
    switch(rc){
    case 0:case 1:case 2:case 3:case 4:case 100:case 101:case 200:case 201:
    case 400:case 500:case 600:case 700:case 701:case 702:case 708:case 709:
    case 710:case 719:case 800:case 801:case 900:case 901:case 902:case 903:
    case 904:case 905:case 906:case 907:case 908:case 999:return (CUresult)rc;
    default:return CUDA_ERROR_UNKNOWN;
    }
}
_Static_assert(sizeof(CUmemPoolProps)==88 && sizeof(CUdeviceptr)==8,"unexpected ABI");
static CUresult check_pool(const CUmemPoolProps *props){
    if(!props)return CUDA_ERROR_INVALID_VALUE;
    if(props->allocType!=CU_MEM_ALLOCATION_TYPE_PINNED ||
       props->location.type!=CU_MEM_LOCATION_TYPE_DEVICE ||
       props->handleTypes || props->win32SecurityAttributes || props->usage)
        return CUDA_ERROR_NOT_SUPPORTED;
    for(size_t i=0;i<sizeof(props->reserved);i++)
        if(props->reserved[i])return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}
#define VALIDATE(expr) do{if(!(expr))return CUDA_ERROR_INVALID_VALUE;}while(0)
#define FORWARD(api,hip,decl,args,checks) \
CUresult api decl { \
    __typeof__(&api) orig=dlsym(RTLD_NEXT,#api); \
    if(!stub801((void*)orig))return orig?orig args:CUDA_ERROR_NOT_SUPPORTED; \
    checks; \
    __typeof__(&api) fn=hip_symbol(#hip); \
    return fn?hip_status(fn args):CUDA_ERROR_NOT_SUPPORTED; \
}
#define NORMAL(api,hip,ver,decl,args,checks) FORWARD(api,hip,decl,args,checks)
#define STREAM(api,hip,ver,decl,args,checks) \
    FORWARD(api,hip,decl,args,checks) \
    FORWARD(api##_ptsz,hip,decl,args,if(!s)s=(CUstream)2;checks)
#include "hip_routes.inc"
#undef NORMAL
#undef STREAM
#undef FORWARD
#undef VALIDATE

// The HIP graph ABI has only full dependencies. Never discard nonzero
// edge metadata. Route each version separately, including direct exports.
#define KEEP(sym,args) __typeof__(&sym) prior=dlsym(RTLD_NEXT,#sym); \
    if(!stub801((void*)prior))return prior?prior args:CUDA_ERROR_NOT_SUPPORTED
static int full_edges(const CUgraphEdgeData *data,size_t n){
    if(!data)return 1;
    const CUgraphEdgeData zero={0};
    for(size_t i=0;i<n;i++)if(memcmp(&data[i],&zero,sizeof zero))return 0;
    return 1;
}
#define CHANGE_EDGES(api) \
CUresult api##_v2(CUgraph g,const CUgraphNode *from,const CUgraphNode *to,const CUgraphEdgeData *data,size_t n){ \
    KEEP(api##_v2,(g,from,to,data,n)); \
    if(!full_edges(data,n))return CUDA_ERROR_NOT_SUPPORTED; \
    return api(g,from,to,n); \
}
CHANGE_EDGES(cuGraphAddDependencies)
CHANGE_EDGES(cuGraphRemoveDependencies)
#define READ_EDGES(api) \
CUresult api##_v2(CUgraphNode node,CUgraphNode *out,CUgraphEdgeData *data,size_t *n){ \
    KEEP(api##_v2,(node,out,data,n)); \
    size_t capacity=(out && n)?*n:0; \
    CUresult rc=api(node,out,n); \
    if(!rc && data && capacity)memset(data,0,sizeof(*data)*(capacity<*n?capacity:*n)); \
    return rc; \
}
READ_EDGES(cuGraphNodeGetDependencies)
READ_EDGES(cuGraphNodeGetDependentNodes)
CUresult cuGraphGetEdges_v2(CUgraph g,CUgraphNode *from,CUgraphNode *to,CUgraphEdgeData *data,size_t *n){
    KEEP(cuGraphGetEdges_v2,(g,from,to,data,n));
    size_t capacity=(from && n)?*n:0;
    CUresult rc=cuGraphGetEdges(g,from,to,n);
    if(!rc && data && capacity)memset(data,0,sizeof(*data)*(capacity<*n?capacity:*n));
    return rc;
}
#define INSTANTIATE(api) \
CUresult api(CUgraphExec *out,CUgraph graph,CUgraphNode *bad,char *log,size_t bytes){ \
    KEEP(api,(out,graph,bad,log,bytes)); \
    if(!out || !graph)return CUDA_ERROR_INVALID_VALUE; \
    __typeof__(&cuGraphInstantiateWithFlags) f=dlsym(RTLD_NEXT,"cuGraphInstantiateWithFlags"); \
    if(!f){return CUDA_ERROR_NOT_SUPPORTED;} CUgraphExec result=NULL; CUresult rc=f(&result,graph,0); if(rc)return rc; if(!result)return CUDA_ERROR_NOT_SUPPORTED; *out=result; if(bad)*bad=NULL; if(log && bytes)*log=0; return CUDA_SUCCESS; \
}
INSTANTIATE(cuGraphInstantiate)
INSTANTIATE(cuGraphInstantiate_v2)
static int device_location(CUmemLocation loc){
    return loc.type==CU_MEM_LOCATION_TYPE_DEVICE || loc.type==CU_MEM_LOCATION_TYPE_HOST;
}
#define PREFETCH(api,base) \
CUresult api(CUdeviceptr p,size_t n,CUmemLocation loc,unsigned flags,CUstream s){ \
    KEEP(api,(p,n,loc,flags,s)); \
    if(flags)return CUDA_ERROR_INVALID_VALUE; \
    if(!device_location(loc))return CUDA_ERROR_NOT_SUPPORTED; \
    return base(p,n,loc.type==CU_MEM_LOCATION_TYPE_HOST?CU_DEVICE_CPU:loc.id,s); \
}
PREFETCH(cuMemPrefetchAsync_v2,cuMemPrefetchAsync)
PREFETCH(cuMemPrefetchAsync_v2_ptsz,cuMemPrefetchAsync_ptsz)
#undef KEEP
#undef READ_EDGES
#undef CHANGE_EDGES
#undef INSTANTIATE
#undef PREFETCH
static CUresult begin_old(CUstream s){
    return cuStreamBeginCapture_v2(s,CU_STREAM_CAPTURE_MODE_GLOBAL);
}
static CUresult begin_old_pt(CUstream s){return begin_old(s?s:(CUstream)2);}
static CUresult info_old(CUstream s,CUstreamCaptureStatus *status,cuuint64_t *id){
    return cuStreamGetCaptureInfo_v2(s,status,id,NULL,NULL,NULL);
}
static CUresult info_old_pt(CUstream s,CUstreamCaptureStatus *status,cuuint64_t *id){
    return info_old(s?s:(CUstream)2,status,id);
}
void hip_redirect(const char *name,void **p,int v,uint64_t flags){
    if(!p || v>12080 || flags>2 || !stub801(*p))return;
    if(v>=10000 && v<10010 && !strcmp(name,"cuStreamBeginCapture")){
        *p=flags==2?(void*)begin_old_pt:(void*)begin_old;
        return;
    }
    if(v>=10010 && v<11030 && !strcmp(name,"cuStreamGetCaptureInfo")){
        *p=flags==2?(void*)info_old_pt:(void*)info_old;
        return;
    }
    if(v>=12020 && !strcmp(name,"cuMemPrefetchAsync")){
        *p=flags==2?(void*)cuMemPrefetchAsync_v2_ptsz:(void*)cuMemPrefetchAsync_v2;
        return;
    }
#define V2(api,lo,ver) if(v>=lo && !strcmp(name,#api)){*p=v>=ver?(void*)api##_v2:(void*)api;return;}
    V2(cuGraphInstantiate,10000,11000)
    V2(cuGraphAddDependencies,10000,12030)
    V2(cuGraphRemoveDependencies,10000,12030)
    V2(cuGraphGetEdges,10000,12030)
    V2(cuGraphNodeGetDependencies,10000,12030)
    V2(cuGraphNodeGetDependentNodes,10000,12030)
#undef V2

#define NORMAL(api,hip,ver,decl,args,checks) \
    if(v>=ver && !strcmp(name,#api) && hip_symbol(#hip)){*p=(void*)api;return;}
#define STREAM(api,hip,ver,decl,args,checks) \
    if(v>=ver && !strcmp(name,#api) && hip_symbol(#hip)){ \
        if(flags!=2)*p=(void*)api;else if(v>=7000)*p=(void*)api##_ptsz;return; }
#include "hip_routes.inc"
#undef STREAM
#undef NORMAL
}
