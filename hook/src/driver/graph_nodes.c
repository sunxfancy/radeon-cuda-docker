// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#define __CUDA_API_VERSION_INTERNAL
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "redirect.h"

// CUDA 12.8 kernel-node names remap to the v2 ABI. Keep both versions.
#undef cuGraphAddKernelNode
#undef cuGraphKernelNodeGetParams
#undef cuGraphKernelNodeSetParams
#undef cuGraphExecKernelNodeSetParams

// HIP graph layouts from ROCm 7.2.1. CUDA and HIP disagree on field order,
// so every node conversion is explicit. ZLUDA caa2cea stores hipFunction_t at
// offset 0x18 of its Function object; that offset is part of the pinned ABI.
#define HIP_FUNC_OFF 0x18
typedef struct {unsigned x,y,z;} hip_dim3;
typedef struct {
    hip_dim3 blockDim;
    void **extra;
    void *func;
    hip_dim3 gridDim;
    void **kernelParams;
    unsigned sharedMemBytes;
} hip_kernel_params;
typedef struct {size_t x,y,z;} hip_pos;
typedef struct {void *ptr; size_t pitch,xsize,ysize;} hip_pitched;
typedef struct {size_t width,height,depth;} hip_extent;
typedef struct {
    void *srcArray;
    hip_pos srcPos;
    hip_pitched srcPtr;
    void *dstArray;
    hip_pos dstPos;
    hip_pitched dstPtr;
    hip_extent extent;
    int kind;
} hip_memcpy3d;
typedef struct {
    void *dst;
    unsigned elementSize;
    size_t height;
    size_t pitch;
    unsigned value;
    size_t width;
} hip_memset;
_Static_assert(sizeof(hip_kernel_params)==64 && offsetof(hip_kernel_params,func)==24,"HIP kernel ABI");
_Static_assert(sizeof(hip_memset)==48 && offsetof(hip_memset,width)==40,"HIP memset ABI");
_Static_assert(sizeof(hip_memcpy3d)==160 && offsetof(hip_memcpy3d,kind)==152,"HIP memcpy ABI");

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
#define KEEP(sym,args) __typeof__(&sym) prior=dlsym(RTLD_NEXT,#sym); \
    if(!stub801((void*)prior))return prior?prior args:CUDA_ERROR_NOT_SUPPORTED

struct fmap {void *cu,*hip; struct fmap *next;};
static pthread_mutex_t fmap_lock=PTHREAD_MUTEX_INITIALIZER;
static struct fmap *fmap;
static void *hip_from_cu(void *cu){
    return cu?*(void**)((char*)cu+HIP_FUNC_OFF):NULL;
}
void rcd_remember_function(void *cu){
    void *hip=hip_from_cu(cu);
    if(!cu || !hip)return;
    pthread_mutex_lock(&fmap_lock);
    for(struct fmap *e=fmap;e;e=e->next)if(e->cu==cu){e->hip=hip;pthread_mutex_unlock(&fmap_lock);return;}
    struct fmap *e=malloc(sizeof(*e));
    if(e){e->cu=cu;e->hip=hip;e->next=fmap;fmap=e;}
    pthread_mutex_unlock(&fmap_lock);
}
static void *cu_from_hip(void *hip){
    pthread_mutex_lock(&fmap_lock);
    for(struct fmap *e=fmap;e;e=e->next)if(e->hip==hip){void *cu=e->cu;pthread_mutex_unlock(&fmap_lock);return cu;}
    pthread_mutex_unlock(&fmap_lock);
    return NULL;
}

static CUresult hip_missing(const char *name,void **fn){
    *fn=hip_symbol(name);
    return *fn?CUDA_SUCCESS:CUDA_ERROR_NOT_SUPPORTED;
}

static CUresult extra_to_hip(void **src,void **dst){
    if(!src)return CUDA_SUCCESS;
    if(src[0]!=(void*)1 || src[2]!=(void*)2 || src[4]!=(void*)0)return CUDA_ERROR_INVALID_VALUE;
    dst[0]=src[0];dst[1]=src[1];dst[2]=src[2];dst[3]=src[3];dst[4]=(void*)3;
    return CUDA_SUCCESS;
}
static void **extra_to_cuda(void **src){
    static __thread void *out[5];
    if(!src)return NULL;
    memcpy(out,src,sizeof out);
    if(out[4]==(void*)3)out[4]=NULL;
    return out;
}

static CUresult kernel_to_hip(const CUDA_KERNEL_NODE_PARAMS *in,hip_kernel_params *out,void **extra){
    if(!in)return CUDA_ERROR_INVALID_VALUE;
    if(in->kernelParams && in->extra)return CUDA_ERROR_INVALID_VALUE;
    void *cu=in->func?(void*)in->func:(void*)in->kern;
    void *hip=hip_from_cu(cu);
    if(!hip)return CUDA_ERROR_INVALID_HANDLE;
    rcd_remember_function(cu);
    CUresult rc=extra_to_hip(in->extra,extra);
    if(rc)return rc;
    *out=(hip_kernel_params){
        {in->blockDimX,in->blockDimY,in->blockDimZ},
        in->extra?extra:NULL,
        hip,
        {in->gridDimX,in->gridDimY,in->gridDimZ},
        in->kernelParams,
        in->sharedMemBytes
    };
    return CUDA_SUCCESS;
}
static CUresult kernel_from_hip(const hip_kernel_params *in,CUDA_KERNEL_NODE_PARAMS *out){
    void *cu=cu_from_hip(in->func);
    if(!cu)return CUDA_ERROR_NOT_SUPPORTED;
    memset(out,0,sizeof *out);
    out->func=cu;
    out->gridDimX=in->gridDim.x;out->gridDimY=in->gridDim.y;out->gridDimZ=in->gridDim.z;
    out->blockDimX=in->blockDim.x;out->blockDimY=in->blockDim.y;out->blockDimZ=in->blockDim.z;
    out->sharedMemBytes=in->sharedMemBytes;
    out->kernelParams=in->kernelParams;
    out->extra=extra_to_cuda(in->extra);
    return CUDA_SUCCESS;
}
static CUDA_KERNEL_NODE_PARAMS widen(const CUDA_KERNEL_NODE_PARAMS_v1 *in){
    CUDA_KERNEL_NODE_PARAMS out={0};
    if(in)memcpy(&out,in,sizeof *in);
    return out;
}

static int linear_side(CUmemorytype type){
    return type==CU_MEMORYTYPE_HOST || type==CU_MEMORYTYPE_DEVICE;
}
static void fill_side(hip_pitched *ptr,hip_pos *pos,CUmemorytype type,const void *host,CUdeviceptr device,
                      size_t x,size_t y,size_t z,size_t pitch,size_t height,size_t width){
    ptr->ptr=type==CU_MEMORYTYPE_HOST?(void*)host:(void*)(uintptr_t)device;
    ptr->pitch=pitch?pitch:width;
    ptr->xsize=ptr->pitch;
    ptr->ysize=height?height:1;
    pos->x=x;pos->y=y;pos->z=z;
}
static CUresult copy_to_hip(const CUDA_MEMCPY3D *in,hip_memcpy3d *out){
    if(!in || in->srcLOD || in->dstLOD || in->reserved0 || in->reserved1)return CUDA_ERROR_INVALID_VALUE;
    if(!linear_side(in->srcMemoryType) || !linear_side(in->dstMemoryType))return CUDA_ERROR_NOT_SUPPORTED;
    if(in->srcMemoryType==CU_MEMORYTYPE_HOST && in->dstMemoryType==CU_MEMORYTYPE_HOST)
        return CUDA_ERROR_NOT_SUPPORTED;
    memset(out,0,sizeof *out);
    fill_side(&out->srcPtr,&out->srcPos,in->srcMemoryType,in->srcHost,in->srcDevice,
              in->srcXInBytes,in->srcY,in->srcZ,in->srcPitch,in->srcHeight,in->WidthInBytes);
    fill_side(&out->dstPtr,&out->dstPos,in->dstMemoryType,in->dstHost,in->dstDevice,
              in->dstXInBytes,in->dstY,in->dstZ,in->dstPitch,in->dstHeight,in->WidthInBytes);
    out->extent=(hip_extent){in->WidthInBytes,in->Height,in->Depth};
    if(in->srcMemoryType==CU_MEMORYTYPE_HOST)
        out->kind=in->dstMemoryType==CU_MEMORYTYPE_HOST?0:1;
    else
        out->kind=in->dstMemoryType==CU_MEMORYTYPE_HOST?2:3;
    return CUDA_SUCCESS;
}
static void copy_from_hip(const hip_memcpy3d *in,CUDA_MEMCPY3D *out){
    memset(out,0,sizeof *out);
    int src_host=in->kind==0 || in->kind==1;
    int dst_host=in->kind==0 || in->kind==2;
    out->srcMemoryType=src_host?CU_MEMORYTYPE_HOST:CU_MEMORYTYPE_DEVICE;
    out->dstMemoryType=dst_host?CU_MEMORYTYPE_HOST:CU_MEMORYTYPE_DEVICE;
    if(src_host)out->srcHost=in->srcPtr.ptr;else out->srcDevice=(CUdeviceptr)(uintptr_t)in->srcPtr.ptr;
    if(dst_host)out->dstHost=in->dstPtr.ptr;else out->dstDevice=(CUdeviceptr)(uintptr_t)in->dstPtr.ptr;
    out->srcPitch=in->srcPtr.pitch;out->dstPitch=in->dstPtr.pitch;
    out->srcHeight=in->srcPtr.ysize;out->dstHeight=in->dstPtr.ysize;
    out->srcXInBytes=in->srcPos.x;out->srcY=in->srcPos.y;out->srcZ=in->srcPos.z;
    out->dstXInBytes=in->dstPos.x;out->dstY=in->dstPos.y;out->dstZ=in->dstPos.z;
    out->WidthInBytes=in->extent.width;out->Height=in->extent.height;out->Depth=in->extent.depth;
}
static CUresult memset_to_hip(const CUDA_MEMSET_NODE_PARAMS *in,hip_memset *out){
    if(!in || !in->dst || (in->elementSize!=1 && in->elementSize!=2 && in->elementSize!=4))
        return CUDA_ERROR_INVALID_VALUE;
    *out=(hip_memset){(void*)(uintptr_t)in->dst,in->elementSize,in->height,in->pitch,in->value,in->width};
    return CUDA_SUCCESS;
}
static void memset_from_hip(const hip_memset *in,CUDA_MEMSET_NODE_PARAMS *out){
    *out=(CUDA_MEMSET_NODE_PARAMS){(CUdeviceptr)(uintptr_t)in->dst,in->pitch,in->value,in->elementSize,in->width,in->height};
}

CUresult cuGraphAddKernelNode_v2(CUgraphNode *node,CUgraph graph,const CUgraphNode *deps,size_t n,const CUDA_KERNEL_NODE_PARAMS *params){
    KEEP(cuGraphAddKernelNode_v2,(node,graph,deps,n,params));
    if(!node || !graph || (n && !deps))return CUDA_ERROR_INVALID_VALUE;
    hip_kernel_params hip; void *extra[5];
    CUresult rc=kernel_to_hip(params,&hip,extra);
    if(rc)return rc;
    int (*fn)(CUgraphNode*,CUgraph,const CUgraphNode*,size_t,const hip_kernel_params*)=NULL;
    if(hip_missing("hipGraphAddKernelNode",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(node,graph,deps,n,&hip));
}
CUresult cuGraphAddKernelNode(CUgraphNode *node,CUgraph graph,const CUgraphNode *deps,size_t n,const CUDA_KERNEL_NODE_PARAMS_v1 *params){
    KEEP(cuGraphAddKernelNode,(node,graph,deps,n,params));
    CUDA_KERNEL_NODE_PARAMS wide=widen(params);
    return cuGraphAddKernelNode_v2(node,graph,deps,n,params?&wide:NULL);
}
CUresult cuGraphKernelNodeGetParams_v2(CUgraphNode node,CUDA_KERNEL_NODE_PARAMS *params){
    KEEP(cuGraphKernelNodeGetParams_v2,(node,params));
    if(!node || !params)return CUDA_ERROR_INVALID_VALUE;
    hip_kernel_params hip;
    int (*fn)(CUgraphNode,hip_kernel_params*)=NULL;
    if(hip_missing("hipGraphKernelNodeGetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    CUresult rc=hip_status(fn(node,&hip));
    return rc?rc:kernel_from_hip(&hip,params);
}
CUresult cuGraphKernelNodeGetParams(CUgraphNode node,CUDA_KERNEL_NODE_PARAMS_v1 *params){
    KEEP(cuGraphKernelNodeGetParams,(node,params));
    CUDA_KERNEL_NODE_PARAMS wide;
    CUresult rc=cuGraphKernelNodeGetParams_v2(node,params?&wide:NULL);
    if(!rc && params)memcpy(params,&wide,sizeof *params);
    return rc;
}
CUresult cuGraphKernelNodeSetParams_v2(CUgraphNode node,const CUDA_KERNEL_NODE_PARAMS *params){
    KEEP(cuGraphKernelNodeSetParams_v2,(node,params));
    hip_kernel_params hip; void *extra[5];
    CUresult rc=kernel_to_hip(params,&hip,extra);
    if(rc)return rc;
    int (*fn)(CUgraphNode,const hip_kernel_params*)=NULL;
    if(hip_missing("hipGraphKernelNodeSetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(node,&hip));
}
CUresult cuGraphKernelNodeSetParams(CUgraphNode node,const CUDA_KERNEL_NODE_PARAMS_v1 *params){
    KEEP(cuGraphKernelNodeSetParams,(node,params));
    CUDA_KERNEL_NODE_PARAMS wide=widen(params);
    return cuGraphKernelNodeSetParams_v2(node,params?&wide:NULL);
}
CUresult cuGraphExecKernelNodeSetParams_v2(CUgraphExec exec,CUgraphNode node,const CUDA_KERNEL_NODE_PARAMS *params){
    KEEP(cuGraphExecKernelNodeSetParams_v2,(exec,node,params));
    hip_kernel_params hip; void *extra[5];
    CUresult rc=kernel_to_hip(params,&hip,extra);
    if(rc)return rc;
    int (*fn)(CUgraphExec,CUgraphNode,const hip_kernel_params*)=NULL;
    if(hip_missing("hipGraphExecKernelNodeSetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(exec,node,&hip));
}
CUresult cuGraphExecKernelNodeSetParams(CUgraphExec exec,CUgraphNode node,const CUDA_KERNEL_NODE_PARAMS_v1 *params){
    KEEP(cuGraphExecKernelNodeSetParams,(exec,node,params));
    CUDA_KERNEL_NODE_PARAMS wide=widen(params);
    return cuGraphExecKernelNodeSetParams_v2(exec,node,params?&wide:NULL);
}

CUresult cuGraphAddMemcpyNode(CUgraphNode *node,CUgraph graph,const CUgraphNode *deps,size_t n,const CUDA_MEMCPY3D *params,CUcontext ctx){
    KEEP(cuGraphAddMemcpyNode,(node,graph,deps,n,params,ctx));
    if(!node || !graph || (n && !deps))return CUDA_ERROR_INVALID_VALUE;
    hip_memcpy3d hip;
    CUresult rc=copy_to_hip(params,&hip);
    if(rc)return rc;
    (void)ctx;
    int (*fn)(CUgraphNode*,CUgraph,const CUgraphNode*,size_t,const hip_memcpy3d*)=NULL;
    if(hip_missing("hipGraphAddMemcpyNode",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(node,graph,deps,n,&hip));
}
CUresult cuGraphMemcpyNodeGetParams(CUgraphNode node,CUDA_MEMCPY3D *params){
    KEEP(cuGraphMemcpyNodeGetParams,(node,params));
    if(!node || !params)return CUDA_ERROR_INVALID_VALUE;
    hip_memcpy3d hip;
    int (*fn)(CUgraphNode,hip_memcpy3d*)=NULL;
    if(hip_missing("hipGraphMemcpyNodeGetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    CUresult rc=hip_status(fn(node,&hip));
    if(!rc)copy_from_hip(&hip,params);
    return rc;
}
CUresult cuGraphMemcpyNodeSetParams(CUgraphNode node,const CUDA_MEMCPY3D *params){
    KEEP(cuGraphMemcpyNodeSetParams,(node,params));
    hip_memcpy3d hip;
    CUresult rc=copy_to_hip(params,&hip);
    if(rc)return rc;
    int (*fn)(CUgraphNode,const hip_memcpy3d*)=NULL;
    if(hip_missing("hipGraphMemcpyNodeSetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(node,&hip));
}
CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec exec,CUgraphNode node,const CUDA_MEMCPY3D *params,CUcontext ctx){
    KEEP(cuGraphExecMemcpyNodeSetParams,(exec,node,params,ctx));
    hip_memcpy3d hip;
    CUresult rc=copy_to_hip(params,&hip);
    (void)ctx;
    if(rc)return rc;
    int (*fn)(CUgraphExec,CUgraphNode,hip_memcpy3d*)=NULL;
    if(hip_missing("hipGraphExecMemcpyNodeSetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(exec,node,&hip));
}

CUresult cuGraphAddMemsetNode(CUgraphNode *node,CUgraph graph,const CUgraphNode *deps,size_t n,const CUDA_MEMSET_NODE_PARAMS *params,CUcontext ctx){
    KEEP(cuGraphAddMemsetNode,(node,graph,deps,n,params,ctx));
    if(!node || !graph || (n && !deps))return CUDA_ERROR_INVALID_VALUE;
    hip_memset hip;
    CUresult rc=memset_to_hip(params,&hip);
    (void)ctx;
    if(rc)return rc;
    int (*fn)(CUgraphNode*,CUgraph,const CUgraphNode*,size_t,const hip_memset*)=NULL;
    if(hip_missing("hipGraphAddMemsetNode",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(node,graph,deps,n,&hip));
}
CUresult cuGraphMemsetNodeGetParams(CUgraphNode node,CUDA_MEMSET_NODE_PARAMS *params){
    KEEP(cuGraphMemsetNodeGetParams,(node,params));
    if(!node || !params)return CUDA_ERROR_INVALID_VALUE;
    hip_memset hip;
    int (*fn)(CUgraphNode,hip_memset*)=NULL;
    if(hip_missing("hipGraphMemsetNodeGetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    CUresult rc=hip_status(fn(node,&hip));
    if(!rc)memset_from_hip(&hip,params);
    return rc;
}
CUresult cuGraphMemsetNodeSetParams(CUgraphNode node,const CUDA_MEMSET_NODE_PARAMS *params){
    KEEP(cuGraphMemsetNodeSetParams,(node,params));
    hip_memset hip;
    CUresult rc=memset_to_hip(params,&hip);
    if(rc)return rc;
    int (*fn)(CUgraphNode,const hip_memset*)=NULL;
    if(hip_missing("hipGraphMemsetNodeSetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(node,&hip));
}
CUresult cuGraphExecMemsetNodeSetParams(CUgraphExec exec,CUgraphNode node,const CUDA_MEMSET_NODE_PARAMS *params,CUcontext ctx){
    KEEP(cuGraphExecMemsetNodeSetParams,(exec,node,params,ctx));
    hip_memset hip;
    CUresult rc=memset_to_hip(params,&hip);
    (void)ctx;
    if(rc)return rc;
    int (*fn)(CUgraphExec,CUgraphNode,const hip_memset*)=NULL;
    if(hip_missing("hipGraphExecMemsetNodeSetParams",(void**)&fn))return CUDA_ERROR_NOT_SUPPORTED;
    return hip_status(fn(exec,node,&hip));
}

void graph_redirect(const char *name,void **p,int version,uint64_t flags){
    if(!name || !p || version>12080 || flags>2 || !stub801(*p))return;
    if(version>=10000 && !strcmp(name,"cuGraphAddKernelNode") && hip_symbol("hipGraphAddKernelNode")){
        *p=version>=12000?(void*)cuGraphAddKernelNode_v2:(void*)cuGraphAddKernelNode;return;
    }
    if(version>=10000 && !strcmp(name,"cuGraphKernelNodeGetParams") && hip_symbol("hipGraphKernelNodeGetParams")){
        *p=version>=12000?(void*)cuGraphKernelNodeGetParams_v2:(void*)cuGraphKernelNodeGetParams;return;
    }
    if(version>=10000 && !strcmp(name,"cuGraphKernelNodeSetParams") && hip_symbol("hipGraphKernelNodeSetParams")){
        *p=version>=12000?(void*)cuGraphKernelNodeSetParams_v2:(void*)cuGraphKernelNodeSetParams;return;
    }
    if(version>=10010 && !strcmp(name,"cuGraphExecKernelNodeSetParams") && hip_symbol("hipGraphExecKernelNodeSetParams")){
        *p=version>=12000?(void*)cuGraphExecKernelNodeSetParams_v2:(void*)cuGraphExecKernelNodeSetParams;return;
    }
    if(version>=10000 && !strcmp(name,"cuGraphAddMemcpyNode") && hip_symbol("hipGraphAddMemcpyNode")){
        *p=(void*)cuGraphAddMemcpyNode;return;
    }
    if(version>=10000 && !strcmp(name,"cuGraphMemcpyNodeGetParams") && hip_symbol("hipGraphMemcpyNodeGetParams")){
        *p=(void*)cuGraphMemcpyNodeGetParams;return;
    }
    if(version>=10000 && !strcmp(name,"cuGraphMemcpyNodeSetParams") && hip_symbol("hipGraphMemcpyNodeSetParams")){
        *p=(void*)cuGraphMemcpyNodeSetParams;return;
    }
    if(version>=10020 && !strcmp(name,"cuGraphExecMemcpyNodeSetParams") && hip_symbol("hipGraphExecMemcpyNodeSetParams")){
        *p=(void*)cuGraphExecMemcpyNodeSetParams;return;
    }
    if(version>=10000 && !strcmp(name,"cuGraphAddMemsetNode") && hip_symbol("hipGraphAddMemsetNode")){
        *p=(void*)cuGraphAddMemsetNode;return;
    }
    if(version>=10000 && !strcmp(name,"cuGraphMemsetNodeGetParams") && hip_symbol("hipGraphMemsetNodeGetParams")){
        *p=(void*)cuGraphMemsetNodeGetParams;return;
    }
    if(version>=10000 && !strcmp(name,"cuGraphMemsetNodeSetParams") && hip_symbol("hipGraphMemsetNodeSetParams")){
        *p=(void*)cuGraphMemsetNodeSetParams;return;
    }
    if(version>=10020 && !strcmp(name,"cuGraphExecMemsetNodeSetParams") && hip_symbol("hipGraphExecMemsetNodeSetParams")){
        *p=(void*)cuGraphExecMemsetNodeSetParams;return;
    }
}
#undef KEEP
