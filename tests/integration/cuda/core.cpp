// SPDX-License-Identifier: MPL-2.0
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <atomic>
#include <initializer_list>
#define CHECK(expr) do {auto rc=(expr);if(rc){printf("FAIL %s:%d %s (%d)\n",__func__,__LINE__,#expr,int(rc));return 1;}}while(0)
#define F(api) ((decltype(&api))dlsym(lib,#api))
#define CALL(api,...) CHECK(F(api)(__VA_ARGS__))
static void *lib;
static CUstream s;
static int pools(){
    unsigned flags=0; int pri=0,dev=-1;
    CALL(cuStreamGetFlags,s,&flags);
    CALL(cuStreamGetPriority,s,&pri);
    CALL(cuStreamGetDevice,s,&dev);
    CHECK(flags!=CU_STREAM_NON_BLOCKING || dev!=0 || pri!=0);
    unsigned long long id=0,again=1;
    CALL(cuStreamGetId,s,&id);
    CALL(cuStreamGetId,s,&again);
    CHECK(id!=again);
    puts("PASS stream metadata");
    for(int flag : {0,2}){
        void *begin=nullptr,*info=nullptr;
        CUdriverProcAddressQueryResult result;
        CALL(cuGetProcAddress_v2,"cuStreamBeginCapture",&begin,10000,flag,&result);
        CALL(cuGetProcAddress_v2,"cuStreamGetCaptureInfo",&info,10010,flag,&result);
        CHECK(!begin || !info);
        CHECK(((CUresult(*)(CUstream))begin)(s));
        CUstreamCaptureStatus state=CU_STREAM_CAPTURE_STATUS_NONE;
        cuuint64_t capture=0;
        CHECK(((CUresult(*)(CUstream,CUstreamCaptureStatus*,cuuint64_t*))info)(s,&state,&capture));
        CHECK(state!=CU_STREAM_CAPTURE_STATUS_ACTIVE);
        CUgraph captured;
        CALL(cuStreamEndCapture,s,&captured);
        CALL(cuGraphDestroy,captured);
    }
    puts("PASS legacy capture and status query");
    CUmemoryPool base,active,p;
    CALL(cuDeviceGetDefaultMemPool,&base,0);
    CALL(cuDeviceGetMemPool,&active,0);
    CHECK(base!=active);
    CUmemPoolProps props{};
    props.allocType=CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
    CALL(cuMemPoolCreate,&p,&props);
    unsigned long long limit=4096,actual=0;
    CALL(cuMemPoolSetAttribute,p,CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,&limit);
    CALL(cuMemPoolGetAttribute,p,CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,&actual);
    CHECK(actual!=limit);
    CALL(cuDeviceSetMemPool,0,p);
    CALL(cuDeviceGetMemPool,&active,0);
    CHECK(active!=p);
    for(int i=0;i<2;i++){
        CUdeviceptr a;
        if(i)CALL(cuMemAllocAsync,&a,1024,s);
        else CALL(cuMemAllocFromPoolAsync,&a,1024,p,s);
        unsigned data[256]={};
        CALL(cuMemsetD32Async,a,0x12340000+i,256,s);
        CALL(cuMemcpyDtoHAsync_v2,data,a,1024,s);
        CALL(cuMemFreeAsync,a,s);
        CALL(cuStreamSynchronize,s);
        for(unsigned x:data)CHECK(x!=0x12340000u+i);
    }
    CALL(cuDeviceSetMemPool,0,base);
    CALL(cuMemPoolTrimTo,p,0);
    CALL(cuMemPoolDestroy,p);
    puts("PASS pool lifetime, attributes and ordered allocations");
    return 0;
}
static int managed(){
    CUdeviceptr a;
    CALL(cuMemAllocManaged,&a,1024,CU_MEM_ATTACH_GLOBAL);
    auto p=reinterpret_cast<unsigned*>(a);
    p[0]=17;
    CALL(cuMemsetD32Async,a+4,0x12345678,255,s);
    CALL(cuStreamSynchronize,s);
    CHECK(p[0]!=17);
    for(int i=1;i<256;i++)CHECK(p[i]!=0x12345678);
    CUmemLocation target{CU_MEM_LOCATION_TYPE_DEVICE,0};
    CHECK(F(cuMemPrefetchAsync_v2)(a,1024,target,1,s)!=CUDA_ERROR_INVALID_VALUE);
    CALL(cuMemPrefetchAsync_v2,a,1024,target,0,s);
    CALL(cuStreamSynchronize,s);
    CHECK(p[255]!=0x12345678);
    puts("PASS managed prefetch and invalid flag rejection");
    CALL(cuMemAdvise,a,1024,CU_MEM_ADVISE_SET_PREFERRED_LOCATION,0);
    CALL(cuMemAdvise,a,1024,CU_MEM_ADVISE_SET_ACCESSED_BY,0);
    const char *advise_name=nullptr;
    CALL(cuGetErrorName,CUDA_ERROR_NOT_SUPPORTED,&advise_name);
    CHECK(!advise_name || strcmp(advise_name,"CUDA_ERROR_NOT_SUPPORTED"));
    puts("PASS managed advise and error names");
    CALL(cuMemFree_v2,a);
    puts("PASS managed CPU and GPU access");
    return 0;
}
static void add(void *ptr){++*static_cast<std::atomic<int>*>(ptr);}
static int graph(){
    CUgraph g,clone,child,view;
    CUgraphNode root,host,found,rec,wait,sub;
    CUevent e,e2,got;
    CALL(cuGraphCreate,&g,0);
    CALL(cuGraphCreate,&child,0);
    CALL(cuGraphAddEmptyNode,&root,g,nullptr,0);
    CALL(cuGraphAddChildGraphNode,&sub,g,&root,1,child);
    CALL(cuGraphChildGraphNodeGetGraph,sub,&view);
    CHECK(!view);
    CALL(cuGraphClone,&clone,g);
    CALL(cuGraphNodeFindInClone,&found,root,clone);
    CUgraphNodeType type;
    CALL(cuGraphNodeGetType,found,&type);
    CHECK(type!=CU_GRAPH_NODE_TYPE_EMPTY);
    CALL(cuGraphDestroyNode,found);
    CALL(cuGraphDestroy,clone);
    CALL(cuGraphDestroyNode,sub);
    CALL(cuGraphDestroy,child);
    size_t n=1;
    CALL(cuGraphGetRootNodes,g,&found,&n);
    CHECK(n!=1 || found!=root);
    std::atomic<int> callback{0};
    CALL(cuLaunchHostFunc,s,add,&callback);
    CALL(cuStreamSynchronize,s);
    CHECK(callback!=1);
    CUgraphNode other;
    CALL(cuGraphAddEmptyNode,&other,g,nullptr,0);
    CUgraphEdgeData info{};
    CALL(cuGraphAddDependencies_v2,g,&root,&other,&info,1);
    n=1;
    CALL(cuGraphNodeGetDependencies_v2,other,&found,&info,&n);
    CHECK(n!=1 || found!=root);
    n=1;
    CALL(cuGraphNodeGetDependentNodes_v2,root,&found,&info,&n);
    CHECK(n!=1 || found!=other);
    CUgraphNode from,to;
    n=1;
    CALL(cuGraphGetEdges_v2,g,&from,&to,&info,&n);
    CHECK(n!=1 || from!=root || to!=other);
    CALL(cuGraphRemoveDependencies_v2,g,&root,&other,&info,1);
    info.type=1;
    CHECK(F(cuGraphAddDependencies_v2)(g,&root,&other,&info,1)!=CUDA_ERROR_NOT_SUPPORTED);
    CALL(cuGraphDestroyNode,other);
    for(int version:{10000,11000}){
        CUgraph fresh;
        CUgraphNode tmp;
        CALL(cuGraphCreate,&fresh,0);
        CUDA_HOST_NODE_PARAMS action{add,&callback};
        CALL(cuGraphAddHostNode,&tmp,fresh,nullptr,0,&action);
        using Instantiate=CUresult(*)(CUgraphExec*,CUgraph,CUgraphNode*,char*,size_t);
        void *raw=nullptr;
        CUdriverProcAddressQueryResult result;
        CALL(cuGetProcAddress_v2,"cuGraphInstantiate",&raw,version,0,&result);
        CHECK(!raw || result);
        CUgraphExec instance=nullptr;
        CHECK(((Instantiate)raw)(&instance,fresh,nullptr,nullptr,0));
        CHECK(!instance);
        CALL(cuGraphLaunch,instance,s);
        CALL(cuStreamSynchronize,s);
        CALL(cuGraphExecDestroy,instance);
        CALL(cuGraphDestroy,fresh);
    }
    CHECK(callback!=3);
    puts("PASS graph edges, legacy instantiate and host launch");
    puts("PASS graph topology and clone");
    CALL(cuEventCreate,&e,CU_EVENT_DISABLE_TIMING);
    CALL(cuEventCreate,&e2,CU_EVENT_DISABLE_TIMING);
    CALL(cuGraphAddEventRecordNode,&rec,g,&root,1,e);
    CALL(cuGraphEventRecordNodeSetEvent,rec,e2);
    CALL(cuGraphEventRecordNodeGetEvent,rec,&got);
    CHECK(got!=e2);
    CALL(cuGraphAddEventWaitNode,&wait,g,&rec,1,e);
    CALL(cuGraphEventWaitNodeSetEvent,wait,e2);
    CALL(cuGraphEventWaitNodeGetEvent,wait,&got);
    CHECK(got!=e2);
    puts("PASS graph event parameters");
    std::atomic<int> a{0},b{0};
    CUDA_HOST_NODE_PARAMS h{add,&a},read{};
    CALL(cuGraphAddHostNode,&host,g,&wait,1,&h);
    CALL(cuGraphHostNodeSetParams,host,&h);
    CALL(cuGraphHostNodeGetParams,host,&read);
    CHECK(read.fn!=add || read.userData!=&a);
    CUgraphExec exec;
    CALL(cuGraphInstantiateWithFlags,&exec,g,0);
    CALL(cuGraphExecEventRecordNodeSetEvent,exec,rec,e);
    CALL(cuGraphExecEventWaitNodeSetEvent,exec,wait,e);
    CALL(cuGraphUpload,exec,s);
    CALL(cuGraphLaunch,exec,s);
    CALL(cuStreamSynchronize,s);
    CHECK(a!=1);
    h.userData=&b;
    CALL(cuGraphExecHostNodeSetParams,exec,host,&h);
    CALL(cuGraphLaunch,exec,s);
    CALL(cuStreamSynchronize,s);
    CHECK(a!=1 || b!=1);
    CALL(cuGraphExecDestroy,exec);
    CALL(cuGraphDestroy,g);
    CALL(cuEventDestroy_v2,e);CALL(cuEventDestroy_v2,e2);
    puts("PASS graph upload, replay and host callback update");
    return 0;
}
static int nodes(){
    const char *name=nullptr;
    CALL(cuGetErrorName,CUDA_SUCCESS,&name);
    CHECK(!name || strcmp(name,"CUDA_SUCCESS"));
    CHECK(F(cuGetErrorName)(CUresult(12345),&name)!=CUDA_ERROR_INVALID_VALUE);
    CUmodule mod; CUfunction fn; CUdeviceptr dst,src;
    CALL(cuModuleLoad,&mod,"/rcd/store_tid.ptx");
    CALL(cuModuleGetFunction,&fn,mod,"store_tid");
    int blocks=0;
    CALL(cuOccupancyMaxActiveBlocksPerMultiprocessor,&blocks,fn,256,0);
    CHECK(blocks<1);
    CALL(cuMemAlloc_v2,&dst,1024); CALL(cuMemAlloc_v2,&src,1024);
    CALL(cuMemsetD32Async,src,7,256,s); CALL(cuStreamSynchronize,s);
    CUgraph g; CUgraphNode copy,fill,kern; CUgraphExec exec;
    CALL(cuGraphCreate,&g,0);
    CUDA_MEMCPY3D cp{};
    cp.srcMemoryType=CU_MEMORYTYPE_DEVICE; cp.srcDevice=src;
    cp.dstMemoryType=CU_MEMORYTYPE_DEVICE; cp.dstDevice=dst;
    cp.WidthInBytes=1024; cp.Height=1; cp.Depth=1;
    CALL(cuGraphAddMemcpyNode,&copy,g,nullptr,0,&cp,nullptr);
    CUDA_MEMCPY3D got{};
    CALL(cuGraphMemcpyNodeGetParams,copy,&got);
    CHECK(got.srcDevice!=src || got.dstDevice!=dst || got.WidthInBytes!=1024);
    CUDA_MEMSET_NODE_PARAMS ms{};
    ms.dst=dst; ms.elementSize=4; ms.width=256; ms.height=1; ms.value=9;
    CALL(cuGraphAddMemsetNode,&fill,g,&copy,1,&ms,nullptr);
    CUDA_KERNEL_NODE_PARAMS kp{};
    kp.func=fn; kp.gridDimX=kp.gridDimY=kp.gridDimZ=1;
    kp.blockDimX=256; kp.blockDimY=kp.blockDimZ=1;
    void *args[]={&dst}; kp.kernelParams=args;
    CALL(cuGraphAddKernelNode,&kern,g,&fill,1,&kp);
    CUDA_KERNEL_NODE_PARAMS kg{};
    CALL(cuGraphKernelNodeGetParams,kern,&kg);
    CHECK(kg.func!=fn || kg.blockDimX!=256);
    CALL(cuGraphInstantiateWithFlags,&exec,g,0);
    kp.kernelParams=args;
    CALL(cuGraphExecKernelNodeSetParams,exec,kern,&kp);
    CALL(cuGraphLaunch,exec,s); CALL(cuStreamSynchronize,s);
    unsigned out[256]{};
    CALL(cuMemcpyDtoH_v2,out,dst,sizeof out);
    for(unsigned i=0;i<256;i++)CHECK(out[i]!=i);
    CALL(cuGraphExecDestroy,exec); CALL(cuGraphDestroy,g);
    CALL(cuGraphCreate,&g,0);
    ms.value=3;
    CALL(cuGraphAddMemsetNode,&fill,g,nullptr,0,&ms,nullptr);
    CALL(cuGraphInstantiateWithFlags,&exec,g,0);
    ms.value=5;
    CALL(cuGraphExecMemsetNodeSetParams,exec,fill,&ms,nullptr);
    CALL(cuGraphLaunch,exec,s); CALL(cuStreamSynchronize,s);
    CALL(cuMemcpyDtoH_v2,out,dst,sizeof out);
    for(unsigned x:out)CHECK(x!=5);
    CALL(cuGraphExecDestroy,exec); CALL(cuGraphDestroy,g);
    CALL(cuModuleUnload,mod); CALL(cuMemFree_v2,dst); CALL(cuMemFree_v2,src);
    puts("PASS graph memcpy, memset and kernel nodes");
    return 0;
}
int main(int argc,char **argv){
    setbuf(stdout,nullptr);
    lib=dlopen("libcuda.so.1",RTLD_NOW);
    if(!lib || argc!=2)return 2;
    CALL(cuInit,0);
    CUcontext ctx; CALL(cuDevicePrimaryCtxRetain,&ctx,0);CALL(cuCtxSetCurrent,ctx);
    CALL(cuStreamCreate,&s,CU_STREAM_NON_BLOCKING);
    int rc=!strcmp(argv[1],"pool")?pools():!strcmp(argv[1],"managed")?managed():
           !strcmp(argv[1],"nodes")?nodes():graph();
    CALL(cuStreamDestroy_v2,s);
    return rc;
}
