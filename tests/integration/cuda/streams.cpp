// SPDX-License-Identifier: MPL-2.0
#include <cuda.h>
#include <cstdio>
#include <dlfcn.h>
#include <cstdlib>
#include <cstring>
#define CHECK(expr) do { auto rc=(expr); if(rc){printf("FAIL %s %d\n",#expr,rc); return 1;} }while(0)
#define CALL(api,...) CHECK(((decltype(&api))dlsym(lib,#api))(__VA_ARGS__))
#define QUERY(api,...) do { void *p=nullptr; CUdriverProcAddressQueryResult status; \
 CALL(cuGetProcAddress_v2,#api,&p,12080,2,&status); if(!p || status){puts("lookup failed " #api);return 3;} \
 CHECK(((decltype(&api))p)(__VA_ARGS__)); puts("PASS " #api); }while(0)
int main(){
 auto lib=dlopen("libcuda.so.1",RTLD_NOW);
 if(!lib)return 2;
 CALL(cuInit,0);
 CUcontext ctx; CALL(cuDevicePrimaryCtxRetain,&ctx,0);CALL(cuCtxSetCurrent,ctx);
 CUstream s,t; CUevent e; CUdeviceptr a,b;
 CALL(cuStreamCreate,&s,CU_STREAM_NON_BLOCKING);
 CALL(cuStreamCreate,&t,CU_STREAM_NON_BLOCKING);
 CALL(cuEventCreate,&e,CU_EVENT_DISABLE_TIMING);
 CALL(cuMemAlloc_v2,&a,1024);CALL(cuMemAlloc_v2,&b,1024);
 unsigned data[256]; for(unsigned i=0;i<256;i++)data[i]=i+17;
 QUERY(cuMemsetD8Async,a,0x57,1024,s);
 QUERY(cuEventRecord,e,s);
 QUERY(cuStreamWaitEvent,t,e,0);
 unsigned out[256]={};
 QUERY(cuMemcpyDtoHAsync,out,a,sizeof out,t);
 QUERY(cuStreamSynchronize,t);
 for(auto x:out)if(x!=0x57575757u)return 4;
 QUERY(cuStreamQuery,t);
 QUERY(cuMemcpyHtoDAsync,a,data,sizeof data,s);
 QUERY(cuMemcpyDtoDAsync,b,a,sizeof data,s);
 QUERY(cuMemsetD8Async,a,0,1024,s);
 QUERY(cuMemcpyAsync,a,b,sizeof data,s);
 QUERY(cuEventRecordWithFlags,e,s,0);
 QUERY(cuStreamWaitEvent,t,e,0);
 QUERY(cuMemcpyDtoHAsync,out,a,sizeof out,t);
 QUERY(cuStreamSynchronize,t);
 if(memcmp(out,data,sizeof data))return 5;
 CUmodule mod; CUfunction fn;
 CALL(cuModuleLoad,&mod,"/rcd/store_tid.ptx");
 CALL(cuModuleGetFunction,&fn,mod,"store_tid");
 void *args[]={&a};
 QUERY(cuLaunchKernel,fn,1,1,1,256,1,1,0,s,args,nullptr);
 QUERY(cuMemcpyDtoHAsync,out,a,sizeof out,s);
 QUERY(cuStreamSynchronize,s);
 for(unsigned i=0;i<256;i++)if(out[i]!=i)return 6;
 #define VERIFY_FILL(value) do { QUERY(cuMemcpyDtoHAsync,out,a,sizeof out,s); QUERY(cuStreamSynchronize,s); for(auto x:out)if(x!=(value)){printf("bad fill %u vs %u\n",x,value);return 7;} }while(0)
 QUERY(cuMemsetD16Async,a,0x1357,512,s);
 VERIFY_FILL(0x13571357u);
 QUERY(cuMemsetD32Async,a,123,256,s);
 VERIFY_FILL(123u);
 QUERY(cuMemsetD2D32Async,a,64,456,15,16,s);
 QUERY(cuMemcpyDtoHAsync,out,a,sizeof out,s);
 QUERY(cuStreamSynchronize,s);
 for(unsigned i=0;i<256;i++)if(out[i]!=(i%16==15?123u:456u))return 14;
 CUlaunchConfig cfg={};
 cfg.gridDimX=cfg.gridDimY=cfg.gridDimZ=cfg.blockDimY=cfg.blockDimZ=1;
 cfg.blockDimX=256; cfg.hStream=s;
 QUERY(cuLaunchKernelEx,&cfg,fn,args,nullptr);
 QUERY(cuMemcpyDtoHAsync,out,a,sizeof out,s);
 QUERY(cuStreamSynchronize,s);
 for(unsigned i=0;i<256;i++)if(out[i]!=i)return 8;
 CUstreamCaptureStatus state=CU_STREAM_CAPTURE_STATUS_INVALIDATED;
 QUERY(cuStreamIsCapturing,s,&state);
 if(state!=CU_STREAM_CAPTURE_STATUS_NONE)return 9;
 QUERY(cuStreamBeginCapture,s,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
 CUgraph graph=nullptr,active=nullptr;
 cuuint64_t id=0;
 void *latest=nullptr; CUdriverProcAddressQueryResult status3;
 CALL(cuGetProcAddress_v2,"cuStreamGetCaptureInfo",&latest,12030,2,&status3);
 if(!latest || status3)return 13;
 CHECK(((decltype(&cuStreamGetCaptureInfo_v3))latest)(s,&state,&id,&active,nullptr,nullptr,nullptr));
 if(!active || state!=CU_STREAM_CAPTURE_STATUS_ACTIVE)return 10;
 void *old=nullptr; CUdriverProcAddressQueryResult result;
 CALL(cuGetProcAddress_v2,"cuStreamGetCaptureInfo",&old,11030,2,&result);
 if(!old || result)return 11;
 using V2=CUresult (*)(CUstream,CUstreamCaptureStatus*,cuuint64_t*,CUgraph*,const CUgraphNode**,size_t*);
 cuuint64_t id2=0; CUgraph active2=nullptr;
 CHECK(((V2)old)(s,&state,&id2,&active2,nullptr,nullptr));
 if(active!=active2 || id!=id2)return 12;
 QUERY(cuMemsetD8Async,a,0x43,1024,s);
 QUERY(cuStreamEndCapture,s,&graph);
 CUgraphExec exec;
 CALL(cuGraphInstantiateWithFlags,&exec,graph,0);
 QUERY(cuMemsetD8Async,a,0,1024,s);
 QUERY(cuGraphLaunch,exec,s);
 VERIFY_FILL(0x43434343u);
 CALL(cuGraphExecDestroy,exec); CALL(cuGraphDestroy,graph);
 CALL(cuModuleUnload,mod);CALL(cuMemFree_v2,a);CALL(cuMemFree_v2,b);
 CALL(cuEventDestroy_v2,e);CALL(cuStreamDestroy_v2,t);CALL(cuStreamDestroy_v2,s);
 puts("PASS stream numerical checks");
}
