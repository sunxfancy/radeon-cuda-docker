// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#define __CUDA_API_VERSION_INTERNAL
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <string.h>
#include "redirect.h"

// Common driver entry points that ZLUDA still exports as constant 801 stubs.
// Error names and occupancy reuse the audited provider. Managed advice uses HIP.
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

static const char *error_name(CUresult error){
    switch(error){
    case 0: return "CUDA_SUCCESS";
    case 1: return "CUDA_ERROR_INVALID_VALUE";
    case 2: return "CUDA_ERROR_OUT_OF_MEMORY";
    case 3: return "CUDA_ERROR_NOT_INITIALIZED";
    case 4: return "CUDA_ERROR_DEINITIALIZED";
    case 5: return "CUDA_ERROR_PROFILER_DISABLED";
    case 6: return "CUDA_ERROR_PROFILER_NOT_INITIALIZED";
    case 7: return "CUDA_ERROR_PROFILER_ALREADY_STARTED";
    case 8: return "CUDA_ERROR_PROFILER_ALREADY_STOPPED";
    case 34: return "CUDA_ERROR_STUB_LIBRARY";
    case 46: return "CUDA_ERROR_DEVICE_UNAVAILABLE";
    case 100: return "CUDA_ERROR_NO_DEVICE";
    case 101: return "CUDA_ERROR_INVALID_DEVICE";
    case 102: return "CUDA_ERROR_DEVICE_NOT_LICENSED";
    case 200: return "CUDA_ERROR_INVALID_IMAGE";
    case 201: return "CUDA_ERROR_INVALID_CONTEXT";
    case 202: return "CUDA_ERROR_CONTEXT_ALREADY_CURRENT";
    case 205: return "CUDA_ERROR_MAP_FAILED";
    case 206: return "CUDA_ERROR_UNMAP_FAILED";
    case 207: return "CUDA_ERROR_ARRAY_IS_MAPPED";
    case 208: return "CUDA_ERROR_ALREADY_MAPPED";
    case 209: return "CUDA_ERROR_NO_BINARY_FOR_GPU";
    case 210: return "CUDA_ERROR_ALREADY_ACQUIRED";
    case 211: return "CUDA_ERROR_NOT_MAPPED";
    case 212: return "CUDA_ERROR_NOT_MAPPED_AS_ARRAY";
    case 213: return "CUDA_ERROR_NOT_MAPPED_AS_POINTER";
    case 214: return "CUDA_ERROR_ECC_UNCORRECTABLE";
    case 215: return "CUDA_ERROR_UNSUPPORTED_LIMIT";
    case 216: return "CUDA_ERROR_CONTEXT_ALREADY_IN_USE";
    case 217: return "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED";
    case 218: return "CUDA_ERROR_INVALID_PTX";
    case 219: return "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT";
    case 220: return "CUDA_ERROR_NVLINK_UNCORRECTABLE";
    case 221: return "CUDA_ERROR_JIT_COMPILER_NOT_FOUND";
    case 222: return "CUDA_ERROR_UNSUPPORTED_PTX_VERSION";
    case 223: return "CUDA_ERROR_JIT_COMPILATION_DISABLED";
    case 224: return "CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY";
    case 225: return "CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC";
    case 226: return "CUDA_ERROR_CONTAINED";
    case 300: return "CUDA_ERROR_INVALID_SOURCE";
    case 301: return "CUDA_ERROR_FILE_NOT_FOUND";
    case 302: return "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND";
    case 303: return "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED";
    case 304: return "CUDA_ERROR_OPERATING_SYSTEM";
    case 400: return "CUDA_ERROR_INVALID_HANDLE";
    case 401: return "CUDA_ERROR_ILLEGAL_STATE";
    case 402: return "CUDA_ERROR_LOSSY_QUERY";
    case 500: return "CUDA_ERROR_NOT_FOUND";
    case 600: return "CUDA_ERROR_NOT_READY";
    case 700: return "CUDA_ERROR_ILLEGAL_ADDRESS";
    case 701: return "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES";
    case 702: return "CUDA_ERROR_LAUNCH_TIMEOUT";
    case 703: return "CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING";
    case 704: return "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED";
    case 705: return "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED";
    case 708: return "CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE";
    case 709: return "CUDA_ERROR_CONTEXT_IS_DESTROYED";
    case 710: return "CUDA_ERROR_ASSERT";
    case 711: return "CUDA_ERROR_TOO_MANY_PEERS";
    case 712: return "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED";
    case 713: return "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED";
    case 714: return "CUDA_ERROR_HARDWARE_STACK_ERROR";
    case 715: return "CUDA_ERROR_ILLEGAL_INSTRUCTION";
    case 716: return "CUDA_ERROR_MISALIGNED_ADDRESS";
    case 717: return "CUDA_ERROR_INVALID_ADDRESS_SPACE";
    case 718: return "CUDA_ERROR_INVALID_PC";
    case 719: return "CUDA_ERROR_LAUNCH_FAILED";
    case 720: return "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE";
    case 721: return "CUDA_ERROR_TENSOR_MEMORY_LEAK";
    case 800: return "CUDA_ERROR_NOT_PERMITTED";
    case 801: return "CUDA_ERROR_NOT_SUPPORTED";
    case 802: return "CUDA_ERROR_SYSTEM_NOT_READY";
    case 803: return "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH";
    case 804: return "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE";
    case 805: return "CUDA_ERROR_MPS_CONNECTION_FAILED";
    case 806: return "CUDA_ERROR_MPS_RPC_FAILURE";
    case 807: return "CUDA_ERROR_MPS_SERVER_NOT_READY";
    case 808: return "CUDA_ERROR_MPS_MAX_CLIENTS_REACHED";
    case 809: return "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED";
    case 810: return "CUDA_ERROR_MPS_CLIENT_TERMINATED";
    case 811: return "CUDA_ERROR_CDP_NOT_SUPPORTED";
    case 812: return "CUDA_ERROR_CDP_VERSION_MISMATCH";
    case 900: return "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED";
    case 901: return "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED";
    case 902: return "CUDA_ERROR_STREAM_CAPTURE_MERGE";
    case 903: return "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED";
    case 904: return "CUDA_ERROR_STREAM_CAPTURE_UNJOINED";
    case 905: return "CUDA_ERROR_STREAM_CAPTURE_ISOLATION";
    case 906: return "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT";
    case 907: return "CUDA_ERROR_CAPTURED_EVENT";
    case 908: return "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD";
    case 909: return "CUDA_ERROR_TIMEOUT";
    case 910: return "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE";
    case 911: return "CUDA_ERROR_EXTERNAL_DEVICE";
    case 912: return "CUDA_ERROR_INVALID_CLUSTER_SIZE";
    case 913: return "CUDA_ERROR_FUNCTION_NOT_LOADED";
    case 914: return "CUDA_ERROR_INVALID_RESOURCE_TYPE";
    case 915: return "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION";
    case 916: return "CUDA_ERROR_KEY_ROTATION";
    case 999: return "CUDA_ERROR_UNKNOWN";
    default: return NULL;
    }
}

CUresult cuGetErrorName(CUresult error,const char **pStr){
    KEEP(cuGetErrorName,(error,pStr));
    if(!pStr)return CUDA_ERROR_INVALID_VALUE;
    const char *name=error_name(error);
    *pStr=name;
    return name?CUDA_SUCCESS:CUDA_ERROR_INVALID_VALUE;
}

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks,CUfunction func,int blockSize,size_t dynamicSMemSize){
    KEEP(cuOccupancyMaxActiveBlocksPerMultiprocessor,(numBlocks,func,blockSize,dynamicSMemSize));
    __typeof__(&cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags) with=
        dlsym(RTLD_NEXT,"cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
    return with?with(numBlocks,func,blockSize,dynamicSMemSize,0):CUDA_ERROR_NOT_SUPPORTED;
}

static int advise_device(CUmemLocation loc,int *device){
    if(loc.type==CU_MEM_LOCATION_TYPE_DEVICE){*device=loc.id;return 1;}
    if(loc.type==CU_MEM_LOCATION_TYPE_HOST){*device=CU_DEVICE_CPU;return 1;}
    return 0;
}
static CUresult advise(CUdeviceptr ptr,size_t n,CUmem_advise advice,int device){
    if(!ptr || !n || advice<CU_MEM_ADVISE_SET_READ_MOSTLY || advice>CU_MEM_ADVISE_UNSET_ACCESSED_BY)
        return CUDA_ERROR_INVALID_VALUE;
    int (*fn)(const void*,size_t,int,int)=hip_symbol("hipMemAdvise");
    return fn?hip_status(fn((const void*)(uintptr_t)ptr,n,(int)advice,device)):CUDA_ERROR_NOT_SUPPORTED;
}
CUresult cuMemAdvise(CUdeviceptr ptr,size_t n,CUmem_advise advice,CUdevice device){
    KEEP(cuMemAdvise,(ptr,n,advice,device));
    return advise(ptr,n,advice,device);
}
CUresult cuMemAdvise_v2(CUdeviceptr ptr,size_t n,CUmem_advise advice,CUmemLocation loc){
    KEEP(cuMemAdvise_v2,(ptr,n,advice,loc));
    int device=0;
    if(!advise_device(loc,&device))return CUDA_ERROR_NOT_SUPPORTED;
    return advise(ptr,n,advice,device);
}

void common_redirect(const char *name,void **p,int version,uint64_t flags){
    if(!name || !p || version>12080 || flags>2 || !stub801(*p))return;
    if(!strcmp(name,"cuGetErrorName")){*p=(void*)cuGetErrorName;return;}
    if(!strcmp(name,"cuOccupancyMaxActiveBlocksPerMultiprocessor")){
        *p=(void*)cuOccupancyMaxActiveBlocksPerMultiprocessor;return;
    }
    if(!strcmp(name,"cuMemAdvise") && version>=8000){
        *p=version>=12020?(void*)cuMemAdvise_v2:(void*)cuMemAdvise;
    }
}
#undef KEEP
