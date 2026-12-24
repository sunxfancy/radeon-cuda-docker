// SPDX-License-Identifier: MPL-2.0
#include <stdio.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#define CU(name,...) do { int (*fn)()=dlsym(lib,#name); if(!fn){puts(dlerror());return 1;} int rc=fn(__VA_ARGS__); if(rc){printf("%s error %d\n",#name,rc);return 1;} }while(0)
int main(int argc,char**argv){
 if(argc!=2){fprintf(stderr,"usage: probe MODULE\n");return 2;}
 setbuf(stdout,NULL);
 void *lib=dlopen("libcuda.so.1",RTLD_NOW);
 if(!lib){puts(dlerror());return 1;}
 CU(cuInit,0);
 int count=0;CU(cuDeviceGetCount,&count);
 char name[256]={0}; int dev;
 CU(cuDeviceGet,&dev,0); CU(cuDeviceGetName,name,256,dev);
 printf("devices=%d GPU=%s\n",count,name);
 void *ctx,*mod,*func;
 CU(cuDevicePrimaryCtxRetain,&ctx,dev); CU(cuCtxSetCurrent,ctx);
 CU(cuModuleLoad,&mod,argv[1]); CU(cuModuleGetFunction,&func,mod,"store_tid");
 uint64_t ptr=0; unsigned data[256]={0};
 CU(cuMemAlloc_v2,&ptr,sizeof data);
 void *args[]={&ptr};
 CU(cuLaunchKernel,func,1,1,1,256,1,1,0,NULL,args,NULL);
 CU(cuCtxSynchronize);
 CU(cuMemcpyDtoH_v2,data,ptr,sizeof data);
 for(int i=0;i<256;i++)if(data[i]!=i){printf("mismatch %d %u\n",i,data[i]);return 2;}
 printf("PASS 256/256 [%u,%u,...,%u]\n",data[0],data[1],data[255]);
 CU(cuMemFree_v2,ptr);
 return 0;
}
