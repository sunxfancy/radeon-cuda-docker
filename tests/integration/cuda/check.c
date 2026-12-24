// SPDX-License-Identifier: MPL-2.0
#include <string.h>
#include <stdio.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#define CU(name,...) do { int (*fn)()=dlsym(lib,#name); if(!fn){puts(dlerror());return 1;} int rc=fn(__VA_ARGS__); if(rc){printf("%s error %d\n",#name,rc);return 1;} }while(0)
int main(int argc,char**argv){
 setbuf(stdout,NULL);
 void *lib=dlopen("libcuda.so.1",RTLD_NOW);
 if(!lib){puts(dlerror());return 1;}
 CU(cuInit,0);
 int count=0;CU(cuDeviceGetCount,&count);
 char name[256]={0}; int dev;
 CU(cuDeviceGet,&dev,0); CU(cuDeviceGetName,name,256,dev);
 printf("devices=%d GPU=%s\n",count,name);
 void *ctx,*mod=NULL,*func=NULL;
 CU(cuDevicePrimaryCtxRetain,&ctx,dev); CU(cuCtxSetCurrent,ctx);
 if(argc!=3) return 3;
 FILE *module=fopen(argv[1],"rb");
 if(!module || fseek(module,0,SEEK_END)) return 3;
 long len=ftell(module);
 if(len<=0 || len>16777216) return 3;
 rewind(module);
 char *blob=calloc(len+1,1);
 if(!blob || fread(blob,1,len,module)!=(size_t)len) return 3;
 fclose(module);
 void *library=NULL; const char *mode=getenv("LOAD_MODE");
 if(mode && !strcmp(mode,"fat")){
     CU(cuModuleLoadFatBinary,&mod,blob);
 } else if(mode && !strcmp(mode,"wrap")){
     struct { unsigned magic,version; void *data,*reserved; } wrapper={0x466243b1,1,blob,NULL};
     CU(cuModuleLoadFatBinary,&mod,&wrapper);
 } else if(mode && !strcmp(mode,"file")){
     CU(cuModuleLoad,&mod,argv[1]);
 } else if(mode && (!strcmp(mode,"lib") || !strcmp(mode,"libfile"))){
     
     if(!strcmp(mode,"lib")) {
         CU(cuLibraryLoadData,&library,blob,NULL,NULL,0,NULL,NULL,0);
     } else {
         CU(cuLibraryLoadFromFile,&library,argv[1],NULL,NULL,0,NULL,NULL,0);
     }
     CU(cuLibraryGetModule,&mod,library); void *kernel=NULL;
     CU(cuLibraryGetKernel,&kernel,library,getenv("ENTRY")?getenv("ENTRY"):"store_tid");
     CU(cuKernelGetFunction,&func,kernel);
 } else if(mode && !strcmp(mode,"ex")){

     CU(cuModuleLoadDataEx,&mod,blob,0,NULL,NULL);
 } else if(mode && (!strcmp(mode,"proc") || !strcmp(mode,"v2"))){
     int (*load)(void**, const void*)=NULL;
     if(!strcmp(mode,"v2")){
         int status=-1;
         CU(cuGetProcAddress_v2,"cuModuleLoadData",&load,12000,(uint64_t)0,&status);
     } else {
         CU(cuGetProcAddress,"cuModuleLoadData",&load,11000,(uint64_t)0);
     }
     if(!load || load(&mod,blob))return 4;
 } else {
     CU(cuModuleLoadData,&mod,blob);
 }
 free(blob); if(!func) CU(cuModuleGetFunction,&func,mod,getenv("ENTRY")?getenv("ENTRY"):"store_tid");
 uint64_t ptr=0; unsigned data[768]={0}, expected[256]; 
 FILE *file=fopen(argv[2],"rb");
 if(!file || fread(expected,4,256,file)!=256) return 3;
 fclose(file);
 for(int i=0;i<256;i++){data[i]=0xDEADBEEF; data[256+i]=i; data[512+i]=3*i+1;}
 CU(cuMemAlloc_v2,&ptr,sizeof data);
 CU(cuMemcpyHtoD_v2,ptr,data,sizeof data);
 uint64_t input_a=ptr+1024,input_b=ptr+2048;
 unsigned limit=193;
 void *single[]={&ptr};
 void *multi[]={&ptr,&input_a,&input_b,&limit};
 void **args=getenv("RCD_TEST_MULTI")?multi:single;
 CU(cuLaunchKernel,func,1,1,1,256,1,1,0,NULL,args,NULL);
 CU(cuCtxSynchronize);
 CU(cuMemcpyDtoH_v2,data,ptr,sizeof data);
 for(int i=0;i<256;i++)if(data[i]!=expected[i]){printf("mismatch %d %u\n",i,data[i]);return 2;}
 printf("PASS 256/256 [%u,%u,...,%u]\n",data[0],data[1],data[255]);
 CU(cuMemFree_v2,ptr); if(library){CU(cuLibraryUnload,library);}
 return 0;
}
