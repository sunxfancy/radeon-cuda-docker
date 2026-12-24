// SPDX-License-Identifier: MPL-2.0
#include <stdio.h>
#include <dlfcn.h>
#define CALL(symbol,...) do{int (*fn)()=dlsym(lib,#symbol); if(!fn){puts(dlerror());return 1;} int rc=fn(__VA_ARGS__);if(rc){printf("%s failed %d\n",#symbol,rc);return 1;}}while(0)
int main(){
 setbuf(stdout,NULL);
 void *lib=dlopen("libcudart.so.12",RTLD_NOW);
 if(!lib){puts(dlerror());return 1;}
 int n=0,v=0;
 CALL(cudaRuntimeGetVersion,&v);printf("cudart=%d\n",v);
 CALL(cudaGetDeviceCount,&n);printf("devices=%d\n",n);
 void *p=NULL;unsigned a[256]={0};
 CALL(cudaMalloc,&p,sizeof a);
 CALL(cudaMemset,p,0x57,sizeof a);
 CALL(cudaDeviceSynchronize);
 CALL(cudaMemcpy,a,p,sizeof a,2);
 CALL(cudaFree,p);
 for(int i=0;i<256;i++)if(a[i]!=0x57575757u)return 2;
 puts("cudart memory PASS");
}
