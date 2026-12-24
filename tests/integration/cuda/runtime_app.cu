// SPDX-License-Identifier: MPL-2.0
#include <cuda_runtime.h>
#include <cstdio>
extern "C" __global__ void store_tid(unsigned *p) {
    p[threadIdx.x] = threadIdx.x;
}
extern "C" __global__ void vector_add(unsigned *p) {
    unsigned i = threadIdx.x;
    p[i] = p[256+i] + p[512+i];
}
#define OK(x) do { cudaError_t rc=(x); if(rc){printf("%s: %d %s\n",#x,rc,cudaGetErrorString(rc));return 1;} }while(0)
int main(){
    unsigned *p, a[768]={};
    for(unsigned i=0;i<256;i++){a[i]=9999;a[256+i]=i;a[512+i]=3*i+1;}
    OK(cudaMalloc(&p,sizeof a));
    OK(cudaMemcpy(p,a,sizeof a,cudaMemcpyHostToDevice));
    cudaStream_t stream;
    OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(int n=0;n<4;n++){
        cudaStream_t active=n<2 ? nullptr : stream;
        if(n%2) vector_add<<<1,256,0,active>>>(p);
        else store_tid<<<1,256,0,active>>>(p);
        OK(cudaGetLastError());
        OK(cudaStreamSynchronize(active));
        OK(cudaMemcpy(a,p,1024,cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<256;i++) if(a[i]!=(n%2 ? 4*i+1 : i))return 2;
        printf("launch %d PASS 256/256 last=%u\n",n,a[255]);
    }
    OK(cudaStreamDestroy(stream));
    OK(cudaFree(p));
}
