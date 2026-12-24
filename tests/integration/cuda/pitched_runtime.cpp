// SPDX-License-Identifier: MPL-2.0
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#define CHECK(expr) do{auto r=(expr);if(r){printf("FAIL %s %d\n",#expr,r);return 1;}}while(0)
int main(){
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    unsigned char *a,*b,src[256],dst[256];
    CHECK(cudaMalloc((void**)&a,256));
    CHECK(cudaMalloc((void**)&b,256));
    for(int i=0;i<256;i++)src[i]=i;
    CHECK(cudaMemcpy2DAsync(a,32,src,32,32,8,cudaMemcpyHostToDevice,s));
    CHECK(cudaMemset2DAsync(b,32,0x5b,32,8,s));
    cudaMemcpy3DParms p{};
    p.srcPtr={a,32,32,4};p.dstPtr={b,32,32,4};
    p.extent={15,2,2};p.srcPos={2,1,0};p.dstPos={4,2,0};
    p.kind=cudaMemcpyDeviceToDevice;
    CHECK(cudaMemcpy3DAsync(&p,s));
    CHECK(cudaMemcpy2DAsync(dst,32,b,32,32,8,cudaMemcpyDeviceToHost,s));
    CHECK(cudaStreamSynchronize(s));
    for(int i=0;i<256;i++){
        int x=i%32,y=i/32%4;
        if(dst[i]!=(x>=4 && x<19 && y>=2?src[i-34]:0x5b))return 2;
    }
    CHECK(cudaFree(a));CHECK(cudaFree(b));CHECK(cudaStreamDestroy(s));
    puts("PASS libcudart pitched memory 256/256");
}
