// SPDX-License-Identifier: MPL-2.0
#include <cuda_runtime_api.h>
#include <cstdio>
#include <atomic>
#define CHECK(expr) do{auto r=(expr);if(r){printf("FAIL %s %d\n",#expr,int(r));return 1;}}while(0)
static void bump(void *u){++*static_cast<std::atomic<int>*>(u);}
int main(){
    setbuf(stdout,nullptr);
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    unsigned flags=0;
    CHECK(cudaStreamGetFlags(s,&flags));
    if(flags!=cudaStreamNonBlocking)return 2;
    void *mem;
    unsigned data[256]={};
    CHECK(cudaMallocAsync(&mem,sizeof data,s));
    CHECK(cudaMemsetAsync(mem,0x55,sizeof data,s));
    CHECK(cudaMemcpyAsync(data,mem,sizeof data,cudaMemcpyDeviceToHost,s));
    CHECK(cudaFreeAsync(mem,s));
    CHECK(cudaStreamSynchronize(s));
    for(auto x:data)if(x!=0x55555555)return 3;
    puts("PASS runtime ordered alloc, copy and free");
    cudaGraph_t g;
    cudaGraphNode_t root,child;
    std::atomic<int> n{0};
    cudaHostNodeParams params{bump,&n};
    CHECK(cudaGraphCreate(&g,0));
    CHECK(cudaGraphAddEmptyNode(&root,g,nullptr,0));
    CHECK(cudaGraphAddHostNode(&child,g,&root,1,&params));
    cudaGraphExec_t exec;
    CHECK(cudaGraphInstantiateWithFlags(&exec,g,0));
    CHECK(cudaGraphLaunch(exec,s));
    CHECK(cudaLaunchHostFunc(s,bump,&n));
    CHECK(cudaStreamSynchronize(s));
    if(n!=2)return 4;
    CHECK(cudaGraphExecDestroy(exec));CHECK(cudaGraphDestroy(g));
    const char *ename=cudaGetErrorName(cudaErrorNotSupported);
    if(!ename || strcmp(ename,"cudaErrorNotSupported"))return 5;
    CHECK(cudaStreamDestroy(s));
    puts("PASS runtime graph and stream callback");
}
