// SPDX-License-Identifier: MPL-2.0
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <dlfcn.h>
#include <cstdint>
#define CHECK(expr) do{auto rc=(expr);if(rc){printf("FAIL %s status=%d\n",#expr,int(rc));return 1;}}while(0)
#define LIB(name) auto lib=dlopen(name,RTLD_NOW);if(!lib){puts(dlerror());return 1;}
#define API(name,...) auto name=(int(*)(__VA_ARGS__))dlsym(lib,#name);if(!name){puts(dlerror());return 1;}
static int fft(float *a,float *b){
    LIB("libcufft.so.11")
    API(cufftPlan1d,int*,int,int,int)
    API(cufftExecC2C,int,float*,float*,int)
    API(cufftDestroy,int)
    float data[32]={},out[32]={};
    data[2]=1;
    CHECK(cudaMemcpy(a,data,sizeof data,cudaMemcpyHostToDevice));
    int plan;
    CHECK(cufftPlan1d(&plan,16,0x29,1));
    CHECK(cufftExecC2C(plan,a,b,-1));
    CHECK(cudaMemcpy(out,b,sizeof out,cudaMemcpyDeviceToHost));
    for(int i=0;i<16;i++){
        double x=-2*M_PI*i/16;
        CHECK(!(fabs(out[2*i]-cos(x))<1e-5 && fabs(out[2*i+1]-sin(x))<1e-5));
    }
    CHECK(cufftExecC2C(plan,b,a,1));
    CHECK(cudaMemcpy(out,a,sizeof out,cudaMemcpyDeviceToHost));
    for(int i=0;i<32;i++)CHECK(!(fabs(out[i]-16*data[i])<1e-4));
    CHECK(cufftDestroy(plan));
    puts("PASS cuFFT C2C forward and inverse");
    return 0;
}
static int dense(float *a,float *b,float *c){
    LIB("libcublas.so.12")
    API(cublasCreate_v2,void**)
    API(cublasSgemm_v2,void*,int,int,int,int,int,float*,float*,int,float*,int,float*,float*,int)
    API(cublasDestroy_v2,void*)
    float x[]={1,3,2,4},y[]={2,0,1,3},out[4],one=1,zero=0;
    void *ctx;
    CHECK(cudaMemcpy(a,x,sizeof x,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b,y,sizeof y,cudaMemcpyHostToDevice));
    API(cublasGetPointerMode_v2,void*,int*)
    API(cublasSetPointerMode_v2,void*,int)
    CHECK(cublasCreate_v2(&ctx));
    int mode=-1;
    CHECK(cublasGetPointerMode_v2(ctx,&mode));
    if(mode!=0)return 1;
    CHECK(cublasSetPointerMode_v2(ctx,1));
    if(cublasSetPointerMode_v2(ctx,2)!=7)return 1;
    CHECK(cublasGetPointerMode_v2(ctx,&mode));
    if(mode!=1)return 1;
    CHECK(cublasSetPointerMode_v2(ctx,0));
    puts("PASS cuBLAS pointer modes");
    CHECK(cublasSgemm_v2(ctx,0,0,2,2,2,&one,a,2,b,2,&zero,c,2));
    CHECK(cudaMemcpy(out,c,sizeof out,cudaMemcpyDeviceToHost));
    CHECK(out[0]!=2 || out[1]!=6 || out[2]!=7 || out[3]!=15);
    CHECK(cublasDestroy_v2(ctx));
    puts("PASS cuBLAS SGEMM");
    return 0;
}
static int sparse(float *a,float *b,float *c){
    LIB("libcusparse.so.12")
    API(cusparseCreate,void**)
    API(cusparseCreateConstCoo,void**,int64_t,int64_t,int64_t,void*,void*,void*,int,int,int)
    API(cusparseCreateConstDnMat,void**,int64_t,int64_t,int64_t,void*,int,int)
    API(cusparseCreateDnMat,void**,int64_t,int64_t,int64_t,void*,int,int)
    API(cusparseSpMM_bufferSize,void*,int,int,void*,void*,void*,void*,void*,int,int,size_t*)
    API(cusparseSpMM_preprocess,void*,int,int,void*,void*,void*,void*,void*,int,int,void*)
    API(cusparseSpMM,void*,int,int,void*,void*,void*,void*,void*,int,int,void*)
    API(cusparseDestroySpMat,void*)
    API(cusparseDestroyDnMat,void*)
    API(cusparseDestroy,void*)
    int idx[]={0,1,1,0,0,1};
    float val[]={1,3,4},y[]={2,0,1,3},out[4],one=1,zero=0;
    CHECK(cudaMemcpy(a,idx,sizeof idx,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(a+6,val,sizeof val,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b,y,sizeof y,cudaMemcpyHostToDevice));
    CHECK(cudaMemset(c,0,sizeof out));
    void *ctx,*A,*B,*C,*temp=nullptr;
    CHECK(cusparseCreate(&ctx));
    CHECK(cusparseCreateConstCoo(&A,2,2,3,a,a+3,a+6,2,0,0));
    CHECK(cusparseCreateConstDnMat(&B,2,2,2,b,0,1));
    CHECK(cusparseCreateDnMat(&C,2,2,2,c,0,1));
    size_t bytes=0;
    CHECK(cusparseSpMM_bufferSize(ctx,0,0,&one,A,B,&zero,C,0,0,&bytes));
    CHECK(cudaMalloc(&temp,bytes?bytes:4));
    CHECK(cusparseSpMM_preprocess(ctx,0,0,&one,A,B,&zero,C,0,0,temp));
    CHECK(cusparseSpMM(ctx,0,0,&one,A,B,&zero,C,0,0,temp));
    CHECK(cudaMemcpy(out,c,sizeof out,cudaMemcpyDeviceToHost));
    CHECK(out[0]!=2 || out[1]!=6 || out[2]!=1 || out[3]!=15);
    CHECK(cudaFree(temp));CHECK(cusparseDestroySpMat(A));
    CHECK(cusparseDestroyDnMat(B));CHECK(cusparseDestroyDnMat(C));CHECK(cusparseDestroy(ctx));
    puts("PASS cuSPARSE COO SpMM");
    return 0;
}
int main(int argc,char**argv){
    setbuf(stdout,nullptr);
    if(argc!=2)return 2;
    float *a,*b,*c;
    CHECK(cudaMalloc((void**)&a,256));CHECK(cudaMalloc((void**)&b,256));CHECK(cudaMalloc((void**)&c,256));
    int rc=!strcmp(argv[1],"fft")?fft(a,b):!strcmp(argv[1],"blas")?dense(a,b,c):sparse(a,b,c);
    CHECK(cudaFree(a));CHECK(cudaFree(b));CHECK(cudaFree(c));
    return rc;
}
