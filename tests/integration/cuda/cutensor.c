// SPDX-License-Identifier: MPL-2.0
#include <cutensor.h>
#include <cuda_runtime_api.h>
#include <stdio.h>

#define CT(x) do { cutensorStatus_t rc=(x); if(rc){fprintf(stderr,"%s: %s\n",#x,cutensorGetErrorString(rc));return 1;} } while(0)
#define CU(x) do { cudaError_t rc=(x); if(rc){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(rc));return 2;} } while(0)

int main(void) {
    setbuf(stdout,NULL);
    cutensorHandle_t h;
    CT(cutensorCreate(&h));
    cutensorTensorDescriptor_t t;
    int64_t dims[]={16,16};
    CT(cutensorCreateTensorDescriptor(h,&t,2,dims,NULL,CUTENSOR_R_32F,128));
    int32_t a[]={0,2},b[]={2,1},d[]={0,1};
    cutensorOperationDescriptor_t op;
    CT(cutensorCreateContraction(h,&op,t,a,CUTENSOR_OP_IDENTITY,t,b,CUTENSOR_OP_IDENTITY,
            t,d,CUTENSOR_OP_IDENTITY,t,d,CUTENSOR_COMPUTE_DESC_32F));
    cutensorPlanPreference_t pref;
    CT(cutensorCreatePlanPreference(h,&pref,CUTENSOR_ALGO_DEFAULT,CUTENSOR_JIT_MODE_NONE));
    cutensorPlan_t plan;
    CT(cutensorCreatePlan(h,&plan,op,pref,0));
    float A[256],B[256],C[256],D[256],alpha=1;
    for(int i=0;i<256;i++){ A[i]=i%7; B[i]=i%11; C[i]=i%13-6; }
    void *x,*y,*z,*out;
    CU(cudaMalloc(&x,sizeof A));
    CU(cudaMalloc(&y,sizeof B));
    CU(cudaMalloc(&z,sizeof C));
    CU(cudaMalloc(&out,sizeof D));
    CU(cudaMemcpy(x,A,sizeof A,cudaMemcpyHostToDevice));
    CU(cudaMemcpy(y,B,sizeof B,cudaMemcpyHostToDevice));
    for(int separate=0;separate<2;separate++){
        float beta=separate?2:0;
        void *result=separate?out:z;
        CU(cudaMemcpy(z,C,sizeof C,cudaMemcpyHostToDevice));
        CT(cutensorContract(h,plan,&alpha,x,y,&beta,z,result,NULL,0,0));
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(D,result,sizeof D,cudaMemcpyDeviceToHost));
        for(int i=0;i<256;i++){
            float r=beta*C[i];
            for(int k=0;k<16;k++) r+=A[i%16+k*16]*B[k+i/16*16];
            if(D[i]!=r){fprintf(stderr,"mismatch %d: %.3f vs %.3f\n",i,D[i],r);return 3;}
        }
        if(separate){
            CU(cudaMemcpy(D,z,sizeof D,cudaMemcpyDeviceToHost));
            for(int i=0;i<256;i++) if(D[i]!=C[i])return 4;
        }
        printf("PASS cuTENSOR FP32 256/256 beta=%g separate=%d\n",beta,separate);
    }
    CU(cudaFree(out)); CU(cudaFree(z)); CU(cudaFree(y)); CU(cudaFree(x));
    CT(cutensorDestroyPlan(plan));
    CT(cutensorDestroyPlanPreference(pref));
    CT(cutensorDestroyOperationDescriptor(op));
    CT(cutensorDestroyTensorDescriptor(t));
    CT(cutensorDestroy(h));
    return 0;
}
