// SPDX-License-Identifier: MPL-2.0
#include "dnn_internal.h"
#include <stdlib.h>
#include <pthread.h>
// FP32 cuDNN 2D pooling forward for the pinned single-device runtime.
// MIOpen TransposedPoolingFwd2d fails at launch on WSL gfx1201.
typedef struct { int mode,nan,w[2],pad[2],s[2]; } Pool;
typedef struct { int d[4],s[4]; } Layout;
int cudnnCreatePoolingDescriptor(Ptr *p) {
    if (!p) return 3;
    *p=calloc(1,sizeof(Pool));
    return *p ? 0 : 2;
}
int cudnnDestroyPoolingDescriptor(Ptr p) {free(p);return 0;}
int cudnnSetPoolingNdDescriptor(Ptr p,int mode,int nan,int n,const int *w,const int *pad,const int *s) {
    if (!p || !w || !pad || !s || mode<0 || mode>3 || nan<0 || nan>1) return 3;
    if (n!=2) return 9;
    for(int i=0;i<n;i++) if(w[i]<1 || pad[i]<0 || s[i]<1) return 3;
    *(Pool*)p=(Pool){mode,nan,{w[0],w[1]},{pad[0],pad[1]},{s[0],s[1]}};
    return 0;
}
int cudnnSetPooling2dDescriptor(Ptr p,int mode,int nan,int h,int w,int ph,int pw,int sh,int sw) {
    return cudnnSetPoolingNdDescriptor(p,mode,nan,2,(int[]){h,w},(int[]){ph,pw},(int[]){sh,sw});
}
static const char source[]=
"struct Pool { int mode,nan,w[2],pad[2],s[2]; }; struct Layout { int d[4],s[4]; };"
"extern \"C\" __global__ void pool2d(Pool p,Layout a,Layout b,const float *x,float *y,float alpha,float beta,unsigned total){"
"unsigned t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=total)return;"
"long z=0,o=0;int base[2];"
"for(int j=3;j>=0;j--){int q=t%b.d[j]; t/=b.d[j]; o+=(long)q*b.s[j];"
"if(j>=2)base[j-2]=q*p.s[j-2]-p.pad[j-2];else z+=(long)q*a.s[j];}"
"bool mx=p.mode==0||p.mode==3;float v=mx?-__builtin_inff():0;int count=0;"
"for(int i=0;i<p.w[0];i++)for(int j=0;j<p.w[1];j++){"
"int h=base[0]+i,w=base[1]+j;if(h<0||h>=a.d[2]||w<0||w>=a.d[3])continue;"
"float u=x[z+(long)h*a.s[2]+(long)w*a.s[3]];count++;"
"if(__builtin_isnan(u)){if(p.nan)v=u;continue;}"
"if(mx){if(u>v)v=u;}else v+=u;}"
"if(!mx)v/=p.mode==1?p.w[0]*p.w[1]:count;"
"y[o]=alpha*v+(beta==0?0:beta*y[o]);}"
"extern \"C\" __global__ void add4d(Layout a,Layout b,const float *x,float *y,float alpha,float beta,unsigned total){"
"unsigned t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=total)return;"
"long z=0,o=0;"
"for(int j=3;j>=0;j--){int q=t%b.d[j]; t/=b.d[j]; o+=(long)q*b.s[j]; z+=(long)q*a.s[j];}"
"y[o]=alpha*x[z]+(beta==0?0:beta*y[o]);}";
extern int hiprtcCreateProgram(Ptr*,const char*,const char*,int,Ptr,Ptr);
extern int hiprtcCompileProgram(Ptr,int,const char**);
extern int hiprtcGetCodeSize(Ptr,size_t*);
extern int hiprtcGetCode(Ptr,Ptr);
extern int hiprtcDestroyProgram(Ptr*);
extern int hipModuleLoadData(Ptr*,Ptr);
extern int hipModuleGetFunction(Ptr*,Ptr,const char*);
extern int hipModuleLaunchKernel(Ptr,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,Ptr,Ptr*,Ptr*);
static Ptr pool_fn,add_fn;
static pthread_once_t pool_once=PTHREAD_ONCE_INIT;
static void compile_pool(void){
    Ptr prog=NULL,module=NULL,code=NULL;
    size_t size=0;
    if(hiprtcCreateProgram(&prog,source,"pool.hip",0,NULL,NULL))return;
    if(!hiprtcCompileProgram(prog,0,NULL) && !hiprtcGetCodeSize(prog,&size) &&
       (code=malloc(size)) && !hiprtcGetCode(prog,code) && !hipModuleLoadData(&module,code))
    {
        hipModuleGetFunction(&pool_fn,module,"pool2d");
        hipModuleGetFunction(&add_fn,module,"add4d");
    }
    free(code);
    hiprtcDestroyProgram(&prog);
}
int cudnnPoolingForward(Ptr ctx,Ptr desc,Ptr alpha,Ptr xd,Ptr x,Ptr beta,Ptr yd,Ptr y) {
    Pool *p=desc;
    if(!ctx||!p||!alpha||!beta||!xd||!yd||!x||!y||!p->s[0])return 3;
    Layout a,b;
    int type,n;
    if(cudnnGetTensorNdDescriptor(xd,4,&type,&n,a.d,a.s)||type||n!=4||
       cudnnGetTensorNdDescriptor(yd,4,&type,&n,b.d,b.s)||type||n!=4)return 9;
    unsigned total=1;
    for(int i=0;i<4;i++){
        long expected=a.d[i];
        if(i>=2)expected=(expected+2L*p->pad[i-2]-p->w[i-2])/p->s[i-2]+1;
        if(b.d[i]!=expected||b.d[i]<1||total>2147483647u/b.d[i])return 3;
        total*=b.d[i];
    }
    Ptr stream=NULL;
    int rc=cudnnGetStream(ctx,&stream);
    if(rc)return rc;
    pthread_once(&pool_once,compile_pool);
    if(!pool_fn)return 9;
    Ptr args[]={p,&a,&b,&x,&y,alpha,beta,&total};
    return hipModuleLaunchKernel(pool_fn,(total+255)/256,1,1,256,1,1,0,stream,args,NULL)?8:0;
}


// cuDNN rank-four FP32 broadcast add. Preserve the original strides.
int cudnnAddTensor(Ptr ctx,Ptr alpha,Ptr xd,Ptr x,Ptr beta,Ptr yd,Ptr y){
    Layout a,b;
    int type,n;
    if(!ctx||!alpha||!beta||!xd||!yd||!x||!y)return 3;
    if(cudnnGetTensorNdDescriptor(xd,4,&type,&n,a.d,a.s)||type||n!=4||
       cudnnGetTensorNdDescriptor(yd,4,&type,&n,b.d,b.s)||type||n!=4)return 9;
    unsigned total=1;
    for(int i=0;i<4;i++){
        if((a.d[i]!=1 && a.d[i]!=b.d[i])||b.d[i]<1||total>2147483647u/b.d[i])return 3;
        if(a.d[i]==1) a.s[i]=0;
        total*=b.d[i];
    }
    Ptr stream=NULL;
    int rc=cudnnGetStream(ctx,&stream);
    if(rc)return rc;
    pthread_once(&pool_once,compile_pool);
    if(!add_fn)return 9;
    Ptr args[]={&a,&b,&x,&y,alpha,beta,&total};
    return hipModuleLaunchKernel(add_fn,(total+255)/256,1,1,256,1,1,0,stream,args,NULL)?8:0;
}
