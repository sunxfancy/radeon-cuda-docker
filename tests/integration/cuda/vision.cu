// SPDX-License-Identifier: MPL-2.0
// FP32 NCHW inference kernels for torchvision probes.
#define INDEX int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return
extern "C" __global__ void conv(int n,float*y,const float*x,const float*w,const float*b,
 int C,int H,int W,int D,int K,int S,int P,int A,int B,int G){
 INDEX;
 int d=i/A/B%D, batch=i/A/B/D, r=i/B%A*S-P, t=i%B*S-P;
 float sum=b?b[d]:0;
 int span=C/G;
 for(int c=0;c<span;c++)for(int j=0;j<K;j++)for(int k=0;k<K;k++){
    if((unsigned)(r+j)>=H || (unsigned)(t+k)>=W) continue;
    int channel=d/(D/G)*span+c;
    sum+=x[((batch*C+channel)*H+r+j)*W+t+k]*w[((d*span+c)*K+j)*K+k];
 }
 y[i]=sum;
}
extern "C" __global__ void bn(int n,float*y,const float*x,const float*m,const float*v,
 const float*w,const float*b,int C,int spatial,float eps){
 INDEX; int c=i/spatial%C;
 y[i]=(x[i]-m[c])*rsqrtf(v[c]+eps)*w[c]+b[c];
}
extern "C" __global__ void act(int n,float*y,const float*x,int six){
 INDEX; float a=x[i]; y[i]=a<0?0:(six && a>6?6:a);
}
extern "C" __global__ void plusval(int n,float*y,const float*x,const float*z,int len){
 INDEX; y[i]=x[i]+z[i%len];
}
extern "C" __global__ void pool(int n,float*y,const float*x,int H,int W,int A,int B,int K,int S,int P){
 INDEX; int r=i/B%A*S-P,t=i%B*S-P;
 float a=-__int_as_float(0x7f800000);
 for(int j=0;j<K;j++)for(int k=0;k<K;k++)
 if((unsigned)(r+j)<H && (unsigned)(t+k)<W){
   float val=x[(i/A/B*H+r+j)*W+t+k];
   if(val>a || val!=val)a=val;
 }
 y[i]=a;
}
extern "C" __global__ void avg(int n,float*y,const float*x,int len){
 INDEX; float a=0; for(int j=0;j<len;j++)a+=x[i*len+j]; y[i]=a/len;
}
extern "C" __global__ void joinch(int n,float*y,const float*x,int src,int dst,int offset){
 INDEX; y[i/src*dst+offset+i%src]=x[i];
}
