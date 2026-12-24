// SPDX-License-Identifier: MPL-2.0
// Qwen2.5 0.5B, FP32, single sequence, head width 64, group size 7.
#define INDEX int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return
extern "C" __global__ void embed(int n,float*y,const float*w,const float*ids){
 INDEX; y[i]=w[(int)ids[i/896]*896+i%896];
}
extern "C" __global__ void rms(int n,float*y,const float*x,const float*w){
 INDEX;
 int start=i*896;
 float sum=0;
 for(int k=0;k<896;k++)sum+=x[start+k]*x[start+k];
 float scale=rsqrtf(sum/896.f+1.e-6f);
 for(int k=0;k<896;k++)y[start+k]=x[start+k]*scale*w[k];
}
extern "C" __global__ void rotate_qkv(int n,float*y,const float*x,const float*b,const float*rot){
 INDEX;
 int col=i%1152,j=col%64;
 float a=x[i]+b[col];
 if(col<1024){
   int shift=j<32?32:-32;
   float other=x[i+shift]+b[col+shift];
   int pos=i/1152*64+j%32;
   a=a*rot[pos]+(j<32?-other:other)*rot[pos+32];
 }
 y[i]=a;
}
extern "C" __global__ void scores(int n,float*y,const float*x,int T){
 INDEX;
 int row=i/T, t=row/14, h=row%14, s=i%T;
 if(s>t){y[i]=-1.e30f;return;}
 const float*q=x+t*1152+h*64;
 const float*k=x+s*1152+896+(h/7)*64;
 float dot=0;
 for(int j=0;j<64;j++)dot+=q[j]*k[j];
 y[i]=dot*0.125f;
}
extern "C" __global__ void soft(int n,float*y,int T){
 INDEX;
 float*row=y+i*T;
 float m=row[0],sum=0;
 for(int j=1;j<T;j++)m=fmaxf(m,row[j]);
 for(int j=0;j<T;j++){float a=expf(row[j]-m);row[j]=a;sum+=a;}
 for(int j=0;j<T;j++)row[j]/=sum;
}
extern "C" __global__ void weighted(int n,float*y,const float*x,const float*p,int T){
 INDEX;
 int row=i/64, col=1024+(row%14/7)*64+i%64;
 float a=0;
 for(int j=0;j<=row/14;j++)a+=p[row*T+j]*x[j*1152+col];
 y[i]=a;
}
extern "C" __global__ void swiglu(int n,float*y,const float*x){
 INDEX; int k=i/4864*9728+i%4864;
 float a=x[k]; y[i]=a/(1.f+expf(-a))*x[k+4864];
}
extern "C" __global__ void residual(int n,float*y,const float*x){
 INDEX; y[i]+=x[i];
}
