// SPDX-License-Identifier: MPL-2.0
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CUDA(call) do { cudaError_t rc=(call); if(rc){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(rc)); exit(1);} } while(0)
constexpr int W=7, H=5, D=3, N=512;
template<class T> __global__ void sample(cudaTextureObject_t tex, const float3 *points, float4 *out) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    float3 p=points[i];
    T value=tex3D<T>(tex,p.x,p.y,p.z);
    if constexpr(sizeof(T)==4) out[i]=make_float4(value,0,0,0);
    else if constexpr(sizeof(T)==8) out[i]=make_float4(value.x,value.y,0,0);
    else out[i]=value;
}

int address(int i,int n,cudaTextureAddressMode mode) {
    if(i>=0 && i<n)return i;
    if(mode==cudaAddressModeBorder)return -1;
    if(mode==cudaAddressModeClamp)return i<0?0:n-1;
    int k=(i%(2*n)+2*n)%(2*n);
    if(k<n)return k;
    return mode==cudaAddressModeWrap?k-n:2*n-1-k;
}

template<class T> int check(){
    float4 data[D][H][W], out[N];
    T packed[D][H][W];
    float3 points[N], *gpu_points;
    float4 *gpu_out;
    for(int z=0;z<D;z++)for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        float4 v=make_float4(x+3*y+7*z,x*y*z,2*z-y,1);
        if constexpr(sizeof(T)==4) {
            packed[z][y][x]=v.x;
            v.y=v.z=v.w=0;
        } else if constexpr(sizeof(T)==8) {
            packed[z][y][x]=make_float2(v.x,v.y);
            v.z=v.w=0;
        } else packed[z][y][x]=v;
        data[z][y][x]=v;
    }
    cudaArray_t array;
    auto channel=cudaCreateChannelDesc<T>();
    auto extent=make_cudaExtent(W,H,D);
    CUDA(cudaMalloc3DArray(&array,&channel,extent));
    cudaMemcpy3DParms cp={};
    cp.srcPtr=make_cudaPitchedPtr(packed,W*sizeof(T),W*sizeof(T),H);
    cp.dstArray=array;
    cp.extent=extent;
    cp.kind=cudaMemcpyHostToDevice;
    CUDA(cudaMemcpy3D(&cp));
    CUDA(cudaMalloc(&gpu_points,sizeof(points)));
    CUDA(cudaMalloc(&gpu_out,sizeof(out)));
    cudaResourceDesc resource={};
    resource.resType=cudaResourceTypeArray;
    resource.res.array.array=array;
    float worst=0;
    for(int mode=0;mode<6;mode++)for(int linear=0;linear<2;linear++){
        cudaTextureDesc cfg={};
        cfg.normalizedCoords=mode>=2;
        cfg.filterMode=linear?cudaFilterModeLinear:cudaFilterModePoint;
        cfg.addressMode[0]=mode==0?cudaAddressModeClamp:mode==1?cudaAddressModeBorder:
            static_cast<cudaTextureAddressMode>(mode-2);
        cfg.addressMode[1]=mode==5?cudaAddressModeMirror:cfg.addressMode[0];
        cfg.addressMode[2]=mode==5?cudaAddressModeWrap:cfg.addressMode[0];
        cudaTextureObject_t tex;
        CUDA(cudaCreateTextureObject(&tex,&resource,&cfg,nullptr));
        for(int i=0;i<N;i++){
            float x=((i*17)%121-32)/8.f, y=((i*11)%91-22)/8.f, z=((i*5)%67-19)/8.f;
            points[i]=cfg.normalizedCoords?make_float3(x/W,y/H,z/D):make_float3(x,y,z);
        }
        CUDA(cudaMemcpy(gpu_points,points,sizeof(points),cudaMemcpyHostToDevice));
        sample<T><<<4,128>>>(tex,gpu_points,gpu_out);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(out,gpu_out,sizeof(out),cudaMemcpyDeviceToHost));
        for(int i=0;i<N;i++){
            float3 p=points[i];
            float pos[]={p.x,p.y,p.z};
            int dim[]={W,H,D}, base[3];
            float f[3];
            for(int j=0;j<3;j++){
                float u=pos[j]*(cfg.normalizedCoords?dim[j]:1)-(linear?0.5f:0);
                base[j]=floorf(u);
                f[j]=linear?u-base[j]:0;
            }
            float4 ref={};
            for(int t=0;t<8;t++){
                int idx[3]; float w=1;
                for(int j=0;j<3;j++){
                    int side=(t>>j)&1;
                    idx[j]=address(base[j]+side,dim[j],cfg.addressMode[j]);
                    w*=side?f[j]:1-f[j];
                }
                if(idx[0]<0 || idx[1]<0 || idx[2]<0)continue;
                float4 v=data[idx[2]][idx[1]][idx[0]];
                ref.x+=w*v.x; ref.y+=w*v.y; ref.z+=w*v.z; ref.w+=w*v.w;
            }
            float4 v=out[i];
            float delta[]={v.x-ref.x,v.y-ref.y,v.z-ref.z,v.w-ref.w};
            for(float e:delta){
                if(!std::isfinite(e)||fabsf(e)>2e-5f){
                    fprintf(stderr,"mode=%d linear=%d i=%d delta=%g got=%g expected=%g\n",mode,linear,i,e,v.x,ref.x);
                    return 1;
                }
                worst=fmaxf(worst,fabsf(e));
            }
        }
        CUDA(cudaDestroyTextureObject(tex));
    }
    CUDA(cudaFreeArray(array));
    CUDA(cudaFree(gpu_points));
    CUDA(cudaFree(gpu_out));
    printf("tex3D: %d samples, %zu channels, max abs error %g\n",N*12,sizeof(T)/4,worst);
    return 0;
}

int main(){
    return check<float>() || check<float2>() || check<float4>();
}
