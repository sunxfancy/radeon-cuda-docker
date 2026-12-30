// SPDX-License-Identifier: MPL-2.0
// Optional runtime interposer paired with the PTX texture lowering in lift.
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <pthread.h>

const int rcd_soft_texture_v1 = 1;
struct texture {
    void *data;
    uint32_t pitch, width, height, channels, clamp, linear;
};
_Static_assert(sizeof(struct texture)==32, "PTX texture layout");
struct array { struct texture image; struct cudaChannelFormatDesc format; };
struct descriptor {void *device; struct descriptor *next;};
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static struct descriptor *live;
// SiftGPU passes two just-released bindings to its orientation kernel.
// Keep those descriptors distinct until later bindings retire. Only enable
// this bounded, single-device compatibility policy for that workload.
static void *retired[2];
static unsigned cursor;

cudaError_t cudaMallocPitch(void **out, size_t *pitch, size_t width, size_t height) {
    if (!out || !pitch || !width || !height || width > SIZE_MAX-511) return cudaErrorInvalidValue;
    size_t stride = (width+511) & ~(size_t)511;
    if (height > SIZE_MAX/stride) return cudaErrorInvalidValue;
    cudaError_t rc = cudaMalloc(out,stride*height);
    if (!rc) *pitch=stride;
    return rc;
}
cudaError_t cudaMemset2D(void *p,size_t pitch,int value,size_t width,size_t height) {
    if (!p || width>pitch || (height && pitch>SIZE_MAX/height)) return cudaErrorInvalidValue;
    for(size_t i=0;i<height;i++){
        cudaError_t rc=cudaMemset((char*)p+i*pitch,value,width);
        if(rc)return rc;
    }
    return cudaSuccess;
}
static unsigned channels(const struct cudaChannelFormatDesc *d) {
    if (d->x!=32) return 0;
    if (!d->y && !d->z && !d->w) return 1;
    if (d->y==32 && !d->z && !d->w) return 2;
    return d->y==32 && d->z==32 && d->w==32 ? 4 : 0;
}
cudaError_t cudaMallocArray(cudaArray_t *out,const struct cudaChannelFormatDesc *d,
                            size_t w,size_t h,unsigned flags) {
    if(!out || !d || !w || !h || w>65536 || h>65536) return cudaErrorInvalidValue;
    unsigned n=channels(d);
    if(flags || !n || d->f!=cudaChannelFormatKindFloat) return cudaErrorNotSupported;
    struct array *a=calloc(1,sizeof(*a));
    if(!a)return cudaErrorMemoryAllocation;
    size_t pitch;
    cudaError_t rc=cudaMallocPitch(&a->image.data,&pitch,w*n*4,h);
    if(rc){free(a);return rc;}
    a->image.pitch=pitch;
    a->image.width=w;
    a->image.height=h;
    a->image.channels=n;
    a->format=*d;
    *out=(cudaArray_t)a;
    return cudaSuccess;
}
cudaError_t cudaFreeArray(cudaArray_t p) {
    struct array *a=(void*)p;
    if(!a)return cudaSuccess;
    cudaError_t rc=cudaFree(a->image.data);
    if(!rc)free(a);
    return rc;
}
cudaError_t cudaGetChannelDesc(struct cudaChannelFormatDesc *d,cudaArray_const_t p) {
    if(!d || !p)return cudaErrorInvalidValue;
    *d=((const struct array*)p)->format;
    return cudaSuccess;
}
static cudaError_t copy_array(cudaArray_t p,size_t x,size_t y,const void*s,size_t pitch,
                                size_t w,size_t h,enum cudaMemcpyKind k,cudaStream_t stream,int async) {
    struct array *a=(void*)p;
    if(!a || !s || pitch<w || (h && pitch>SIZE_MAX/h))return cudaErrorInvalidValue;
    struct texture t=a->image;
    size_t row=t.width*t.channels*4;
    if(x>row || w>row-x || y>t.height || h>t.height-y)return cudaErrorInvalidValue;
    for(size_t i=0;i<h;i++){
        void *dst=(char*)t.data+(y+i)*t.pitch+x;
        const void *src=(const char*)s+i*pitch;
        cudaError_t rc=async?cudaMemcpyAsync(dst,src,w,k,stream):cudaMemcpy(dst,src,w,k);
        if(rc)return rc;
    }
    return cudaSuccess;
}
cudaError_t cudaMemcpy2DToArray(cudaArray_t p,size_t x,size_t y,const void*s,size_t pitch,
                                size_t w,size_t h,enum cudaMemcpyKind k) {
    return copy_array(p,x,y,s,pitch,w,h,k,NULL,0);
}
cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t p,size_t x,size_t y,const void*s,size_t pitch,
                                size_t w,size_t h,enum cudaMemcpyKind k,cudaStream_t stream) {
    return copy_array(p,x,y,s,pitch,w,h,k,stream,1);
}
cudaError_t cudaCreateTextureObject(cudaTextureObject_t *out,const struct cudaResourceDesc *r,
                                    const struct cudaTextureDesc *d,const struct cudaResourceViewDesc *v) {
    if(!out || !r || !d)return cudaErrorInvalidValue;
    if(getenv("RCD_TRACE_LOAD"))fprintf(stderr,"[texture] type=%d filter=%d address=%d,%d norm=%d read=%d\n",
        r->resType,d->filterMode,d->addressMode[0],d->addressMode[1],d->normalizedCoords,d->readMode);
    if(v || d->normalizedCoords || d->sRGB)return cudaErrorNotSupported;
    if(d->readMode && r->resType!=cudaResourceTypePitch2D)return cudaErrorNotSupported;
    struct texture t={0};
    if(r->resType==cudaResourceTypeLinear){
        unsigned n=channels(&r->res.linear.desc);
        size_t bytes=r->res.linear.sizeInBytes;
        if(!n || !bytes || bytes>INT32_MAX || bytes%(4*n))return cudaErrorNotSupported;
        t.data=r->res.linear.devPtr;
        t.width=bytes/(4*n);
        t.channels=n;
        t.height=1;
    }else if(r->resType==cudaResourceTypeArray || r->resType==cudaResourceTypePitch2D){
        if(r->resType==cudaResourceTypeArray){
            const struct array *a=(const void*)r->res.array.array;
            if(!a)return cudaErrorInvalidValue;
            t=a->image;
        }else{
            const __typeof__(r->res.pitch2D) *p=&r->res.pitch2D;
            unsigned n=channels(&p->desc);
            // Channel count zero tags normalized single-channel unsigned bytes.
            int byte=d->readMode==cudaReadModeNormalizedFloat &&
                p->desc.f==cudaChannelFormatKindUnsigned && p->desc.x==8 &&
                !p->desc.y && !p->desc.z && !p->desc.w;
            if(!byte && (!n || d->readMode || p->desc.f!=cudaChannelFormatKindFloat))return cudaErrorNotSupported;
            if(!p->width || !p->height || p->width>65536 || p->height>65536 ||
               p->pitchInBytes>UINT32_MAX || p->pitchInBytes<p->width*(byte?1:4*n))return cudaErrorInvalidValue;
            t=(struct texture){p->devPtr,p->pitchInBytes,p->width,p->height,n,0,0};
        }
        if(d->addressMode[0]!=d->addressMode[1] ||
           (d->addressMode[0]!=cudaAddressModeBorder && d->addressMode[0]!=cudaAddressModeClamp &&
            d->addressMode[0]!=cudaAddressModeWrap))
            return cudaErrorNotSupported;
        // CUDA treats wrap on unnormalized coordinates as clamp.
        t.clamp=d->addressMode[0]!=cudaAddressModeBorder;
        if(!t.clamp)for(int i=0;i<4;i++)if(d->borderColor[i]!=0)return cudaErrorNotSupported;
        t.linear=d->filterMode==cudaFilterModeLinear;
    }else return cudaErrorNotSupported;
    if(!t.data)return cudaErrorInvalidValue;
    void *device=NULL;
    cudaError_t rc=cudaMalloc(&device,sizeof(t));
    if(rc)return rc;
    rc=cudaMemcpy(device,&t,sizeof(t),cudaMemcpyHostToDevice);
    if(rc){cudaFree(device);return rc;}
    struct descriptor *node=malloc(sizeof(*node));
    if(!node){cudaFree(device);return cudaErrorMemoryAllocation;}
    pthread_mutex_lock(&lock);
    *node=(struct descriptor){device,live};
    live=node;
    pthread_mutex_unlock(&lock);
    *out=(uintptr_t)device;
    return cudaSuccess;
}
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t t){
    void *p=(void*)(uintptr_t)t;
    pthread_mutex_lock(&lock);
    struct descriptor **link=&live;
    while(*link && (*link)->device!=p)link=&(*link)->next;
    struct descriptor *node=*link;
    if(!node){
        pthread_mutex_unlock(&lock);
        return cudaErrorInvalidResourceHandle;
    }
    *link=node->next;
    free(node);
    const char *sift=getenv("RCD_SIFT_DEFER_TEXTURE");
    if(sift && sift[0]=='1' && !sift[1]){
        void *old=retired[cursor];
        retired[cursor]=p;
        cursor^=1;
        p=old;
    }
    pthread_mutex_unlock(&lock);
    return p?cudaFree(p):cudaSuccess;
}
