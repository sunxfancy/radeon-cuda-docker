// SPDX-License-Identifier: MPL-2.0
// CUDA runtime interposer paired with the PTX texture lowering in lift.
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <stdio.h>
#include <pthread.h>
#include <stddef.h>

// The base profile also runs non-CUDA executables and Python extensions
// that load libcudart locally. Never force a CUDA major into the process.
static void *runtime_symbol(const char *name) {
    void *symbol = dlsym(RTLD_NEXT, name);
    if (symbol) return symbol;
    const char *libs[] = {"libcudart.so.12", "libcudart.so.13", "libcudart.so.11.0"};
    for (unsigned i=0; i<sizeof(libs)/sizeof(*libs); ++i) {
        void *handle = dlopen(libs[i], RTLD_NOLOAD | RTLD_LAZY);
        if (!handle) continue;
        symbol = dlsym(handle, name);
        dlclose(handle);
        if (symbol) return symbol;
    }
    return NULL;
}
#define CALL(fn, ...) ({ __typeof__(&fn) real_fn=runtime_symbol(#fn); real_fn ? real_fn(__VA_ARGS__) : cudaErrorNotSupported; })


const int rcd_soft_texture_v1 = 1;
struct texture {
    void *data;
    uint32_t pitch, width, height, channels, clamp, linear, depth, normalized;
};
_Static_assert(sizeof(struct texture)==40, "PTX texture layout");
struct array { struct texture image; struct cudaChannelFormatDesc format; int volume; struct array *next; };
struct descriptor {void *device; struct descriptor *next;};
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static struct descriptor *live;
_Static_assert(offsetof(struct texture,normalized)==36, "PTX normalization offset");
_Static_assert(offsetof(struct texture,depth)==32, "PTX layer count offset");

// Driver and graphics APIs can supply opaque array handles. Only interpret
// handles allocated here as our linear-backed descriptors.
static struct array *arrays;
static void remember(struct array *a) {
    pthread_mutex_lock(&lock);
    a->next=arrays;
    arrays=a;
    pthread_mutex_unlock(&lock);
}
static int lookup_array(const void *handle,struct array *copy) {
    pthread_mutex_lock(&lock);
    struct array *a=arrays;
    while(a && a!=handle)a=a->next;
    if(a)*copy=*a;
    pthread_mutex_unlock(&lock);
    return a!=NULL;
}

// SiftGPU passes two just-released bindings to its orientation kernel.
// Keep those descriptors distinct until later bindings retire. Only enable
// this bounded, single-device compatibility policy for that workload.
static void *retired[2];
static unsigned cursor;

cudaError_t cudaMallocPitch(void **out, size_t *pitch, size_t width, size_t height) {
    if (!out || !pitch || !width || !height || width > SIZE_MAX-511) return cudaErrorInvalidValue;
    size_t stride = (width+511) & ~(size_t)511;
    if (height > SIZE_MAX/stride) return cudaErrorInvalidValue;
    cudaError_t rc = CALL(cudaMalloc,out,stride*height);
    if (!rc) *pitch=stride;
    return rc;
}
cudaError_t cudaMemset2D(void *p,size_t pitch,int value,size_t width,size_t height) {
    if (!p || width>pitch || (height && pitch>SIZE_MAX/height)) return cudaErrorInvalidValue;
    for(size_t i=0;i<height;i++){
        cudaError_t rc=CALL(cudaMemset,(char*)p+i*pitch,value,width);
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
    a->image.depth=1;
    a->image.channels=n;
    a->format=*d;
    remember(a);
    *out=(cudaArray_t)a;
    return cudaSuccess;
}
cudaError_t cudaFreeArray(cudaArray_t p) {
    struct array *a=(void*)p;
    if(!a)return cudaSuccess;
    pthread_mutex_lock(&lock);
    struct array **link=&arrays;
    while(*link && *link!=a)link=&(*link)->next;
    if(!*link){
        pthread_mutex_unlock(&lock);
        return cudaErrorInvalidResourceHandle;
    }
    *link=a->next;
    pthread_mutex_unlock(&lock);
    cudaError_t rc=CALL(cudaFree,a->image.data);
    if(!rc)free(a);
    else remember(a);
    return rc;
}
cudaError_t cudaGetChannelDesc(struct cudaChannelFormatDesc *d,cudaArray_const_t p) {
    if(!d || !p)return cudaErrorInvalidValue;
    struct array a;
    if(!lookup_array(p,&a))return cudaErrorInvalidResourceHandle;
    *d=a.format;
    return cudaSuccess;
}
static cudaError_t copy_array(cudaArray_t p,size_t x,size_t y,const void*s,size_t pitch,
                                size_t w,size_t h,enum cudaMemcpyKind k,cudaStream_t stream,int async) {
    struct array a;
    if(!lookup_array(p,&a) || !s || pitch<w || (h && pitch>SIZE_MAX/h))return cudaErrorInvalidValue;
    struct texture t=a.image;
    size_t row=t.width*t.channels*4;
    if(x>row || w>row-x || y>t.height || h>t.height-y)return cudaErrorInvalidValue;
    for(size_t i=0;i<h;i++){
        void *dst=(char*)t.data+(y+i)*t.pitch+x;
        const void *src=(const char*)s+i*pitch;
        cudaError_t rc=async?CALL(cudaMemcpyAsync,dst,src,w,k,stream):CALL(cudaMemcpy,dst,src,w,k);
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
    if(v || d->sRGB || (d->normalizedCoords && r->resType!=cudaResourceTypeArray))return cudaErrorNotSupported;
    if(d->readMode && r->resType!=cudaResourceTypePitch2D)return cudaErrorNotSupported;
    struct texture t={0};
    int volume=0;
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
            struct array a;
            if(!lookup_array(r->res.array.array,&a))return cudaErrorInvalidResourceHandle;
            t=a.image;
            volume=a.volume;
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
            t=(struct texture){p->devPtr,p->pitchInBytes,p->width,p->height,n,0,0,1,0};
        }
        if(volume){
            // For tex.3d use two bits per axis (wrap, clamp, mirror, border).
            t.normalized=d->normalizedCoords!=0;
            for(unsigned i=0;i<3;i++){
                unsigned mode=d->addressMode[i];
                if(mode>cudaAddressModeBorder)return cudaErrorNotSupported;
                if(!t.normalized && (mode==cudaAddressModeWrap || mode==cudaAddressModeMirror))
                    mode=cudaAddressModeClamp;
                if(mode==cudaAddressModeBorder)
                    for(int k=0;k<4;k++)if(d->borderColor[k]!=0)return cudaErrorNotSupported;
                t.clamp|=mode<<(2*i);
            }
        }else{
            if(d->normalizedCoords)return cudaErrorNotSupported;
            if(d->addressMode[0]!=d->addressMode[1] ||
               (d->addressMode[0]!=cudaAddressModeBorder && d->addressMode[0]!=cudaAddressModeClamp &&
                d->addressMode[0]!=cudaAddressModeWrap))
                return cudaErrorNotSupported;
            // CUDA treats wrap on unnormalized coordinates as clamp.
            t.clamp=d->addressMode[0]!=cudaAddressModeBorder;
            if(!t.clamp)for(int i=0;i<4;i++)if(d->borderColor[i]!=0)return cudaErrorNotSupported;
        }
        t.linear=d->filterMode==cudaFilterModeLinear;
    }else return cudaErrorNotSupported;

    if(!t.data)return cudaErrorInvalidValue;
    void *device=NULL;
    cudaError_t rc=CALL(cudaMalloc,&device,sizeof(t));
    if(rc)return rc;
    rc=CALL(cudaMemcpy,device,&t,sizeof(t),cudaMemcpyHostToDevice);
    if(rc){CALL(cudaFree,device);return rc;}
    struct descriptor *node=malloc(sizeof(*node));
    if(!node){CALL(cudaFree,device);return cudaErrorMemoryAllocation;}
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
    return p?CALL(cudaFree,p):cudaSuccess;
}

// Conservative per-axis limit for linear-backed volumes and layered textures.
#define LAYER_LIMIT 2048
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *prop,int device) {
    cudaError_t rc=CALL(cudaGetDeviceProperties_v2,prop,device);
    if(!rc) {
        for(int i=0;i<3;i++){
            if(prop->maxTexture3D[i]<=0 || prop->maxTexture3D[i]>LAYER_LIMIT)
                prop->maxTexture3D[i]=LAYER_LIMIT;
            if(prop->maxTexture2DLayered[i]<=0 || prop->maxTexture2DLayered[i]>LAYER_LIMIT)
                prop->maxTexture2DLayered[i]=LAYER_LIMIT;
        }
    }
    return rc;
}

cudaError_t cudaMalloc3D(struct cudaPitchedPtr *p,struct cudaExtent e) {
    if(!p || !e.depth || e.height>SIZE_MAX/e.depth)return cudaErrorInvalidValue;
    cudaError_t rc=cudaMallocPitch(&p->ptr,&p->pitch,e.width,e.height*e.depth);
    if(!rc){p->xsize=e.width;p->ysize=e.height;}
    return rc;
}
cudaError_t cudaMalloc3DArray(cudaArray_t *out,const struct cudaChannelFormatDesc *d,
                              struct cudaExtent e,unsigned flags) {
    if(!e.depth)return cudaMallocArray(out,d,e.width,e.height,flags);
    if(!out || !d || !e.width || !e.height)return cudaErrorInvalidValue;
    unsigned n=channels(d);
    if((flags && flags!=cudaArrayLayered) || !n || d->f!=cudaChannelFormatKindFloat ||
       e.width>LAYER_LIMIT || e.height>LAYER_LIMIT || e.depth>LAYER_LIMIT)
        return cudaErrorNotSupported;
    struct array *a=calloc(1,sizeof(*a));
    if(!a)return cudaErrorMemoryAllocation;
    size_t pitch;
    cudaError_t rc=cudaMallocPitch(&a->image.data,&pitch,e.width*4*n,e.height*e.depth);
    if(rc){free(a);return rc;}
    a->image=(struct texture){a->image.data,pitch,e.width,e.height,n,0,0,e.depth,0};
    a->volume=!flags;
    a->format=*d;
    remember(a);
    *out=(cudaArray_t)a;
    return cudaSuccess;
}

static int region(struct cudaPitchedPtr p,struct cudaPos pos,struct cudaExtent e) {
    return p.ptr && p.pitch && p.ysize && p.ysize<=SIZE_MAX/p.pitch &&
        pos.z<=SIZE_MAX/(p.pitch*p.ysize) && e.depth<=SIZE_MAX/(p.pitch*p.ysize)-pos.z &&
        pos.y<=p.ysize && e.height<=p.ysize-pos.y &&
        pos.x<=p.pitch && e.width<=p.pitch-pos.x;
}
static cudaError_t fill3(struct cudaPitchedPtr p,int val,struct cudaExtent e,cudaStream_t stream,int async) {
    if(!region(p,(struct cudaPos){0},e))return cudaErrorInvalidValue;
    size_t rows=e.width==p.pitch?e.height:1;
    if(!rows)return cudaSuccess;
    for(size_t z=0;z<e.depth;z++)for(size_t y=0;y<e.height;y+=rows){
        void *dst=(char*)p.ptr+(z*p.ysize+y)*p.pitch;
        cudaError_t r=async?CALL(cudaMemsetAsync,dst,val,e.width*rows,stream):
                            CALL(cudaMemset,dst,val,e.width*rows);
        if(r)return r;
    }
    return cudaSuccess;
}
cudaError_t cudaMemset3D(struct cudaPitchedPtr p,int v,struct cudaExtent e){
    return fill3(p,v,e,NULL,0);
}
cudaError_t cudaMemset3DAsync(struct cudaPitchedPtr p,int v,struct cudaExtent e,cudaStream_t s){
    return fill3(p,v,e,s,1);
}

// Array widths and array x offsets are elements. Pitched x offsets are
// always bytes. Convert once and preserve ysize as the slice stride.
static int endpoint(struct cudaPitchedPtr *p,struct cudaPos *pos,struct array *a,
                    struct cudaExtent e,size_t unit) {
    if(a){
        struct texture t=a->image;
        if(p->ptr || unit!=4*t.channels || pos->x>t.width || e.width>t.width-pos->x ||
           pos->z>t.depth || e.depth>t.depth-pos->z)return 0;
        *p=(struct cudaPitchedPtr){t.data,t.pitch,t.width*unit,t.height};
        pos->x*=unit;
    }
    e.width*=unit;
    if(!region(*p,*pos,e))return 0;
    p->ptr=(char*)p->ptr+(pos->z*p->ysize+pos->y)*p->pitch+pos->x;
    return 1;
}
static cudaError_t copy3(const struct cudaMemcpy3DParms *args,cudaStream_t stream,int async) {
    if(!args)return cudaErrorInvalidValue;
    struct cudaMemcpy3DParms c=*args;
    struct array in,out;
    if((c.srcArray && !lookup_array(c.srcArray,&in)) ||
       (c.dstArray && !lookup_array(c.dstArray,&out)))return cudaErrorInvalidResourceHandle;
    struct array *src=c.srcArray?&in:NULL,*dst=c.dstArray?&out:NULL;
    size_t unit=src?4*src->image.channels:dst?4*dst->image.channels:1;
    struct cudaExtent e=c.extent;
    if(!unit || e.width>SIZE_MAX/unit ||
       !endpoint(&c.srcPtr,&c.srcPos,src,e,unit) ||
       !endpoint(&c.dstPtr,&c.dstPos,dst,e,unit))return cudaErrorInvalidValue;
    size_t w=e.width*unit;
    size_t rows=w==c.srcPtr.pitch && w==c.dstPtr.pitch?e.height:1;
    if(!rows)return cudaSuccess;
    for(size_t z=0;z<e.depth;z++)for(size_t y=0;y<e.height;y+=rows){
        void *d=(char*)c.dstPtr.ptr+(z*c.dstPtr.ysize+y)*c.dstPtr.pitch;
        const void *s=(char*)c.srcPtr.ptr+(z*c.srcPtr.ysize+y)*c.srcPtr.pitch;
        cudaError_t r=async?CALL(cudaMemcpyAsync,d,s,w*rows,c.kind,stream):
                            CALL(cudaMemcpy,d,s,w*rows,c.kind);
        if(r)return r;
    }
    return cudaSuccess;
}
cudaError_t cudaMemcpy3D(const struct cudaMemcpy3DParms *args){return copy3(args,NULL,0);}
cudaError_t cudaMemcpy3DAsync(const struct cudaMemcpy3DParms *args,cudaStream_t stream){
    return copy3(args,stream,1);
}
