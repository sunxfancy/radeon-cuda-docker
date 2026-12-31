// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include "specialize.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {unsigned x,y,z;} dim3;
struct wrapper {uint32_t magic, version; const unsigned char *data; void *other;};
struct binding {const void *host; char *name; struct binding *next;};
struct loaded { struct specialization spec; const struct binding *binding; void *context,*module,*function; struct loaded *next; };
struct image {
    struct loaded *loaded;
    void **cookie;
    const void *fat;
    struct binding *bindings;
    struct image *next;
};
static struct image *images;
// Protected by mutex. Flush on registration changes and before freeing bindings.
static struct slot {struct image *im; struct binding *binding;} slots[4096];
static struct binding *lookup(const void *host, struct image **owner){
    uintptr_t key=(uintptr_t)host;
    struct slot *s=&slots[((key>>4)^(key>>16))&4095];
    if(s->binding && s->binding->host==host){
        *owner=s->im;
        return s->binding;
    }
    for(struct image *im=images;im;im=im->next){
        for(struct binding *b=im->bindings;b;b=b->next)if(b->host==host){
            s->im=*owner=im;
            return s->binding=b;
        }
    }
    return NULL;
}
static pthread_once_t once=PTHREAD_ONCE_INIT;
static void *lib;
static int (*current)(void **);
static int (*load)(void**,const void*);
static int (*single)(void**,const void*,const char*,void**,struct specialization*);
static int (*unload)(void*);
static int (*find)(void**,void*,const char*);
static int (*launch)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
static void resolve(void){
    lib=dlopen("libcuda.so.1",RTLD_NOW);
    if(!lib)return;
    current=dlsym(lib,"cuCtxGetCurrent");
    load=dlsym(lib,"cuModuleLoadData");
    if(getenv("RCD_PER_KERNEL"))single=dlsym(lib,"rcdLoadKernel");
    unload=dlsym(lib,"cuModuleUnload");
    find=dlsym(lib,"cuModuleGetFunction");
    launch=dlsym(lib,"cuLaunchKernel");
}
static pthread_mutex_t mutex=PTHREAD_MUTEX_INITIALIZER;
#define NEXT(fn) ((__typeof__(&fn))dlsym(RTLD_NEXT,#fn))
static uint32_t word(const unsigned char *p){uint32_t x;memcpy(&x,p,4);return x;}

// Leave PTX-bearing binaries and unsupported layouts to the normal runtime.
static int eligible(const struct wrapper *w){
    if(!w || w->magic!=0x466243b1 || w->version!=1 || !w->data)return 0;
    const unsigned char *p=w->data;
    if(word(p)!=0xba55ed50 || word(p+4)!=0x100001 || word(p+12))return 0;
    size_t n=word(p+8), i=0;
    if(n>(128u<<20)-16)return 0;
    p+=16;
    const char *probe=getenv("RCD_EXPERIMENTAL_SM90");
    int with_ptx=probe && !strcmp(probe,"1");
    int sm80=0, sm90=0;
    while(i<n){
        if(n-i<64 || (word(p+i)!=0x01010002 && !(with_ptx && word(p+i)==0x01010001)) || word(p+i+12))return 0;
        size_t h=word(p+i+4),len=word(p+i+8);
        if(h<64 || !len || h+len>n-i)return 0;
        if(word(p+i)==0x01010002 && word(p+i+28)==80)sm80++;
        if(word(p+i)==0x01010002 && word(p+i+28)==90)sm90++;
        i+=h+len;
    }
    return sm80==1 || (!sm80 && sm90==1);
}
void **__cudaRegisterFatBinary(void *data){
    void **cookie=NEXT(__cudaRegisterFatBinary)(data);
    if(!cookie || !eligible(data))return cookie;
    struct image *im=calloc(1,sizeof(*im));
    if(!im)return cookie;
    im->cookie=cookie;
    im->fat=((struct wrapper*)data)->data;
    pthread_mutex_lock(&mutex);
    im->next=images; images=im;
    pthread_mutex_unlock(&mutex);
    fprintf(stderr,"[rcd] registered CUDA Fatbin\n");
    return cookie;
}
void __cudaRegisterFunction(void **cookie,const void *host,char *device,const char *name,
                            int limit,void *tid,void *bid,void *dim,void *grid,int *warp){
    NEXT(__cudaRegisterFunction)(cookie,host,device,name,limit,tid,bid,dim,grid,warp);
    if(!name || !host)return;
    pthread_mutex_lock(&mutex);
    for(struct image *im=images;im;im=im->next)if(im->cookie==cookie){
        struct binding *b=calloc(1,sizeof(*b));
        if(b && (b->name=strdup(name))){
            uintptr_t key=(uintptr_t)host;
            slots[((key>>4)^(key>>16))&4095].binding=NULL;
            b->host=host;b->next=im->bindings;im->bindings=b;
        }else free(b);
        break;
    }
    pthread_mutex_unlock(&mutex);
}
void __cudaUnregisterFatBinary(void **cookie){
    pthread_mutex_lock(&mutex);
    struct image **p=&images;
    while(*p && (*p)->cookie!=cookie)p=&(*p)->next;
    if(*p){
        struct image *im=*p;*p=im->next;
        memset(slots,0,sizeof slots);
        while(im->bindings){
            struct binding *b=im->bindings;im->bindings=b->next;free(b->name);free(b);
        }
        // Other contexts own their modules until context destruction.
        void *ctx=NULL;
        // Rust TLS may already be destroyed during process shutdown.
        if(im->loaded && current && !getenv("RCD_CONTEXT_OWNS_MODULES"))current(&ctx);
        while(im->loaded){
            struct loaded *l=im->loaded;im->loaded=l->next;
            if(ctx && ctx==l->context && unload)unload(l->module);
            free(l);
        }
        free(im);
    }
    pthread_mutex_unlock(&mutex);
    NEXT(__cudaUnregisterFatBinary)(cookie);
}

static _Thread_local int last, pending_launch;
int cudaGetLastError(void){
    int e=NEXT(cudaGetLastError)();
    if(last){e=last;last=0;pending_launch=0;}
    return e;
}
int cudaPeekAtLastError(void){return last?last:NEXT(cudaPeekAtLastError)();}

// Some callers ignore a failed launch and read an untouched output after
// synchronization. Only replay unconsumed launch errors in opt-in diagnostics.
int cudaDeviceSynchronize(void){
    int (*sync_device)(void)=NEXT(cudaDeviceSynchronize);
    if(!sync_device)return 801;
    int rc=sync_device();
    if(rc || !pending_launch)return rc;
    int error=pending_launch;
    pending_launch=0;
    return error;
}

static int launch_error(const void *host,int rc){
    last=rc;
    const char *strict=getenv("RCD_STRICT_ERRORS");
    if(strict && !strcmp(strict,"1")){
        pending_launch=rc;
        struct image *im;
        pthread_mutex_lock(&mutex);
        struct binding *b=lookup(host,&im);
        fprintf(stderr,"[rcd] launch failed: %s (error %d)\n",b?b->name:"<unknown>",rc);
        pthread_mutex_unlock(&mutex);
    }
    return rc;
}

static int resolve_function(const void *host,void **args,void **result,const dim3 *grid,int *compact){
    // Resolve the host stub before touching CUDA so unrelated calls pass through.
    pthread_mutex_lock(&mutex);
    struct image *im;
    struct binding *b=lookup(host,&im);
    pthread_mutex_unlock(&mutex);
    if(!b)return -1;

    pthread_once(&once,resolve);
    if(!lib||!current||!load||!find||!launch)return last=801;
    void *ctx=NULL,*fn=NULL;
    if(current(&ctx)||!ctx){
        int (*init)(void*)=dlsym(RTLD_NEXT,"cudaFree");
        if(!init)return last=801;
        int rc=init(NULL);
        if(rc)return last=rc;
        if(current(&ctx)||!ctx)return last=3;
    }
    int rc=0;
    pthread_mutex_lock(&mutex);
    // Registration may have been removed while the runtime initialized.
    b=lookup(host,&im);
    if(!b){pthread_mutex_unlock(&mutex);return last=98;}
    struct loaded *l=im->loaded;
    while(l && (l->context!=ctx || (single && (l->binding!=b || (l->spec.count && (!args || !matches(&l->spec,args)))))))l=l->next;
    if(!l){
        l=calloc(1,sizeof(*l));
        if(!l){pthread_mutex_unlock(&mutex);return last=2;}
        l->binding=b;
        rc=single ? single(&l->module,im->fat,b->name,args,&l->spec) : load(&l->module,im->fat);
        if(rc){free(l);pthread_mutex_unlock(&mutex);return last=rc;}
        l->context=ctx;l->next=im->loaded;im->loaded=l;
    }
    if(grid && l->spec.single_block && (grid->x!=1 || grid->y!=1 || grid->z!=1)){
        pthread_mutex_unlock(&mutex);
        return last=801;
    }
    if(compact)*compact=l->spec.compact_kv;
    // Multi-entry modules can share l across different bindings.
    if(single && l->function)fn=l->function;
    else {
        rc=find(&fn,l->module,b->name);
        if(single && !rc)l->function=fn;
    }
    pthread_mutex_unlock(&mutex);

    *result=fn;
    return rc;
}

static int function_for(const void *host,void **args,void **result,const dim3 *grid){
    return resolve_function(host,args,result,grid,NULL);
}

// Pass cudaStreamPerThread explicitly to the ordinary runtime APIs. The
// provider has working legacy entry points but returns 801 for _ptsz.
static void *per_thread_stream(void *stream){
    return stream?stream:(void *)(uintptr_t)2;
}
int cudaStreamQuery_ptsz(void *stream){
    int (*query)(void *)=dlsym(RTLD_NEXT,"cudaStreamQuery");
    return query?query(per_thread_stream(stream)):(last=801);
}
int cudaEventRecord_ptsz(void *event,void *stream){
    int (*record)(void *,void *)=dlsym(RTLD_NEXT,"cudaEventRecord");
    return record?record(event,per_thread_stream(stream)):(last=801);
}

int cudaLaunchKernel(const void *,dim3,dim3,void **,size_t,void *);
int cudaLaunchKernel_ptsz(const void *,dim3,dim3,void **,size_t,void *);
static int launch_runtime(const void *host,dim3 grid,dim3 block,void **args,size_t shared,void *stream,int ptsz){
    if(shared>UINT32_MAX)return launch_error(host,1);
    void *fn=NULL;
    int compact=0;
    int rc=resolve_function(host,args,&fn,&grid,&compact);
    if(!rc && compact){
        if(shared!=73728 || block.x!=128 || block.y!=1 || block.z!=1)return launch_error(host,1);
        shared=65536;
    }
    if(rc==-1){
        __typeof__(&cudaLaunchKernel) next=ptsz?NEXT(cudaLaunchKernel_ptsz):NEXT(cudaLaunchKernel);
        return next?next(host,grid,block,args,shared,stream):(last=801);
    }
    // cuLaunchKernel has legacy default-stream semantics. Preserve the
    // per-thread default for _ptsz callers via CU_STREAM_PER_THREAD.
    if(ptsz)stream=per_thread_stream(stream);
    if(!rc)rc=launch(fn,grid.x,grid.y,grid.z,block.x,block.y,block.z,(unsigned)shared,stream,args,NULL);
    return rc?launch_error(host,rc):0;
}

int cudaLaunchKernel(const void *host,dim3 grid,dim3 block,void **args,size_t shared,void *stream){
    return launch_runtime(host,grid,block,args,shared,stream,0);
}
int cudaLaunchKernel_ptsz(const void *host,dim3 grid,dim3 block,void **args,size_t shared,void *stream){
    return launch_runtime(host,grid,block,args,shared,stream,1);
}

// CUDA 13 crt/device_functions.h. Compiled stubs cache an opaque handle.
// Use the host stub as our token only for images tracked by this interposer.
static int tracked(const void *host){
    struct image *im;
    pthread_mutex_lock(&mutex);
    int found=lookup(host,&im)!=NULL;
    pthread_mutex_unlock(&mutex);
    return found;
}
int __cudaGetKernel(void **out,const void *host){
    if(out && tracked(host)){*out=(void*)host;return 0;}
    return NEXT(__cudaGetKernel)(out,host);
}
int __cudaLaunchKernel(void *handle,dim3 grid,dim3 block,void **args,size_t shared,void *stream){
    if(tracked(handle))return cudaLaunchKernel(handle,grid,block,args,shared,stream);
    return NEXT(__cudaLaunchKernel)(handle,grid,block,args,shared,stream);
}

// CUDA 12 cudaFuncAttributes layout. Driver attribute IDs 0..15.
struct runtime_attributes { size_t shared,constant,local; int fields[13]; int reserved[16]; };
// Resolve dynamic shared memory requests through the same per-entry module
// used by cudaLaunchKernel, before libcudart tries loading the full fatbin.
int cudaFuncSetAttribute(const void *host,int attr,int value){
    void *fn=NULL;
    int compact=0;
    int rc=resolve_function(host,NULL,&fn,NULL,&compact);
    if(compact && attr==8 && value==73728)value=65536;
    if(rc==-1)return NEXT(cudaFuncSetAttribute)(host,attr,value);
    if(rc)return last=rc;
    int (*set)(void*,int,int)=dlsym(lib,"cuFuncSetAttribute");
    if(!set)return last=801;
    rc=set(fn,attr,value);
    return rc ? (last=rc) : 0;
}

int cudaFuncGetAttributes(struct runtime_attributes *a,const void *host){
    if(!a)return last=1;
    void *fn=NULL;
    int rc=function_for(host,NULL,&fn,NULL);
    if(rc==-1)return NEXT(cudaFuncGetAttributes)(a,host);
    if(rc)return last=rc;
    int (*get)(int*,int,void*)=dlsym(lib,"cuFuncGetAttribute");
    if(!get)return last=801;
    int v[16]={0};
    for(int i=0;i<16;i++){
        rc=get(&v[i],i,fn);
        if(rc && (i<7 || (rc!=801 && rc!=1)))return last=rc;
    }
    *a=(struct runtime_attributes){v[1],v[2],v[3],{v[0],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11],v[12],v[13],v[15],v[14]},{0}};
    return 0;
}

int cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *n,const void *host,int threads,size_t sh,unsigned flags){
    void *fn=NULL;
    int rc=function_for(host,NULL,&fn,NULL);
    if(rc==-1)return NEXT(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags)(n,host,threads,sh,flags);
    if(rc)return last=rc;
    int (*get)(int*,void*,int,size_t,unsigned)=dlsym(lib,"cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
    if(!get)return last=801;
    rc=get(n,fn,threads,sh,flags);
    if(rc)last=rc;
    return rc;
}
int cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *n,const void *host,int threads,size_t sh){
    return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(n,host,threads,sh,0);
}

int cudaOccupancyAvailableDynamicSMemPerBlock(size_t *out,const void *host,int blocks,int threads){
    if(!out || !host || blocks<=0 || threads<=0)return last=1;
    void *fn=NULL;
    int rc=function_for(host,NULL,&fn,NULL);
    if(rc==-1)return NEXT(cudaOccupancyAvailableDynamicSMemPerBlock)(out,host,blocks,threads);
    if(rc)return last=rc;
    int (*direct)(size_t*,void*,int,int)=dlsym(lib,"cuOccupancyAvailableDynamicSMemPerBlock");
    if(direct){
        rc=direct(out,fn,blocks,threads);
        if(rc!=801){
            if(rc)last=rc;
            return rc;
        }
    }
    // Invert the driver's occupancy curve, including its allocation granularity.
    int (*attr)(int*,int,void*)=dlsym(lib,"cuFuncGetAttribute");
    int (*active)(int*,void*,int,size_t,unsigned)=dlsym(lib,"cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
    if(!attr || !active)return last=801;
    int limit=-1,n=0;
    rc=attr(&limit,8,fn); // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    if(rc)return last=rc;
    if(limit<0)return last=801;
    rc=active(&n,fn,threads,0,0);
    if(rc)return last=rc;
    if(n<blocks)return last=1;
    size_t lo=0,hi=(size_t)limit;
    while(lo<hi){
        size_t mid=lo+(hi-lo+1)/2;
        rc=active(&n,fn,threads,mid,0);
        if(rc)return last=rc;
        if(n>=blocks)lo=mid;
        else hi=mid-1;
    }
    *out=lo;
    return 0;
}
