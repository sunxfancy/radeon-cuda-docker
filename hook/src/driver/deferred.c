// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#include "driver_internal.h"
#include "redirect.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <elf.h>
#include <fcntl.h>
#include <unistd.h>
// Opt-in, single-context, PTX for callers enumerating Fatbins.
// Keep an owned copy. Only defer a lookup when the exact entry is present.
#include <pthread.h>
extern int cuCtxGetCurrent(void **);
struct deferred {
    uintptr_t guard[4];
    void *ctx, *mod;
    char *name;
    struct deferred *next;
    unsigned char image[];
};
static struct deferred *list;
static pthread_mutex_t deferred_lock=PTHREAD_MUTEX_INITIALIZER;
static unsigned u32(const unsigned char *p){unsigned v;memcpy(&v,p,4);return v;}
static char *one_entry(unsigned char *b,size_t size){
    static void *lz;
    if(!lz)lz=dlopen("liblz4.so.1",RTLD_NOW|RTLD_GLOBAL);
    int (*decode)(const void*,void*,int,int)=lz?dlsym(lz,"LZ4_decompress_safe"):NULL;
    if(!decode)return NULL;
    char *result=NULL;
    for(size_t i=16;i<size;){
        unsigned char *r=b+i;
        if(size-i<64)goto reject;
        unsigned h=u32(r+4),n=u32(r+8);
        if(h<64 || h>size-i || !n || n>size-i-h || u32(r+12))goto reject;
        if(u32(r)==0x1010001){
            unsigned packed=u32(r+16),raw=u32(r+56);
            if(result || !packed || packed>n || !raw || raw>(8u<<20) || u32(r+60) || !(u32(r+40)&0x2000))goto reject;
            char *text=calloc(1,raw+1);
            if(!text)goto reject;
            if(decode(r+h,text,packed,raw)==(int)raw){
                char *s=strstr(text,"\n.visible .entry ");
                if(s){
                    s+=strlen("\n.visible .entry ");
                    size_t len=strcspn(s," \t(\r\n");
                    if(len && len<4096 && s[len]=='(')result=strndup(s,len);
                }
            }
            free(text);
        }
        i+=h+n;
    }
    return result;
reject:
    free(result);return NULL;
}
int rcd_defer_fat(void **out,const void *data){
    if(!out || !data)return 0;
    void *ctx=NULL;
    if(cuCtxGetCurrent(&ctx)||!ctx)return 0;
    int fd=open("/proc/self/mem",O_RDONLY|O_CLOEXEC);
    if(fd<0)return 0;
    unsigned h[4];uint64_t pos=(uintptr_t)data;
    struct deferred *v=NULL;
    if(!rcd_read_at(fd,pos,h,16))goto done;
    if(h[0]==0x466243b1 && h[1]==1){
        memcpy(&pos,h+2,8);
        if(!rcd_read_at(fd,pos,h,16))goto done;
    }
    if(h[0]!=0xba55ed50 || h[1]!=0x100001 || !h[2] || h[2]>(8u<<20) || h[3])goto done;
    v=calloc(1,sizeof(*v)+16+h[2]);
    if(v && rcd_read_at(fd,pos,v->image,16+h[2])){
        pthread_mutex_lock(&deferred_lock);
        v->name=one_entry(v->image,16+h[2]);
        if(v->name){v->ctx=ctx;v->next=list;list=v;*out=v;}
        pthread_mutex_unlock(&deferred_lock);
    }
done:
    close(fd);
    if(v && v->name)return 1;
    free(v);return 0;
}
static struct deferred *resolve_deferred(void *key){
    for(struct deferred *v=list;v;v=v->next)if(v==key)return v;
    return NULL;
}
static int ensure_module(struct deferred *v){
    void *ctx=NULL;
    if(cuCtxGetCurrent(&ctx)||ctx!=v->ctx)return 201;
    if(v->mod)return 0;
    char *ptx=NULL;
    int rc=rcd_convert(v->image,0,&ptx,NULL,NULL)==1?REAL(cuModuleLoadData)(&v->mod,ptx):200;
    free(ptx);return rc;
}
int cuModuleGetGlobal_v2(uint64_t *ptr,size_t *bytes,void *mod,const char *name){
    pthread_mutex_lock(&deferred_lock);
    struct deferred *v=resolve_deferred(mod);
    int rc=v?ensure_module(v):0;
    if(!rc)rc=REAL(cuModuleGetGlobal_v2)(ptr,bytes,v?v->mod:mod,name);
    pthread_mutex_unlock(&deferred_lock);
    return rc;
}
struct lazy_kernel {
    uintptr_t guard[2];
    struct deferred *owner;
    char *name;
    void *fn;
    int regs;
    struct lazy_kernel *next;
};
static struct lazy_kernel *kernels;
static struct lazy_kernel *find_kernel(void *h){
    for(struct lazy_kernel *k=kernels;k;k=k->next)if(k==h)return k;
    return NULL;
}
static int sm80_registers(const unsigned char *,const char *);
int cuModuleGetFunction(void **fn,void *mod,const char *name){
    pthread_mutex_lock(&deferred_lock);
    struct deferred *v=resolve_deferred(mod);
    int rc=500;
    if(v && fn && name && *name){
        struct lazy_kernel *k=kernels;
        while(k && (k->owner!=v || strcmp(k->name,name)))k=k->next;
        if(!k){
            int regs=sm80_registers(v->image,name);
            if(regs){
                k=calloc(1,sizeof(*k));
                if(k && !(k->name=strdup(name))){free(k);k=NULL;}
                if(k){k->owner=v;k->regs=regs;k->next=kernels;kernels=k;}
                else rc=2;
            }
        }
        if(k){*fn=k;rc=0;}
        else if(rc!=2){
            rc=ensure_module(v);
            if(!rc)rc=REAL(cuModuleGetFunction)(fn,v->mod,name);
            if(!rc && fn)rcd_remember_function(*fn);
        }
    }
    pthread_mutex_unlock(&deferred_lock);
    if(v)return rc;
    rc=REAL(cuModuleGetFunction)(fn,mod,name);
    if(!rc && fn)rcd_remember_function(*fn);
    return rc;
}

int cuModuleUnload(void *mod){
    pthread_mutex_lock(&deferred_lock);
    struct deferred **p=&list;
    while(*p && *p!=mod)p=&(*p)->next;
    struct deferred *v=*p;
    if(v){
        *p=v->next;
        struct lazy_kernel **cursor=&kernels;
        while(*cursor){
            struct lazy_kernel *k=*cursor;
            if(k->owner==v){*cursor=k->next;free(k->name);free(k);}
            else cursor=&k->next;
        }
    }
    pthread_mutex_unlock(&deferred_lock);
    if(!v)return REAL(cuModuleUnload)(mod);
    int rc=v->mod?REAL(cuModuleUnload)(v->mod):0;
    free(v->name);free(v);return rc;
}
static int resolve_fn(void **fn,const char *api){
    // A failed library lookup may leave a null function. Do not let the
    // underlying driver dereference it during TensorRT tactic selection.
    if(!fn || !*fn){
        if(getenv("RCD_TRACE_LOAD"))fprintf(stderr,"[rcd] %s null function handle\n",api);
        return 400; // CUDA_ERROR_INVALID_HANDLE
    }
    pthread_mutex_lock(&deferred_lock);
    struct lazy_kernel *k=find_kernel(*fn);
    struct deferred *v=k?k->owner:NULL;
    int rc=0;
    if(v){
        // Restrict experimental profiling to two-stage kernels after stalls
        // with three-stage FP32 implicit GEMM on WSL.
        const char prefix[]="sm80_xmma_fprop_implicit_gemm_";
        if(getenv("RCD_TRT_STAGE2") && !strncmp(k->name,prefix,sizeof(prefix)-1)
           && strstr(k->name,"_f32f32_f32f32_f32_") && !strstr(k->name,"_stage2_")){
            pthread_mutex_unlock(&deferred_lock);
            return 801;
        }
        if(!v->mod)fprintf(stderr,"[rcd] materialize %s %s\n",api,k->name);
        rc=ensure_module(v);
        if(!rc && !k->fn)rc=REAL(cuModuleGetFunction)(&k->fn,v->mod,k->name);
        if(!rc)*fn=k->fn;
    }
    pthread_mutex_unlock(&deferred_lock);
    return rc;
}
#define FUNC(api,decl,args) int api decl {int rc=resolve_fn(&fn,#api);if(rc)return rc; __typeof__(&api) f=REAL(api);return f?f args:801;}
static int sm80_registers(const unsigned char *b,const char *name){
    // All record extents have been checked by one_entry.
    size_t end=16+u32(b+8);
    for(size_t i=16;i<end;){
        const unsigned char *r=b+i;
        unsigned h=u32(r+4),n=u32(r+8);
        i+=h+n;
        if(u32(r)!=0x1010002 || u32(r+28)!=80)continue;
        unsigned len=n;
        const unsigned char *elf=r+h;
        void *storage=NULL;
        int regs=0;
        if(u32(r+40)&0x2000){
            len=u32(r+56);
            if(len>(8u<<20)||!len||u32(r+60)||u32(r+16)>n)return 0;
            int (*decode)(const void*,void*,int,int)=dlsym(RTLD_DEFAULT,"LZ4_decompress_safe");
            if(!decode)return 0;
            storage=malloc(len);
            if(!storage)return 0;
            if(decode(elf,storage,u32(r+16),len)!=(int)len)goto done;
            elf=storage;
        }
        Elf64_Ehdr eh;
        if(len<sizeof eh)goto done;
        memcpy(&eh,elf,sizeof eh);
        if(memcmp(elf,ELFMAG,SELFMAG)||eh.e_machine!=EM_CUDA||eh.e_ident[EI_CLASS]!=ELFCLASS64||
           eh.e_shoff>len||eh.e_shentsize!=sizeof(Elf64_Shdr)||eh.e_shnum>(len-eh.e_shoff)/sizeof(Elf64_Shdr)||
           eh.e_shstrndx>=eh.e_shnum)goto done;
        Elf64_Shdr strings,sec;
        memcpy(&strings,elf+eh.e_shoff+eh.e_shstrndx*sizeof sec,sizeof sec);
        if(strings.sh_offset>len||strings.sh_size>len-strings.sh_offset)goto done;
        for(unsigned j=0;j<eh.e_shnum;j++){
            memcpy(&sec,elf+eh.e_shoff+j*sizeof sec,sizeof sec);
            if(sec.sh_name>=strings.sh_size||strings.sh_size-sec.sh_name<strlen(name)+7)continue;
            const char *s=(const char*)elf+strings.sh_offset+sec.sh_name;
            if(!memcmp(s,".text.",6)&&!memcmp(s+6,name,strlen(name)+1)){
                regs=sec.sh_info>>24;
                break;
            }
        }
done:
        free(storage);return regs;
    }
    return 0;
}
int cuFuncGetAttribute(int *p,int a,void *fn){
    if(a==4 && p){
        pthread_mutex_lock(&deferred_lock);
        struct lazy_kernel *k=find_kernel(fn);
        int regs=k?k->regs:0;
        pthread_mutex_unlock(&deferred_lock);
        if(regs){*p=regs;return 0;}
    }
    int rc=resolve_fn(&fn,"cuFuncGetAttribute");
    if(rc)return rc;
    rc=REAL(cuFuncGetAttribute)(p,a,fn);
    
    return rc;
}
FUNC(cuFuncSetAttribute,(void *fn,int a,int n),(fn,a,n))
FUNC(cuLaunchKernel,(void *fn,unsigned x,unsigned y,unsigned z,unsigned a,unsigned b,unsigned c,unsigned sh,void *s,void **p,void **e),(fn,x,y,z,a,b,c,sh,s,p,e))
FUNC(cuLaunchKernelEx,(void *cfg,void *fn,void **p,void **e),(cfg,fn,p,e))
#undef FUNC





// Some WSL HIP devices expose zero alignment. Use the conservative CUDA
// allocation boundary for the SM80 compatibility profile.
int cuDeviceGetAttribute(int *out,int attr,int dev){
    int rc=REAL(cuDeviceGetAttribute)(out,attr,dev);
    if(!rc && out && !*out && (attr==14||attr==30||attr==51))*out=256;
    // CUDA attribute 38 is L2 size in bytes. WSL can report unknown (0).
    // Optional timing-model estimate only for the experimental SM80 profile.
    if(!rc && out && !*out && attr==38 && getenv("RCD_TRT_ESTIMATE_L2"))
        *out=4*1024*1024;
    return rc;
}
