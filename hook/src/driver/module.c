// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <errno.h>
#include "specialize.h"
#include "driver_internal.h"
#include "redirect.h"

// ELF64 CUDA module interposer. Keep unrelated symbols in the ZLUDA dependency.
#define LIMIT (16u<<20)
#define BAD_IMAGE 200
int rcd_read_at(int fd, uint64_t off, void *buf, size_t n) {
    return pread(fd,buf,n,(off_t)off)==(ssize_t)n;
}

// CUDA's data APIs provide no buffer length. Read the section table through
// /proc/self/mem rather than dereferencing offsets from untrusted headers.
int rcd_convert(const void *input, int file, char **result, const char *kernel,struct specialization *spec) {
    int fd=file ? open(input,O_RDONLY|O_CLOEXEC|O_NONBLOCK) :
                  open("/proc/self/mem",O_RDONLY|O_CLOEXEC);
    if(fd<0) return file ? 0 : -1;
    uint64_t base=file ? 0 : (uintptr_t)input;
    Elf64_Ehdr h; size_t n;
    int rc=0;
    char *buf=NULL;
    struct {uint32_t magic; uint16_t version,header; uint64_t size;} fat;
    if(!rcd_read_at(fd,base,&fat,sizeof fat))goto out;
    // __fatBinC_Wrapper_t v1 embeds the address of the actual Fatbin.
    if(!file && fat.magic==0x466243b1 && fat.version==1 && !fat.header){
        base=fat.size;
        if(!rcd_read_at(fd,base,&fat,sizeof fat))goto out;
    }
    if(fat.magic==0xba55ed50 && fat.version==1 && fat.header==16){
        rc=-1;
        if(!fat.size || fat.size>(128u<<20)-16)goto out;
        if(fat.size>LIMIT-16)fprintf(stderr,"[rcd] large fatbin %llu bytes\n",(unsigned long long)fat.size);
        n=16+fat.size;
        buf=malloc(n);
        if(!buf || !rcd_read_at(fd,base,buf,n)) goto out;
        goto translate;
    }
    if(!rcd_read_at(fd,base,&h,sizeof h) || memcmp(h.e_ident,ELFMAG,SELFMAG) ||
       h.e_machine!=EM_CUDA || h.e_ident[EI_CLASS]!=ELFCLASS64 ||
       h.e_ident[EI_DATA]!=ELFDATA2LSB) goto out;
    // SM86 is opt-in and file-scoped. Do not claim to recover every entry
    // of a large application CUBIN or interpret SM86 with the SM80 decoder.
    unsigned sm=(h.e_flags>>(h.e_ident[EI_ABIVERSION]==8 ? 8 : 0))&255;
    if(file && sm==86){
        const char *path=getenv("RCD_SM86_FILE"),*entries=getenv("RCD_SM86_ENTRIES");
        if(!path || strcmp(path,input) || !entries || !*entries)goto out;
        struct stat image;
        rc=-1;
        if(strlen(entries)>4096 || fstat(fd,&image) || !S_ISREG(image.st_mode) ||
           image.st_size<64 || image.st_size>(128u<<20))goto out;
        n=image.st_size;
        buf=malloc(n);
        if(!buf || !rcd_read_at(fd,0,buf,n))goto out;
        kernel=entries;
        goto translate;
    }
    if(sm!=80 && sm!=90)goto out;
    rc=-1;
    if(!h.e_shnum || h.e_shentsize!=sizeof(Elf64_Shdr) || h.e_shoff>LIMIT ||
       h.e_shstrndx>=h.e_shnum) goto out;
    n=h.e_shoff+h.e_shnum*sizeof(Elf64_Shdr);
    if(n>LIMIT) goto out;
    Elf64_Shdr *sh=malloc(h.e_shnum*sizeof(*sh));
    if(!sh) goto out;
    if(!rcd_read_at(fd,base+h.e_shoff,sh,h.e_shnum*sizeof(*sh))) {free(sh);goto out;}
    for(int i=0;i<h.e_shnum;i++){
        if(sh[i].sh_type==SHT_NOBITS) continue;
        if(sh[i].sh_offset>LIMIT || sh[i].sh_size>LIMIT-sh[i].sh_offset){free(sh);goto out;}
        size_t end=sh[i].sh_offset+sh[i].sh_size;
        if(end>n) n=end;
    }
    if(h.e_phoff>LIMIT || (uint64_t)h.e_phnum*h.e_phentsize>LIMIT-h.e_phoff){free(sh);goto out;}
    size_t pend=h.e_phoff+(size_t)h.e_phnum*h.e_phentsize;
    if(pend>n)n=pend;
    Elf64_Shdr names=sh[h.e_shstrndx];
    buf=malloc(n);
    if(!buf || names.sh_type!=SHT_STRTAB || !rcd_read_at(fd,base,buf,n)){free(sh);goto out;}
    for(int i=0;i<h.e_shnum;i++){
        size_t k=sh[i].sh_name;
        if(k>=names.sh_size){free(sh);goto out;}
        char *s=buf+names.sh_offset+k;
        if(!memchr(s,0,names.sh_size-k)){free(sh);goto out;}
        if(strstr(s,".ptx") || strstr(s,"fatbin")) {free(sh);rc=0;goto out;}
    }
    free(sh);
translate: ;
    int t=memfd_create("rcd-module",MFD_CLOEXEC);
    if(t<0)goto out;
    if(write(t,buf,n)!=(ssize_t)n) goto done;
    char *normal[]={"/hook/bin/rcd-het","--worker","--memfd",(char*)kernel,NULL};
    char *noble[]={
        "/rcd/noble/ld-linux-x86-64.so.2",
        "--library-path",
        "/rcd/noble","/hook/bin/rcd-het","--worker","--memfd",(char*)kernel,NULL};
    char **argv=access(noble[0],X_OK)==0 ? noble : normal;
    char *env[16]={"PATH=/hook/bin:/usr/bin:/bin","HOME=/tmp","LC_ALL=C.UTF-8"};
    char selection[64]="RCD_SPECIALIZE=";
    if(spec && spec->count){
        for(int i=0;i<spec->count;i++)
            sprintf(selection+15+2*i,"%02x",spec->values[i]);
        env[3]=selection;
    }
#if defined(RCD_SM90_PROBE) && !defined(RCD_DEFERRED_TEST)
    if (getenv("RCD_EXPERIMENTAL_SM90") && !strcmp(getenv("RCD_EXPERIMENTAL_SM90"),"1")) env[env[3] ? 4 : 3]="RCD_EXPERIMENTAL_SM90=1";
#endif
    if(dlsym(RTLD_DEFAULT,"rcd_soft_texture_v1"))
        env[env[4]?5:env[3]?4:3]="RCD_SOFT_TEXTURE=1";
    const char *multi=getenv("RCD_MULTI_CUBIN");
    char sm_count[48];
    if(multi && !strcmp(multi,"1")){
        int i=3;
        while(env[i])i++;
        env[i++]="RCD_MULTI_CUBIN=1";
        int (*current)(int *)=dlsym(RTLD_NEXT,"cuCtxGetDevice");
        int (*attribute)(int *,int,int)=dlsym(RTLD_NEXT,"cuDeviceGetAttribute");
        int device,count;
        // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, in the active context.
        if(current && attribute && !current(&device) && !attribute(&count,16,device) && count>0){
            snprintf(sm_count,sizeof sm_count,"RCD_SM_COUNT=%d",count);
            env[i]=sm_count;
        }
    }
#ifndef RCD_DEFERRED_TEST
    int nenv=3;
    while(env[nenv]) nenv++;
    if(getenv("RCD_TMA_BANK")) env[nenv++]="RCD_TMA_BANK=1";
    else if(getenv("RCD_TMA_ROLL") && !strcmp(getenv("RCD_TMA_ROLL"),"1")) env[nenv++]="RCD_TMA_ROLL=1";
    if(getenv("RCD_TMA_PREFIX")) env[nenv++]="RCD_TMA_PREFIX=1";
    if(getenv("RCD_TMA_CYCLES")) env[nenv++]="RCD_TMA_CYCLES=1";
    if(getenv("RCD_TMA_SYNC")) env[nenv++]="RCD_TMA_SYNC=1";
    if(getenv("RCD_GFX12_SW128") && dlsym(RTLD_DEFAULT,"rcd_gfx12_sw128_v4"))
        env[nenv++]="RCD_GFX12_SW128=1";
#endif
    pid_t pid;
    // Inherit only this request's buffer, even during concurrent spawns.
    posix_spawn_file_actions_t actions;
    if(posix_spawn_file_actions_init(&actions))goto done;
    int err=posix_spawn_file_actions_adddup2(&actions,t,3);
    if(!err)err=posix_spawn(&pid,argv[0],&actions,NULL,argv,env);
    posix_spawn_file_actions_destroy(&actions);
    if(err)goto done;
    int status; pid_t ret;
    do {ret=waitpid(pid,&status,0);}while(ret<0 && errno==EINTR);
    if(ret==pid && WIFEXITED(status) && WEXITSTATUS(status)==42 && spec && !spec->count){
        ssize_t bytes=pread(t,spec->offsets,sizeof(spec->offsets),0);
        if(bytes>0 && bytes%3==0){spec->count=bytes/3;rc=2;}
        goto done;
    }
    if(ret!=pid || !WIFEXITED(status) || WEXITSTATUS(status))goto done;
    struct stat st;
    if(fstat(t,&st) || st.st_size<=0 || st.st_size>(128u<<20))goto done;
    *result=malloc(st.st_size+1);
    if(!*result || !rcd_read_at(t,0,*result,st.st_size)){free(*result);*result=NULL;goto done;}
    (*result)[st.st_size]=0;
    rc=1;
done:
    close(t);
out:
    free(buf);close(fd);
    if(rc<0)fprintf(stderr,"[rcd] failed to recover CUDA CUBIN\n");
    return rc;
}

#define START(input,file) if(getenv("RCD_TRACE_LOAD"))fprintf(stderr,"[rcd] load %s\n",__func__); char *ptx=NULL; int r=rcd_convert(input,file,&ptx,NULL,NULL); if(r<0)return BAD_IMAGE
#define FINISH(expr) do{int status=(expr);free(ptx); \
    if(getenv("RCD_TRACE_LOAD"))fprintf(stderr,"[rcd] %s returned %d\n",__func__,status); \
    return status;}while(0)
int rcdLoadKernel(void **m,const void *data,const char *kernel,void **args,struct specialization *spec){
    char *ptx=NULL;
    int rc=rcd_convert(data,0,&ptx,kernel,spec);
    if(rc==2){
        if(!args)return BAD_IMAGE;
        for(int i=0;i<spec->count;i++){
            unsigned char *arg=args[spec->offsets[3*i]];
            if(!arg)return BAD_IMAGE;
            spec->values[i]=arg[spec->offsets[3*i+1]+256*spec->offsets[3*i+2]];
        }
        if(!matches(spec,args))return BAD_IMAGE;
        rc=rcd_convert(data,0,&ptx,kernel,spec);
    }
    if(rc!=1)return BAD_IMAGE;
    spec->single_block=strstr(ptx,"// RCD_SINGLE_BLOCK")!=NULL;
    spec->compact_kv=strstr(ptx,"// RCD_SPLITKV_64K\n")!=NULL &&
        !strncmp(kernel,"_Z24flash_fwd_splitkv_kernel",sizeof("_Z24flash_fwd_splitkv_kernel")-1);
    FINISH(REAL(cuModuleLoadData)(m,ptx));
}
int cuModuleLoad(void **m,const char *name){
    START(name,1);
    FINISH(r ? REAL(cuModuleLoadData)(m,ptx) : REAL(cuModuleLoad)(m,name));
}
int cuModuleLoadData(void **m,const void *data){
    START(data,0);
    FINISH(REAL(cuModuleLoadData)(m,r?ptx:data));
}
int cuModuleLoadDataEx(void **m,const void *data,unsigned n,int *opts,void **vals){
    START(data,0);
    FINISH(REAL(cuModuleLoadDataEx)(m,r?ptx:data,n,opts,vals));
}
int cuModuleLoadFatBinary(void **m,const void *data){
#ifdef RCD_DEFERRED_TEST
    if(rcd_defer_fat(m,data))return 0;
#endif
    START(data,0);
    FINISH(r ? REAL(cuModuleLoadData)(m,ptx) : REAL(cuModuleLoadFatBinary)(m,data));
}
#ifdef RCD_SM90_PROBE
// Select one self-contained translation unit from a linked wrapper. Only
// enable this for a known DSO and entry family, never for general device linking.
static int linked_unit(const void *data,char **ptx){
    const char *path=getenv("RCD_LINKED_DSO"),*index=getenv("RCD_LINKED_UNIT");
    const char *entry=getenv("RCD_LINKED_ENTRY");
    Dl_info info={0};
    if(!path || !index || !entry || !*entry || !dladdr(data,&info) ||
       !info.dli_fname || strcmp(path,info.dli_fname))return 0;
    char *end;
    unsigned long slot=strtoul(index,&end,10);
    if(end==index || *end || slot>=4096)return -1;
    struct {uint32_t magic,version; uintptr_t image,units;} w;
    int fd=open("/proc/self/mem",O_RDONLY|O_CLOEXEC);
    if(fd<0)return -1;
    int rc=0;
    uintptr_t unit=0;
    if(rcd_read_at(fd,(uintptr_t)data,&w,sizeof w) && w.magic==0x466243b1 && w.version==2){
        rc=-1;
        if(!w.units || w.units>UINTPTR_MAX-slot*sizeof(unit))goto done;
        for(unsigned long i=0;i<=slot;i++)
            if(!rcd_read_at(fd,w.units+i*sizeof(unit),&unit,sizeof unit) || !unit)goto done;
        uint32_t magic;
        if(!rcd_read_at(fd,unit,&magic,sizeof magic) || magic!=0xba55ed50)goto done;
        if(rcd_convert((void*)unit,0,ptx,NULL,NULL)!=1)goto done;
        int found=0;
        for(char *q=*ptx;(q=strstr(q,".weak .entry "));q+=13){
            if(q!=*ptx && q[-1]!='\n')continue;
            if(!strncmp(q+13,entry,strlen(entry)))found=1;
            memset(q,' ',5);
        }
        if(!found){free(*ptx);*ptx=NULL;goto done;}
        rc=1;
    }
done:
    close(fd);
    return rc;
}
#endif
int cuLibraryLoadData(void **lib,const void *data,int *jit,void **jv,unsigned jc,
                      int *opts,void **vals,unsigned count){
    START(data,0);
#ifdef RCD_SM90_PROBE
    if(!r && !jc && (r=linked_unit(data,&ptx))<0)return BAD_IMAGE;
#endif
    // The caller preserves its Fatbin, not our temporary PTX. Drop the optional
    // CU_LIBRARY_BINARY_IS_PRESERVED hint so the driver owns the converted code.
    int kept[16];
    void *values[16];
    if(r && count){
        if(!opts || count>16)FINISH(1);
        unsigned used=0;
        for(unsigned i=0;i<count;i++){
            if(opts[i]==1)continue;
            kept[used]=opts[i];
            values[used++]=vals?vals[i]:NULL;
        }
        opts=used?kept:NULL;
        vals=used && vals?values:NULL;
        count=used;
    }
    if(r && !jc && !count)FINISH(rcd_load_view(lib,ptx));
    FINISH(REAL(cuLibraryLoadData)(lib,r?ptx:data,jit,jv,jc,opts,vals,count));
}
int cuLibraryLoadFromFile(void **lib,const char *name,int *jit,void **jv,unsigned jc,
                          int *opts,void **vals,unsigned count){
    START(name,1);
    if(r && !jc && !count)FINISH(rcd_load_view(lib,ptx));
    if(r)FINISH(REAL(cuLibraryLoadData)(lib,ptx,jit,jv,jc,opts,vals,count));
    return REAL(cuLibraryLoadFromFile)(lib,name,jit,jv,jc,opts,vals,count);
}
static void redirect(const char *name,void **p) {
    if(!name||!p||!*p)return;
#define HOOK(fn) if(!strcmp(name,#fn)){*p=(void*)fn;return;}
#if defined(RCD_SM90_PROBE) && !defined(RCD_DEFERRED_TEST)
    HOOK(cuDeviceGetAttribute)
    HOOK(cuDeviceComputeCapability)
#endif
#ifdef RCD_DEFERRED_TEST
    HOOK(cuDeviceGetAttribute)
    HOOK(cuModuleGetFunction)
    if(!strcmp(name,"cuModuleGetGlobal") && getenv("RCD_LAZY_GLOBAL_V2")){*p=(void*)cuModuleGetGlobal_v2;return;}
    HOOK(cuModuleUnload)
    HOOK(cuFuncGetAttribute)
    HOOK(cuFuncSetAttribute)
    HOOK(cuLaunchKernel)
    HOOK(cuLaunchKernelEx)
#endif
    HOOK(cuModuleLoad)
    HOOK(cuModuleLoadData)
    HOOK(cuModuleLoadDataEx)
    HOOK(cuModuleLoadFatBinary)
    HOOK(cuLibraryGetKernel)
    HOOK(cuLibraryGetModule)
    HOOK(cuKernelGetFunction)
    HOOK(cuLibraryUnload)
    HOOK(cuLibraryLoadData)
    HOOK(cuLibraryLoadFromFile)
#ifndef RCD_DEFERRED_TEST
    HOOK(cuModuleGetFunction)
#endif
}
#ifndef RCD_DEFERRED_TEST
int cuModuleGetFunction(void **fn,void *mod,const char *name){
    int rc=REAL(cuModuleGetFunction)(fn,mod,name);
    if(getenv("RCD_TRACE_LOAD"))fprintf(stderr,"[rcd] lookup %d %.180s\n",rc,name?name:"?");
    if(!rc && fn)rcd_remember_function(*fn);
    return rc;
}
#endif
// Optional inventory of lookup results. A lookup is not proof of invocation.
static void lookup_result(const char *s,void **p,int version,uint64_t flags,int rc){
    void *before=(!rc && p)?*p:NULL;
    // The pinned ELF coalesces unrelated constant-801 functions. Its
    // proc-address table may therefore resolve a different shim symbol
    // with an incompatible signature. Restore the shared stub first,
    // then select our wrapper by requested name, version and stream mode.
    if(before){
        Dl_info a={0},b={0};
        if(dladdr(before,&a) && a.dli_sname && dladdr((void*)lookup_result,&b)
           && a.dli_fbase==b.dli_fbase){
            void *native=dlsym(RTLD_NEXT,a.dli_sname);
            if(stub801(native))before=*p=native;
        }
    }
    if(before){redirect(s,p);stream_redirect(s,p,version,flags);pitch_redirect(s,p,version,flags);hip_redirect(s,p,version,flags);common_redirect(s,p,version,flags);graph_redirect(s,p,version,flags);}
    if(!getenv("RCD_API_AUDIT"))return;
    Dl_info info={0},self={0};
    const char *kind="unresolved";
    if(before){
        kind="other";
        dladdr((void*)lookup_result,&self);
        if(dladdr(before,&info) && info.dli_fname){
            if(info.dli_fbase==self.dli_fbase)kind="shim";
            else if(strstr(info.dli_fname,"libnvcuda.so"))
                kind=stub801(before)?"stub801":"zluda";
        }
    }
    fprintf(stderr,"RCD_LOOKUP,%s,%d,%llu,%d,%s,%d\n",s?s:"",version,
            (unsigned long long)flags,rc,kind,before && *p!=before);
}
int cuGetProcAddress(const char *s,void **p,int v,uint64_t f){
    int r=REAL(cuGetProcAddress)(s,p,v,f);
    lookup_result(s,p,v,f,r);
    return r;
}
int cuGetProcAddress_v2(const char *s,void **p,int v,uint64_t f,int *status){
    int r=REAL(cuGetProcAddress_v2)(s,p,v,f,status);
    lookup_result(s,p,v,f,r);
    return r;
}
