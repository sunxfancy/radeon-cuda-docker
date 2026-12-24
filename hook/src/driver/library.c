// SPDX-License-Identifier: MPL-2.0
#define _GNU_SOURCE
#include "driver_internal.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
// ZLUDA 7-preview.24 lacks library lookup (801). Keep its library handle
// and supply a module view for option-free loads in a single CUDA context.
#include <pthread.h>
extern int cuCtxGetCurrent(void **);
extern int cuModuleGetFunction(void **, void *, const char *);
extern int cuModuleUnload(void *);
struct fn { void *handle; struct fn *next; };
struct view {
    void *lib, *mod, *ctx;
    struct fn *functions;
    struct view *next;
};
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static struct view *views;
static struct view *lookup(void *lib){
    for(struct view *v=views;v;v=v->next) if(v->lib==lib)return v;
    return NULL;
}
static int current(struct view *v){
    void *ctx=NULL;
    return !cuCtxGetCurrent(&ctx) && ctx==v->ctx;
}
int rcd_load_view(void **lib,const char *ptx){
    void *ctx=NULL;
    if(!lib || cuCtxGetCurrent(&ctx) || !ctx)
        return REAL(cuLibraryLoadData)(lib,ptx,NULL,NULL,0,NULL,NULL,0);
    struct view *v=calloc(1,sizeof(*v));
    if(!v)return 2;
    int status=REAL(cuModuleLoadData)(&v->mod,ptx);
    if(status){free(v);return status;}
    status=REAL(cuLibraryLoadData)(lib,ptx,NULL,NULL,0,NULL,NULL,0);
    if(status){cuModuleUnload(v->mod);free(v);return status;}
    v->lib=*lib; v->ctx=ctx;
    pthread_mutex_lock(&lock);
    v->next=views; views=v;
    pthread_mutex_unlock(&lock);
    return 0;
}
int cuLibraryGetModule(void **mod,void *lib){
    pthread_mutex_lock(&lock);
    struct view *v=lookup(lib);
    int status=201;
    if(v && mod && current(v)){*mod=v->mod;status=0;}
    pthread_mutex_unlock(&lock);
    return v?status:REAL(cuLibraryGetModule)(mod,lib);
}
int cuLibraryGetKernel(void **kernel,void *lib,const char *name){
    pthread_mutex_lock(&lock);
    struct view *v=lookup(lib);
    int status=201;
    if(v && kernel && current(v)){
        struct fn *f=calloc(1,sizeof(*f));
        status=f?cuModuleGetFunction(&f->handle,v->mod,name):2;
        if(status)free(f);
        else{*kernel=f->handle; f->next=v->functions;v->functions=f;}
    }
    pthread_mutex_unlock(&lock);
    return v?status:REAL(cuLibraryGetKernel)(kernel,lib,name);
}
int cuKernelGetFunction(void **func,void *kernel){
    pthread_mutex_lock(&lock);
    for(struct view *v=views;v;v=v->next){
        for(struct fn *f=v->functions;f;f=f->next)if(f->handle==kernel){
            int ok=func && current(v);
            if(ok)*func=f->handle;
            pthread_mutex_unlock(&lock);
            return ok?0:201;
        }
    }
    pthread_mutex_unlock(&lock);
    return REAL(cuKernelGetFunction)(func,kernel);
}
int cuLibraryUnload(void *lib){
    pthread_mutex_lock(&lock);
    struct view **p=&views;
    while(*p && (*p)->lib!=lib)p=&(*p)->next;
    struct view *v=*p;
    if(v)*p=v->next;
    pthread_mutex_unlock(&lock);
    if(v){
        while(v->functions){
            struct fn *f=v->functions;v->functions=f->next;free(f);
        }
        cuModuleUnload(v->mod);free(v);
    }
    return REAL(cuLibraryUnload)(lib);
}
