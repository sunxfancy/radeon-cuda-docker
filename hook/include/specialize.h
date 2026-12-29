// SPDX-License-Identifier: MPL-2.0
struct specialization {
    unsigned char count, single_block:1, compact_kv:1;
    unsigned char offsets[48];
    unsigned char values[16];
};
static int matches(const struct specialization *s,void **args){
    for(unsigned i=0;i<s->count;i++){
        unsigned char *a=args[s->offsets[3*i]];
        if(a[s->offsets[3*i+1]+256*s->offsets[3*i+2]]!=s->values[i])return 0;
    }
    return 1;
}
