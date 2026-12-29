// SPDX-License-Identifier: MPL-2.0
int sync_result;
int cudaFuncSetAttribute(const void *host,int attr,int value){
    return !host && attr==8 && value==49152 ? 0 : 1;
}
int cudaDeviceSynchronize(void){return sync_result;}
int cudaGetLastError(void){return 0;}
int cudaPeekAtLastError(void){return 0;}
