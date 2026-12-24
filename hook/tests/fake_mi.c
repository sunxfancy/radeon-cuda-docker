// SPDX-License-Identifier: MPL-2.0
// MIOpen stand-in for exercising handle reuse, error cleanup and teardown on
// CPU.
#include <stdlib.h>

int live, destroyed;
int miopenCreate(void **handle) {
  *handle = malloc(1);
  if (!*handle)
    return 1;
  ++live;
  return 0;
}
int miopenDestroy(void *handle) {
  free(handle);
  --live;
  return 0;
}
int miopenSetStream(void *handle, void *stream) {
  (void)handle;
  return stream == (void *)99;
}
int cudnnDestroy(void *context) {
  (void)context;
  ++destroyed;
  return 0;
}
