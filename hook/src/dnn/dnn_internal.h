// SPDX-License-Identifier: MPL-2.0
#pragma once
typedef void *Ptr;
extern int cudnnGetStream(Ptr, Ptr *);
extern int cudnnGetTensorNdDescriptor(Ptr, int, int *, int *, int *, int *);
