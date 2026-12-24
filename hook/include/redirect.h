// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <stdint.h>
#pragma GCC visibility push(hidden)
int stub801(void *);
void stream_redirect(const char *, void **, int, uint64_t);
#pragma GCC visibility pop
void pitch_redirect(const char *, void **, int, uint64_t);
void hip_redirect(const char *, void **, int, uint64_t);
