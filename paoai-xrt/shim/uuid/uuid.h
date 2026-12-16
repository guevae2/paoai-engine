/* Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
 * Minimal declarations of the six libuuid C functions the XRT 2.27 API headers call (Linux hosts with XRT have the runtime
 * library /usr/lib64/libuuid.so.1 but no libuuid-devel). Our own file; link libuuid.so.1 by full path. */
#ifndef PAOAI_P1_UUID_SHIM_H
#define PAOAI_P1_UUID_SHIM_H
#ifdef __cplusplus
extern "C" {
#endif
typedef unsigned char uuid_t[16];
void uuid_clear(uuid_t uu);
int  uuid_compare(const uuid_t uu1, const uuid_t uu2);
void uuid_copy(uuid_t dst, const uuid_t src);
int  uuid_is_null(const uuid_t uu);
int  uuid_parse(const char *in, uuid_t uu);
void uuid_unparse_lower(const uuid_t uu, char *out);
#ifdef __cplusplus
}
#endif
#endif
