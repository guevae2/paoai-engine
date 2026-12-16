// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
//
// PaoAI (Mini-spec LE, research/27b-pe/le1/spec-le1.md LE-F2 item 5): the lever E probe's switch, in its own small header so a
// host-only test compiles it (plain C++; no GPU headers, no ggml headers).
//
// paoai_le_parse(text): PAOAI_LE's value as the launcher uses it. Unset (a null pointer), "" and "0" give 0 (today's kernels);
// "1" to "7" give 1 to 7 (the probe's variant; 5 to 7 are round le2's cheaper conversions, research/27b-pe/le2/spec-le2.md);
// anything else gives -1 (the launcher warns once and uses today's kernels).
// paoai_le_take(setting, tile_pick): true when a call takes the probe's kernel: the setting is 1 to 7 and the alpha/beta tile
// (paoai_ab_tile_pick's result) is not picked for this call. The caller has already checked the weight type is 100 or 101.
#ifndef PAOAI_LE_H
#define PAOAI_LE_H

static inline int paoai_le_parse(const char * e) {
    if (!e || !e[0] || (e[0] == '0' && !e[1])) return 0;
    if (e[0] >= '1' && e[0] <= '7' && !e[1]) return e[0] - '0';
    return -1;
}

static inline bool paoai_le_take(int setting, int tile_pick) {
    return setting >= 1 && setting <= 7 && tile_pick == 0;
}

#endif // PAOAI_LE_H
