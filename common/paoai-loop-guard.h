// PaoAI (Mini-spec FX, roadmap § 6l-E.17.1): the reasoning loop guard. It watches the thinking's text and reports a loop when the
// end of the text repeats one short piece many times: the longest end part of the last 8,192 characters whose smallest period p is
// at most max_period characters and whose length is at least max(min_chars, min_repeats * p). This is the rule tested on E6 chat 1
// and the CQ thinking texts in § 6l-E.17 (research/fn-engine-6l/e6/fl/evidence/loopprobe.py, there over 4,096 characters), checked
// every `every` pieces. The window holds 8,192 characters so that min_repeats copies of a max_period piece fit (20 x 300 = 6,000).
// A character is one UTF-8 sequence; a byte that does not start a complete valid sequence counts as one character; an unfinished
// sequence at the very end waits for the next piece. No llama types, so a CPU test can drive it with plain strings.
// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT. PaoAI engine (MIT).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct paoai_loop_guard_params {
    bool    on          = false; // off unless --reasoning-loop-guard
    int32_t min_chars   = 2000;  // the repeating end part is at least this many characters ...
    int32_t min_repeats = 20;    // ... and at least this many copies of the piece
    int32_t max_period  = 300;   // the piece is at most this many characters
    int32_t every       = 32;    // check after every this many pieces (tokens)
};

struct paoai_loop_guard {
    paoai_loop_guard_params p;
    std::string             tail;      // the thinking's last bytes
    int32_t                 since = 0; // pieces since the last check
};

static constexpr size_t PAOAI_LOOP_GUARD_WINDOW     = 8192;  // characters looked at by one check
static constexpr size_t PAOAI_LOOP_GUARD_KEEP_BYTES = 32768; // kept after a trim: the window's 8,192 characters of up to 4 bytes

inline void paoai_loop_guard_reset(paoai_loop_guard & g) {
    g.tail.clear();
    g.since = 0;
}

// the characters of s (each packed into one number: its bytes), the last `window` of them; an unfinished last sequence is left out
inline std::vector<uint32_t> paoai_loop_guard_chars(const std::string & s, size_t window) {
    const size_t n     = s.size();
    size_t       i     = n > 4 * window ? n - 4 * window : 0;
    const auto   byte  = [&](size_t k) { return (uint8_t) s[k]; };
    const auto   is_cb = [&](size_t k) { return (byte(k) & 0xC0) == 0x80; };
    while (i < n && i > 0 && is_cb(i)) {
        i++; // start on a character's first byte
    }
    std::vector<uint32_t> out;
    out.reserve(n - i);
    while (i < n) {
        const uint8_t b   = byte(i);
        size_t        len = b < 0x80 ? 1 : (b >= 0xC2 && b <= 0xDF) ? 2 : (b >= 0xE0 && b <= 0xEF) ? 3 : (b >= 0xF0 && b <= 0xF4) ? 4 : 0;
        if (len > 1) {
            if (i + len > n) {
                bool ok = true;
                for (size_t k = i + 1; k < n; k++) {
                    ok = ok && is_cb(k);
                }
                if (ok) {
                    break; // unfinished at the end: the next piece completes it
                }
            }
            for (size_t k = i + 1; k < i + len && len > 1; k++) {
                if (k >= n || !is_cb(k)) {
                    len = 0; // not a valid sequence: its first byte counts alone
                }
            }
        }
        if (len == 0) {
            out.push_back(0x80000000u | b);
            i++;
            continue;
        }
        uint32_t v = 0;
        for (size_t k = 0; k < len; k++) {
            v = (v << 8) | byte(i + k);
        }
        out.push_back(v);
        i += len;
    }
    if (out.size() > window) {
        out.erase(out.begin(), out.end() - (std::ptrdiff_t) window);
    }
    return out;
}

// one check of the rule on the text s; on a loop it fills *period and *span (in characters) and returns true
inline bool paoai_loop_guard_check(const std::string & s, const paoai_loop_guard_params & p, int32_t * period, int32_t * span) {
    if ((int64_t) s.size() < (int64_t) p.min_chars) {
        return false; // fewer bytes than the characters needed
    }
    const std::vector<uint32_t> c = paoai_loop_guard_chars(s, PAOAI_LOOP_GUARD_WINDOW);
    const size_t                n = c.size();
    if ((int64_t) n < (int64_t) p.min_chars || n == 0) {
        return false;
    }
    // the prefix function of the reversed text: r[i] = c[n - 1 - i]; pi[m - 1] = the longest border of r's first m characters
    std::vector<int32_t> pi(n, 0);
    int32_t              k = 0;
    for (size_t i = 1; i < n; i++) {
        while (k > 0 && c[n - 1 - i] != c[n - 1 - (size_t) k]) {
            k = pi[(size_t) k - 1];
        }
        if (c[n - 1 - i] == c[n - 1 - (size_t) k]) {
            k++;
        }
        pi[i] = k;
    }
    for (size_t m = n; m >= 1 && (int64_t) m >= (int64_t) p.min_chars; m--) {
        const int64_t per = (int64_t) m - pi[m - 1];
        if (per <= p.max_period && (int64_t) m >= std::max<int64_t>(p.min_chars, (int64_t) p.min_repeats * per)) {
            *period = (int32_t) per;
            *span   = (int32_t) m;
            return true;
        }
    }
    return false;
}

// adds one piece of the thinking; every p.every pieces it checks the rule; true = a loop (period and span filled)
inline bool paoai_loop_guard_push(paoai_loop_guard & g, const std::string & piece, int32_t * period, int32_t * span) {
    if (!g.p.on) {
        return false;
    }
    g.tail += piece;
    if (g.tail.size() > 2 * PAOAI_LOOP_GUARD_KEEP_BYTES) {
        g.tail.erase(0, g.tail.size() - PAOAI_LOOP_GUARD_KEEP_BYTES);
    }
    if (++g.since < std::max<int32_t>(1, g.p.every)) {
        return false;
    }
    g.since = 0;
    return paoai_loop_guard_check(g.tail, g.p, period, span);
}
