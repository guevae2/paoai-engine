// Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
// e1_util.h: small host helpers for e1test (own code): SHA-256 (FIPS 180-4), a minimal JSON reader for the
// manifest and the tensor table (objects, arrays, strings, numbers kept as text, true/false/null), file reads.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------------------------------------- SHA-256
struct E1Sha256 {
  uint32_t h[8]; uint64_t len = 0; uint8_t buf[64]; size_t nb = 0;
  E1Sha256() {
    static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(h, h0, sizeof h);
  }
  static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const uint8_t *p) {
    static const uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
      0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
      0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
      0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
      0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
      uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
      uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25), ch = (e & f) ^ (~e & g), t1 = hh + S1 + ch + k[i] + w[i];
      uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22), mj = (a & b) ^ (a & c) ^ (b & c), t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  void add(const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *) data; len += n;
    if (nb) { size_t t = std::min(n, 64 - nb); memcpy(buf + nb, p, t); nb += t; p += t; n -= t; if (nb == 64) { block(buf); nb = 0; } }
    while (n >= 64) { block(p); p += 64; n -= 64; }
    if (n) { memcpy(buf, p, n); nb = n; }
  }
  std::string hex() {
    uint64_t bits = len * 8; uint8_t pad = 0x80; add(&pad, 1); uint8_t z = 0;
    while (nb != 56) add(&z, 1);
    uint8_t L[8]; for (int i = 0; i < 8; i++) L[i] = (uint8_t) (bits >> (56 - 8 * i));
    add(L, 8);
    char o[65]; for (int i = 0; i < 8; i++) snprintf(o + 8 * i, 9, "%08x", h[i]);
    return std::string(o, 64);
  }
};
static inline std::string e1_sha(const void *p, size_t n) { E1Sha256 s; s.add(p, n); return s.hex(); }

// ---------------------------------------------------------------------------------------------------------- JSON
struct JV {
  enum T { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
  std::string s;                         // STR text, NUM text, BOOL "true"/"false"
  std::vector<JV> a; std::map<std::string, JV> o;
  const JV &operator[](const std::string &k) const {
    auto it = o.find(k); if (t != OBJ || it == o.end()) throw std::runtime_error("json: missing key " + k); return it->second;
  }
  bool has(const std::string &k) const { return t == OBJ && o.count(k); }
  long long i64() const { if (t != NUM) throw std::runtime_error("json: not a number"); return strtoll(s.c_str(), nullptr, 10); }
  const std::string &str() const { if (t != STR) throw std::runtime_error("json: not a string"); return s; }
};
struct JP {
  const std::string &x; size_t i = 0;
  explicit JP(const std::string &s) : x(s) {}
  void ws() { while (i < x.size() && (x[i] == ' ' || x[i] == '\n' || x[i] == '\r' || x[i] == '\t')) i++; }
  [[noreturn]] void bad(const char *w) { throw std::runtime_error(std::string("json: ") + w + " at byte " + std::to_string(i)); }
  JV val() {
    ws(); if (i >= x.size()) bad("end");
    JV v; char c = x[i];
    if (c == '{') {
      v.t = JV::OBJ; i++; ws();
      if (x[i] == '}') { i++; return v; }
      for (;;) { ws(); JV k = val(); if (k.t != JV::STR) bad("key"); ws(); if (x[i] != ':') bad(":"); i++; v.o[k.s] = val(); ws();
                 if (x[i] == ',') { i++; continue; } if (x[i] == '}') { i++; return v; } bad("object"); }
    }
    if (c == '[') {
      v.t = JV::ARR; i++; ws();
      if (x[i] == ']') { i++; return v; }
      for (;;) { v.a.push_back(val()); ws(); if (x[i] == ',') { i++; continue; } if (x[i] == ']') { i++; return v; } bad("array"); }
    }
    if (c == '"') {
      v.t = JV::STR; i++;
      while (i < x.size() && x[i] != '"') {
        if (x[i] == '\\') { i++; if (i >= x.size()) bad("escape"); char e = x[i];
          if (e == 'n') v.s += '\n'; else if (e == 't') v.s += '\t'; else if (e == 'u') { i += 4; v.s += '?'; } else v.s += e; }
        else v.s += x[i];
        i++;
      }
      if (i >= x.size()) bad("string");
      i++;
      return v;
    }
    if (x.compare(i, 4, "true") == 0) { v.t = JV::BOOL; v.s = "true"; i += 4; return v; }
    if (x.compare(i, 5, "false") == 0) { v.t = JV::BOOL; v.s = "false"; i += 5; return v; }
    if (x.compare(i, 4, "null") == 0) { i += 4; return v; }
    if (c == '-' || (c >= '0' && c <= '9')) {
      v.t = JV::NUM; size_t j = i;
      while (j < x.size() && (strchr("+-.eE", x[j]) || (x[j] >= '0' && x[j] <= '9'))) j++;
      v.s = x.substr(i, j - i); i = j; return v;
    }
    bad("value");
  }
};
static inline JV e1_json(const std::string &text) { JP p(text); JV v = p.val(); p.ws(); if (p.i != text.size()) p.bad("trailing"); return v; }
