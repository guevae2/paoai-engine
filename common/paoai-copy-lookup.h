// PaoAI (S15 Phase TG-5, TG5-L1): Fast O(1)-amortized prompt/history copy-lookup drafter alongside MTP.
// PaoAI engine (MIT).
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct paoai_copy_lookup_config {
    bool    enabled     = false;
    int32_t k_min       = 5;
    int32_t k_min_self  = 12; // self-generated (p >= prompt_end_) min exact match; <= 0 disables self-matches
    int32_t n_min       = 5;
    int32_t n_max       = 5;
    bool    buckets     = true;
    int32_t cooldown    = 2;
    bool    stats       = false;
    bool    allow_gt5   = false;

    static int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
        return std::max(lo, std::min(hi, v));
    }

    static paoai_copy_lookup_config from_env() {
        auto env_i32 = [](const char * name, int32_t def_val) -> int32_t {
            const char * s = std::getenv(name);
            return (s != nullptr && s[0] != '\0') ? std::atoi(s) : def_val;
        };

        paoai_copy_lookup_config cfg;
        cfg.enabled    = env_i32("PAOAI_SPEC_COPY_LOOKUP", 0) != 0;
        cfg.allow_gt5  = env_i32("PAOAI_SPEC_COPY_ALLOW_GT5", 0) != 0;
        cfg.k_min      = clamp_i32(env_i32("PAOAI_SPEC_COPY_KMIN", 5), 4, 32);
        const int32_t k_self_raw = env_i32("PAOAI_SPEC_COPY_KMIN_SELF", 12);
        cfg.k_min_self = (k_self_raw <= 0) ? 0 : clamp_i32(k_self_raw, cfg.k_min, 64);
        const int32_t max_cap = cfg.allow_gt5 ? 14 : 5;
        cfg.n_max      = clamp_i32(env_i32("PAOAI_SPEC_COPY_NMAX", 5), 1, max_cap);
        cfg.n_min      = clamp_i32(env_i32("PAOAI_SPEC_COPY_NMIN", 5), 1, cfg.n_max);
        cfg.buckets    = env_i32("PAOAI_SPEC_COPY_BUCKETS", 1) != 0;
        cfg.cooldown   = clamp_i32(env_i32("PAOAI_SPEC_COPY_COOLDOWN", 2), 0, 16);
        cfg.stats      = env_i32("PAOAI_SPEC_COPY_STATS", 0) != 0;
        return cfg;
    }
};

inline bool paoai_copy_lookup_enabled() {
    const char * s = std::getenv("PAOAI_SPEC_COPY_LOOKUP");
    return s != nullptr && std::atoi(s) != 0;
}

inline int32_t paoai_copy_lookup_n_max() {
    if (!paoai_copy_lookup_enabled()) {
        return 0;
    }
    return paoai_copy_lookup_config::from_env().n_max;
}

struct paoai_copy_lookup_stats {
    uint64_t calls      = 0;
    uint64_t hits       = 0;
    uint64_t cd_skips   = 0;
    uint64_t resets     = 0;
    uint64_t draft_toks = 0;
    uint64_t acc_rounds = 0;
    uint64_t acc_toks   = 0;
    uint64_t total_ns   = 0;
    uint64_t max_ns     = 0;
    uint64_t b5         = 0;
    uint64_t b10        = 0;
    uint64_t b15        = 0;
    uint64_t bother     = 0;
};

class paoai_copy_lookup_seq {
public:
    static constexpr size_t NUM_BUCKETS = 1u << 17; // 131,072 buckets
    static constexpr size_t BUCKET_MASK = NUM_BUCKETS - 1u;
    static constexpr int    SLOTS       = 8;

    explicit paoai_copy_lookup_seq(const paoai_copy_lookup_config & cfg = paoai_copy_lookup_config::from_env())
        : cfg_(cfg) {}

    void set_config(const paoai_copy_lookup_config & cfg) {
        cfg_ = cfg;
    }

    const paoai_copy_lookup_config & config() const {
        return cfg_;
    }

    void reset() {
        cur_gen_++;
        if (cur_gen_ == 0) {
            std::fill(bucket_gen_.begin(), bucket_gen_.end(), 0u);
            cur_gen_ = 1;
        }
        indexed_.clear();
        prompt_end_   = 0;
        zero_streak_  = 0;
        cooldown_rem_ = 0;
        last_matched_ = false;
        stats_.resets++;
    }

    void begin(const std::vector<int32_t> & prompt) {
        ensure_allocated();
        sync_prompt(prompt);
        prompt_end_ = (int32_t) prompt.size();
    }

    bool draft(
            const std::vector<int32_t> & prompt,
            int32_t id_last,
            int32_t dp_n_max,
            std::vector<int32_t> & out) {
        out.clear();
        last_matched_ = false;

        if (!cfg_.enabled) {
            return false;
        }

        ensure_allocated();

        const auto t0 = std::chrono::steady_clock::now();
        sync_prompt(prompt);

        stats_.calls++;

        if (cooldown_rem_ > 0) {
            --cooldown_rem_;
            stats_.cd_skips++;
            record_time(t0);
            return false;
        }

        const int32_t len = (int32_t) prompt.size();
        if (len < 3 || len + 1 < cfg_.k_min || dp_n_max < cfg_.n_min) {
            record_time(t0);
            return false;
        }

        const uint64_t h = hash4(prompt[len - 3], prompt[len - 2], prompt[len - 1], id_last);
        const size_t   b = (size_t) (h & BUCKET_MASK);

        int32_t best_p   = -1;
        int32_t best_len = 0;
        const int32_t copy_end = (cfg_.k_min_self <= 0 && prompt_end_ > 0) ? std::min<int32_t>(len, prompt_end_) : len;

        if (bucket_gen_[b] == cur_gen_) {
            const uint8_t head = bucket_head_[b];
            for (int s = 0; s < SLOTS; ++s) {
                const int     idx = ((int) head - 1 - s + SLOTS) % SLOTS;
                const int32_t p   = buckets_[b][idx];
                if (p < 0) {
                    continue;
                }
                const bool    is_self = (prompt_end_ > 0) && (p >= prompt_end_);
                if (is_self && cfg_.k_min_self <= 0) {
                    continue;
                }
                const int32_t req_k = is_self ? cfg_.k_min_self : cfg_.k_min;
                if (p < req_k - 1 || p + 1 >= copy_end) {
                    continue;
                }
                const int32_t avail = copy_end - (p + 1);
                if (avail < cfg_.n_min) {
                    continue;
                }
                // Check anchor + recent tokens exactly against live prompt
                if (prompt[p] != id_last) {
                    continue;
                }
                const int32_t max_back = std::min<int32_t>({ p + 1, len + 1, 64 });
                int32_t       mlen     = 1;
                while (mlen < max_back && prompt[p - mlen] == prompt[len - mlen]) {
                    ++mlen;
                }
                if (mlen < req_k) {
                    continue;
                }
                if (mlen > best_len || (mlen == best_len && p > best_p)) {
                    best_len = mlen;
                    best_p   = p;
                }
            }
        }

        if (best_p < 0) {
            record_time(t0);
            return false;
        }

        const int32_t avail   = copy_end - (best_p + 1);
        const int32_t cap     = std::min<int32_t>(avail, std::min<int32_t>(cfg_.n_max, dp_n_max));
        int32_t       n_draft = cap;

        if (cfg_.buckets && cfg_.n_max >= 5) {
            if (cap >= 14 && cfg_.n_max >= 14) {
                n_draft = 14;
            } else if (cap >= 10 && cfg_.n_max >= 10) {
                n_draft = 10;
            } else if (cap >= 5) {
                n_draft = 5;
            } else {
                record_time(t0);
                return false;
            }
        }

        if (n_draft < cfg_.n_min) {
            record_time(t0);
            return false;
        }

        out.resize((size_t) n_draft);
        for (int32_t i = 0; i < n_draft; ++i) {
            out[(size_t) i] = prompt[(size_t) (best_p + 1 + i)];
        }

        stats_.hits++;
        stats_.draft_toks += (uint64_t) n_draft;
        if (n_draft == 5) {
            stats_.b5++;
        } else if (n_draft == 10) {
            stats_.b10++;
        } else if (n_draft == 14) {
            stats_.b15++;
        } else {
            stats_.bother++;
        }
        last_matched_ = true;

        record_time(t0);
        return true;
    }

    void on_accept(uint16_t n_accepted, bool is_other) {
        if (is_other) {
            return;
        }
        stats_.acc_rounds++;
        stats_.acc_toks += (uint64_t) n_accepted;

        if (n_accepted == 0) {
            zero_streak_++;
            if (cfg_.cooldown > 0 && zero_streak_ >= 2) {
                cooldown_rem_ = cfg_.cooldown;
                zero_streak_  = 0;
            }
        } else {
            zero_streak_ = 0;
        }
    }

    const paoai_copy_lookup_stats & stats() const {
        return stats_;
    }

    size_t indexed_size() const {
        return indexed_.size();
    }

    int32_t prompt_end() const {
        return prompt_end_;
    }

private:
    static inline uint64_t mix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x  = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x  = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = mix64((uint64_t) (uint32_t) a);
        h          = mix64(h ^ ((uint64_t) (uint32_t) b + 0x9e3779b97f4a7c15ULL));
        h          = mix64(h ^ ((uint64_t) (uint32_t) c + 0xbf58476d1ce4e5b9ULL));
        h          = mix64(h ^ ((uint64_t) (uint32_t) d + 0x94d049bb133111ebULL));
        return h;
    }

    void ensure_allocated() {
        if (!buckets_.empty()) {
            return;
        }
        buckets_.resize(NUM_BUCKETS);
        bucket_gen_.assign(NUM_BUCKETS, 0u);
        bucket_head_.assign(NUM_BUCKETS, 0u);
        cur_gen_ = 1;
    }

    void insert_pos(const std::vector<int32_t> & seq, size_t p) {
        if (p < 3) {
            return;
        }
        const uint64_t h = hash4(seq[p - 3], seq[p - 2], seq[p - 1], seq[p]);
        const size_t   b = (size_t) (h & BUCKET_MASK);
        if (bucket_gen_[b] != cur_gen_) {
            bucket_gen_[b]  = cur_gen_;
            bucket_head_[b] = 0u;
            buckets_[b].fill(-1);
        }
        const uint8_t hd       = bucket_head_[b];
        const int32_t prev_idx = (hd + SLOTS - 1) % SLOTS;
        if (buckets_[b][prev_idx] == (int32_t) p) {
            return;
        }
        buckets_[b][hd] = (int32_t) p;
        bucket_head_[b] = (uint8_t) ((hd + 1) % SLOTS);
    }

    bool prefix_matches(const std::vector<int32_t> & prompt) const {
        const size_t n = indexed_.size();
        if (prompt.size() < n) {
            return false;
        }
        if (n == 0) {
            return true;
        }
        if (n <= 64) {
            for (size_t i = 0; i < n; ++i) {
                if (indexed_[i] != prompt[i]) {
                    return false;
                }
            }
            return true;
        }
        for (size_t i = 0; i < 4; ++i) {
            if (indexed_[i] != prompt[i] || indexed_[n - 1 - i] != prompt[n - 1 - i]) {
                return false;
            }
        }
        const size_t step = n / 16;
        for (size_t i = step; i < n; i += step) {
            if (indexed_[i] != prompt[i]) {
                return false;
            }
        }
        return true;
    }

    void sync_prompt(const std::vector<int32_t> & prompt) {
        size_t start_p = indexed_.size();
        if (!prefix_matches(prompt)) {
            cur_gen_++;
            if (cur_gen_ == 0) {
                std::fill(bucket_gen_.begin(), bucket_gen_.end(), 0u);
                cur_gen_ = 1;
            }
            indexed_.clear();
            prompt_end_   = (int32_t) prompt.size();
            zero_streak_  = 0;
            cooldown_rem_ = 0;
            stats_.resets++;
            start_p = 0;
        }

        if (prompt.size() == start_p) {
            return;
        }

        indexed_.insert(indexed_.end(), prompt.begin() + (ptrdiff_t) start_p, prompt.end());
        const size_t begin_i = std::max<size_t>(3, start_p);
        for (size_t p = begin_i; p < indexed_.size(); ++p) {
            insert_pos(indexed_, p);
        }
    }

    void record_time(const std::chrono::steady_clock::time_point & t0) {
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        const uint64_t udt = dt > 0 ? (uint64_t) dt : 0ULL;
        stats_.total_ns += udt;
        if (udt > stats_.max_ns) {
            stats_.max_ns = udt;
        }
    }

    paoai_copy_lookup_config                cfg_;
    std::vector<std::array<int32_t, SLOTS>> buckets_;
    std::vector<uint32_t>                   bucket_gen_;
    std::vector<uint8_t>                    bucket_head_;
    uint32_t                                cur_gen_      = 1;
    std::vector<int32_t>                    indexed_;
    int32_t                                 prompt_end_   = 0;
    int32_t                                 zero_streak_  = 0;
    int32_t                                 cooldown_rem_ = 0;
    bool                                    last_matched_ = false;
    paoai_copy_lookup_stats                 stats_;
};

class paoai_copy_lookup_engine {
public:
    explicit paoai_copy_lookup_engine(uint32_t n_seq, const paoai_copy_lookup_config & cfg = paoai_copy_lookup_config::from_env())
        : cfg_(cfg)
        , seqs_(n_seq) {
        for (auto & s : seqs_) {
            s.set_config(cfg_);
        }
    }

    const paoai_copy_lookup_config & config() const {
        return cfg_;
    }

    void begin(int32_t seq_id, const std::vector<int32_t> & prompt) {
        if (seq_id >= 0 && (size_t) seq_id < seqs_.size()) {
            seqs_[(size_t) seq_id].begin(prompt);
        }
    }

    void reset(int32_t seq_id) {
        if (seq_id >= 0 && (size_t) seq_id < seqs_.size()) {
            seqs_[(size_t) seq_id].reset();
        }
    }

    bool draft(
            int32_t seq_id,
            const std::vector<int32_t> & prompt,
            int32_t id_last,
            int32_t dp_n_max,
            std::vector<int32_t> & out) {
        if (seq_id < 0 || (size_t) seq_id >= seqs_.size()) {
            return false;
        }
        const bool hit = seqs_[(size_t) seq_id].draft(prompt, id_last, dp_n_max, out);
        maybe_log_periodic(seq_id, false);
        return hit;
    }

    void accept(int32_t seq_id, uint16_t n_accepted, bool is_other) {
        if (seq_id >= 0 && (size_t) seq_id < seqs_.size()) {
            seqs_[(size_t) seq_id].on_accept(n_accepted, is_other);
        }
    }

    void log_summary(const char * tag = "final") const {
        if (!cfg_.enabled || !cfg_.stats) {
            return;
        }
        paoai_copy_lookup_stats agg = aggregate_stats();
        if (agg.calls == 0) {
            return;
        }
        const double hit_pct  = 100.0 * (double) agg.hits / (double) agg.calls;
        const double mean_acc = agg.acc_rounds > 0 ? (1.0 + (double) agg.acc_toks / (double) agg.acc_rounds) : 0.0;
        const double avg_us   = (double) agg.total_ns / (1000.0 * (double) agg.calls);
        const double max_us   = (double) agg.max_ns / 1000.0;
        std::fprintf(stderr,
                     "paoai-copy-stats: tag=%s calls=%" PRIu64 " hits=%" PRIu64 " hit_pct=%.2f cd_skips=%" PRIu64
                     " resets=%" PRIu64 " draft_toks=%" PRIu64 " acc_rounds=%" PRIu64 " acc_toks=%" PRIu64
                     " mean_acc=%.3f avg_us=%.2f max_us=%.2f buckets=%llu/%llu/%llu/%llu\n",
                     tag, agg.calls, agg.hits, hit_pct, agg.cd_skips, agg.resets,
                     agg.draft_toks, agg.acc_rounds, agg.acc_toks, mean_acc, avg_us, max_us,
                     (unsigned long long) agg.b5, (unsigned long long) agg.b10,
                     (unsigned long long) agg.b15, (unsigned long long) agg.bother);
        std::fflush(stderr);
    }

    paoai_copy_lookup_stats aggregate_stats() const {
        paoai_copy_lookup_stats agg;
        for (const auto & s : seqs_) {
            const auto & st = s.stats();
            agg.calls += st.calls;
            agg.hits += st.hits;
            agg.cd_skips += st.cd_skips;
            agg.resets += st.resets;
            agg.draft_toks += st.draft_toks;
            agg.acc_rounds += st.acc_rounds;
            agg.acc_toks += st.acc_toks;
            agg.total_ns += st.total_ns;
            if (st.max_ns > agg.max_ns) {
                agg.max_ns = st.max_ns;
            }
            agg.b5 += st.b5;
            agg.b10 += st.b10;
            agg.b15 += st.b15;
            agg.bother += st.bother;
        }
        return agg;
    }

private:
    void maybe_log_periodic(int32_t /*seq_id*/, bool force) {
        if (!cfg_.enabled || !cfg_.stats) {
            return;
        }
        const auto agg = aggregate_stats();
        if (force || (agg.calls > 0 && (agg.calls % 50ULL) == 0ULL)) {
            log_summary("periodic");
        }
    }

    paoai_copy_lookup_config           cfg_;
    std::vector<paoai_copy_lookup_seq> seqs_;
};
