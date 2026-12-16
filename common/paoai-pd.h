// PaoAI (Mini-spec PD, roadmap § 6l-R.24): the keep-or-redraw step of probabilistic drafting, in one function with no engine
// state, so a CPU test can drive it with synthetic p and q (research/fn-runtime-6lr/mtp/test_pd_reject.cpp); plus the mode's
// counters, its verify switch (PAOAI_PD_VERIFY=1) and its two log lines (paoai_pd_mode: at start, paoai_pd: at exit).
// The keep-or-redraw logic is adapted from llama.cpp PR #27694 (common_sampler_sample_and_accept_n_rejection; MIT License,
// Copyright (c) 2023-2026 The ggml authors) and makes the same draws in the same order.
// PaoAI changes: Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT. PaoAI engine (MIT).
#pragma once

#include "llama.h"

#include <cstddef>
#include <random>
#include <vector>

enum paoai_pd_outcome {
    PAOAI_PD_KEPT_RATIO    = 0, // p(x) >= q(x): kept without a draw
    PAOAI_PD_KEPT_DRAW     = 1, // kept by the draw u < p(x)/q(x)
    PAOAI_PD_REDRAW        = 2, // rejected: drawn from norm(max(0, p - q))
    PAOAI_PD_RESIDUAL_EMPTY = 3, // rejected and the residual is empty: the target's own pick
};

struct paoai_pd_result {
    llama_token      id;
    paoai_pd_outcome outcome;
};

inline float paoai_pd_prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Keep the drafted token x with probability min(1, p(x)/q(x)), else draw from norm(max(0, p - q)); the output follows p exactly.
//   p      : the target's candidates with their probabilities (already masked by a grammar and renormalised, if any)
//   q      : the draft's candidates with the probabilities the draft token was drawn from
//   id_tgt : the target's own pick at this position, used when the residual is empty
//   rng    : the target sampler's own stream (one draw to keep when p(x) < q(x), one draw from the residual)
inline paoai_pd_result paoai_pd_keep_or_redraw(const std::vector<llama_token_data> & p, const std::vector<llama_token_data> & q,
                                               llama_token draft_id, llama_token id_tgt, std::mt19937 & rng) {
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // q_x is never 0 for a token the draft produced, but guard the divide
    const float q_x = paoai_pd_prob_of(q.data(), q.size(), draft_id);
    const float p_x = paoai_pd_prob_of(p.data(), p.size(), draft_id);

    if (q_x > 0.0f && p_x >= q_x) {
        return { draft_id, PAOAI_PD_KEPT_RATIO };
    }
    if (q_x > 0.0f && uni(rng) < p_x / q_x) {
        return { draft_id, PAOAI_PD_KEPT_DRAW };
    }

    // rejected: tokens outside q's support keep all of p
    std::vector<llama_token_data> residual;
    float sum = 0.0f;
    for (const auto & e : p) {
        const float r = e.p - paoai_pd_prob_of(q.data(), q.size(), e.id);
        if (r > 0.0f) {
            residual.push_back({ e.id, 0.0f, r });
            sum += r;
        }
    }

    if (!(sum > 0.0f)) {
        return { id_tgt, PAOAI_PD_RESIDUAL_EMPTY };
    }

    float u = uni(rng) * sum;
    llama_token id = residual.back().id;
    for (const auto & e : residual) {
        u -= e.p;
        if (u <= 0.0f) {
            id = e.id;
            break;
        }
    }
    return { id, PAOAI_PD_REDRAW };
}

// the mode's state lives in common/sampling.cpp (one copy for the whole process)
void paoai_pd_mode_note(bool probabilistic);   // called once when the drafter is set up; prints paoai_pd_mode: when on
bool paoai_pd_verify();                         // PAOAI_PD_VERIFY=1, read once
void paoai_pd_count(paoai_pd_outcome outcome);  // one call per drafted token that reached the step
void paoai_pd_count_match();                    // a check above temperature 0 that had no candidates (the exact-match branch)
// the checks of PAOAI_PD_VERIFY=1 and the sums for the exit line; aborts at the first failure when the switch is on; only reads
void paoai_pd_check(llama_token draft_id, const std::vector<llama_token_data> & q, const llama_token_data * p, size_t n_p);
