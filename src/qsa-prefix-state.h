#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <vector>

struct qsa_prefix_state {
    bool valid = true;
    int32_t sequence = -1;
    // position of cells[0]: 0, or a multiple of 4 when the run starts mid-sequence (R2w-2b: a helper that reads only
    // the end of a long prompt). Block b covers positions origin + 4b .. origin + 4b + 3; begin/end stay absolute.
    int32_t origin = 0;
    int32_t begin = 0, end = 0;
    size_t previous_size = 0;
    std::vector<int32_t> cells;
    std::vector<int32_t> positions;
    std::vector<int32_t> block_positions;

    explicit qsa_prefix_state(size_t capacity = 0) : positions(capacity, -1) {}
    void reset() {
        valid = true; sequence = -1; origin = 0; begin = end = 0; previous_size = 0;
        cells.clear(); block_positions.clear(); std::fill(positions.begin(), positions.end(), -1);
    }
    void invalidate() { valid = false; }
    int32_t end_pos() const { return origin + (int32_t) cells.size(); }
    void truncate(size_t size) {
        size = std::min(size, cells.size());
        for (size_t i = size; i < cells.size(); ++i) { positions[cells[i]] = -1; }
        cells.resize(size); block_positions.resize(size/4);
        if (cells.empty()) { sequence = -1; origin = 0; }
    }
    // drop every position >= pos
    void truncate_from(int32_t pos) { truncate(size_t(std::max(0, pos - origin))); }
    // allow_origin: an empty prefix may start at a position > 0 that is a multiple of 4 (else only at 0, as before)
    bool apply(int32_t seq, int32_t start, const std::vector<uint32_t> & slots, bool allow_origin = false) {
        const int32_t base  = valid && cells.empty() && allow_origin && start > 0 && start % 4 == 0 ? start : origin;
        const int32_t first = start - base;
        if (!valid || slots.empty() || first < 0 || size_t(first) > cells.size() ||
            (sequence >= 0 && sequence != seq) || size_t(first)+slots.size() > positions.size()) {
            invalidate(); return false;
        }
        const int32_t finish = first + slots.size();
        for (size_t i = 0; i < slots.size(); ++i) {
            const uint32_t cell = slots[i];
            if (cell >= positions.size()) { invalidate(); return false; }
            const int32_t old = positions[cell];
            if (old >= 0 && (old < first || old >= finish)) { invalidate(); return false; }
        }
        for (size_t i = first; i < std::min(size_t(finish), cells.size()); ++i) {
            if (slots[i-first] != uint32_t(cells[i])) { invalidate(); return false; }
        }
        previous_size = cells.size(); origin = base; begin = start; end = start + (int32_t) slots.size(); sequence = seq;
        for (size_t i = first; i < std::min(size_t(finish), cells.size()); ++i) { positions[cells[i]] = -1; }
        cells.resize(std::max(cells.size(), size_t(finish)), -1);
        for (size_t i = 0; i < slots.size(); ++i) {
            if (positions[slots[i]] >= 0) { invalidate(); return false; }
            cells[first+i] = slots[i]; positions[slots[i]] = first+i;
        }
        while (block_positions.size() < cells.size()/4) { block_positions.push_back(origin + (int32_t) block_positions.size()*4); }
        return true;
    }
};
