// src/models/museglimmer/solohead.hpp - what reorders a SoloSpec mask row's candidates once the token in front of them is known:
// a table of token pairs and a small head trained on logged drafts (after LiteTree, SoloSpec, A.2). Host only.
#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace basalt::models::museglimmer {

/// How often a token follows another in the model's own answers, or how much chance the model gave it there.
struct SoloPairs {
    double tokens = 0;
    std::vector<float> count, before;     ///< [vocab] as a next token; as the token in front
    std::vector<uint32_t> start;          ///< [vocab + 1] a front token's range below
    std::vector<int32_t> second;          ///< the tokens after it, ascending
    std::vector<float> times;
    bool empty() const { return second.empty(); }
    bool read(const std::filesystem::path& file, int64_t vocab);
    /// log of how much likelier `next` is after `prev` than anywhere
    float gain(int32_t prev, int32_t next) const;
};

/// score = tau lp + lam gain + mlp(lp, gain, rank, depth) + cand[token] . mix gelu((front[prev] + depth) (1 + mul h) + add h)
struct SoloHead {
    static constexpr int kDepth = 4, kIn = 10, kMid = 64;
    int width = 0, rank = 0;              ///< of the state h, of the vectors
    std::vector<uint16_t> front, cand;    ///< [vocab][rank] bf16
    std::vector<uint16_t> state;          ///< [2 rank][width] bf16: mul, then add; the card takes these products
    std::vector<float> mul_b, add_b, mix, depth, tau, lam, w0, b0, w2;
    float b2 = 0.f;
    bool empty() const { return rank == 0; }
    bool read(const std::filesystem::path& file, int64_t vocab);
    /// n candidates in lp's order (best first), `gain` SoloPairs::gain of each, `h` the state's products [2 rank]
    void score(int depth, int32_t prev, const int32_t* ids, const float* lp, const float* gain, const float* h, int n, float* out) const;
};

}  // namespace basalt::models::museglimmer
