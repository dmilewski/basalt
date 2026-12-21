// src/models/museglimmer/solospec.hpp - SoloSpec drafting (NVIDIA): the target drafts for itself. A decode window holds its
// V verified rows, then V + d mask tokens at the positions after the first; a low-rank adapter on the attention's
// projections works on the mask rows alone, which see the whole window. Their picks are the next window's d drafts,
// whichever of the V - 1 drafts are kept. The verified rows are a plain window's: they see no mask row and no adapter.
//
// Sessions that run together share a window: their verified rows, then their mask rows, with solo_shared_drafts() drafts
// each, so that they fit the 16 rows the weights' kernel reads for the price of one. Where they do not (four sessions), some
// go without mask rows, in turn: such a session has no drafts in the next window.
//
// On with --solospec d (1 .. kSoloDepth): the adapter's GGUF (Muse-Glimmer-1.5-30B-SoloSpec-F16.gguf, oneiron-dev)
// beside the pack. One card, at most kSoloSlots sessions, in place of the pack's DFlash 2 drafter.
#pragma once

#include "models/museglimmer/solohead.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

constexpr int kSoloDepth = 4;   ///< a window of d + 1 verified rows takes 3 d + 2 of kRows
constexpr int kSoloSlots = 4;
/// A session's drafts in a window of `n` sessions: two take 3 + 5 rows each, more 2 + 3.
constexpr int solo_shared_drafts(int n) { return n > 2 ? 1 : 2; }
constexpr int32_t kSoloMask = 201818;
constexpr const char* kSoloFile = "Muse-Glimmer-1.5-30B-SoloSpec-F16.gguf";
constexpr const char* kSoloPairsFile = "Muse-Glimmer-1.5-30B-SoloSpec-pairs.bin";   ///< both optional, beside the adapter
constexpr const char* kSoloHeadFile = "Muse-Glimmer-1.5-30B-SoloSpec-head.bin";
constexpr int kSoloBest = 64;   ///< candidates a mask row gives
constexpr int kSoloDraw = 16;   ///< of them, those a draft is drawn from

/// A layer's pairs, BF16: the q, k and v downs in one [3 kSoloRank][n_embd], their ups in one [kSoloRank][q + k + v outputs]
struct SoloLayer {
    const uint16_t *in_a = nullptr, *in_b = nullptr;
    const uint16_t *out_a = nullptr, *out_b = nullptr;   ///< [kSoloRank][n_head hd], [kSoloRank][n_embd]
};
struct SoloWeights {
    int depth = 0;
    float scale = 1.f;
    std::vector<SoloLayer> layers;
    SoloPairs pairs;   ///< empty: none
    SoloHead head;     ///< empty: none; it reads the pairs too
    const uint16_t* head_state = nullptr;   ///< on the card: SoloHead::state
    const float* ones = nullptr;            ///< on the card: [n_embd]
};
/// The depth --solospec asks for, 0 when it is off.
int solo_depth();
void set_solo_depth(int d);

}  // namespace basalt::models::museglimmer
