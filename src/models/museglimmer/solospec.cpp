// src/models/museglimmer/solospec.cpp - SoloSpec (solospec.hpp): the adapter to the card, a session's windows with their mask
// rows, and the drafts those leave.
#include "models/museglimmer/solospec.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "models/museglimmer/session_internal.hpp"

#include <cmath>
#include <filesystem>

namespace basalt::models::museglimmer {
namespace {

float half_to_f32(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
    return h & 0x8000 ? -v : v;
}
uint16_t f32_to_bf16(float x) {   // to nearest, ties to even
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

}  // namespace

static int g_solo_depth = 0;
int solo_depth() { return g_solo_depth; }
void set_solo_depth(int d) { g_solo_depth = std::clamp(d, 0, kSoloDepth); }

bool MuseGlimmerModel::load_solo(const std::string& pack_path, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, up = qd + 2 * kd, R = kSoloRank;
    const std::u8string p8(pack_path.begin(), pack_path.end());
    const std::u8string f8 = (std::filesystem::path(p8).parent_path() / kSoloFile).u8string();
    try {
        const GgufFile f(std::string(f8.begin(), f8.end()));
        const MetaValue* alpha = f.get("adapter.lora.alpha");
        std::vector<uint16_t> table(65536);
        for (uint32_t i = 0; i < 65536; ++i) table[i] = f32_to_bf16(half_to_f32((uint16_t) i));
        const auto data = [&](const std::string& name, int64_t in, int64_t rows) {
            const TensorInfo* t = f.find(name);
            if (!t || t->type != 1 || t->shape.size() != 2 || (int64_t) t->shape[0] != in || (int64_t) t->shape[1] != rows)
                throw std::runtime_error(name + " is not F16 [" + std::to_string(rows) + "][" + std::to_string(in) + "]");
            return reinterpret_cast<const uint16_t*>(f.tensor_data(*t));
        };
        const size_t per = (size_t) (3 * R * E + R * up + R * qd + R * E);
        uint16_t* dev = (uint16_t*) device_buf(per * g.n_layers * 2);
        if (!dev) throw std::runtime_error("out of device memory");
        auto w = std::make_unique<SoloWeights>();
        w->depth = solo_depth();
        w->scale = (alpha ? (float) alpha->f : 2.0f * R) / (float) R;
        std::vector<uint16_t> h(per);
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".attn_";
            uint16_t *in_a = h.data(), *in_b = in_a + 3 * R * E, *out_a = in_b + R * up, *out_b = out_a + R * qd;
            const auto down = [&](const std::string& name, int64_t in, uint16_t* to) {
                const uint16_t* s = data(name + ".weight.lora_a", in, R);
                for (int64_t i = 0; i < R * in; ++i) to[i] = table[s[i]];
            };
            // transposed: [R][out]. `turned` (q and k): the GGUF holds a head's rotary pairs side by side, the pack in halves
            const auto lift = [&](const std::string& name, int64_t out, uint16_t* to, int64_t ld, bool turned) {
                const uint16_t* s = data(name + ".weight.lora_b", R, out);
                for (int64_t o = 0; o < out; ++o) {
                    const int64_t i = o % g.hd, at = turned ? o - i + i / 2 + (i % 2) * (g.hd / 2) : o;
                    for (int64_t k = 0; k < R; ++k) to[k * ld + at] = table[s[o * R + k]];
                }
            };
            down(b + "q", E, in_a), down(b + "k", E, in_a + R * E), down(b + "v", E, in_a + 2 * R * E);
            lift(b + "q", qd, in_b, up, true), lift(b + "k", kd, in_b + qd, up, true), lift(b + "v", kd, in_b + qd + kd, up, false);
            down(b + "output", qd, out_a), lift(b + "output", E, out_b, E, false);
            uint16_t* d = dev + (size_t) l * per;
            if (core::device_copy(d, h.data(), per * 2, cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("the copy failed");
            w->layers.push_back({d, d + 3 * R * E, d + 3 * R * E + R * up, d + 3 * R * E + R * up + R * qd});
        }
        weight_bytes_ += per * g.n_layers * 2;
        basalt::log::info("basalt museglimmer", "drafter: SoloSpec, %d drafts a window, %.2f GiB on the card", w->depth,
                          (double) (per * g.n_layers * 2) / (double) (1ull << 30));
        solo_ = std::move(w);
    } catch (const std::exception& e) {
        cudaGetLastError();
        err = std::string("solospec: ") + e.what();
        return false;
    }
    return true;
}

bool Session::solo_init() {
    if (!m_.solo()) return true;
    bool ok = true;
    solo_ids_ = (int32_t*) alloc(kRows * 4, ok), solo_p_ = (float*) alloc(kRows * 4, ok);
    void* h = nullptr;
    if (!ok || cudaMallocHost(&h, (size_t) kRows * 8) != cudaSuccess) return false;
    pinned_.push_back(h);
    solo_ids_h_ = (int32_t*) h, solo_p_h_ = (float*) h + kRows;
    if (cudaMallocHost((void**) &tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4) != cudaSuccess) return false;
    pinned_.push_back(tree_h_);
    return true;
}

// The adapter's part of the mask rows' q, k and v (after the projection, from its normed input). The MLP's and the output
// product's rows are free here.
void Session::solo_in(Shared& x, int l, int rows, cudaStream_t st) {
    const SoloWeights& s = *m_.solo();
    const SoloLayer& w = s.layers[(size_t) l];
    const int64_t E = g_.n_embd, qd = (int64_t) g_.n_head * g_.hd, kd = (int64_t) g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    const int V = solo_v_, D = rows - V;
    bk::rms_norm_rows(x.x + (size_t) V * E, m_.layer(l).attn_norm, D, (int) E, g_.rms_eps, x.mlp, st);
    bk::bf16_gemv_fp32_mmvf_multi(x.mlp, E, w.in_a, x.tmp, 3 * kSoloRank, E, 3 * kSoloRank, D, st);
    solo_up({x.qg + (size_t) V * QG, QG, x.tmp, 3 * kSoloRank, w.in_b, (int) (qd + 2 * kd), (int) qd, (int) kd, (int) qd, s.scale}, D, st);
}

// ... and of their attention outputs (x.tmp), from the gated heads attn_decode left in x.mlp
void Session::solo_out(Shared& x, int l, int rows, cudaStream_t st) {
    const SoloWeights& s = *m_.solo();
    const SoloLayer& w = s.layers[(size_t) l];
    const int64_t E = g_.n_embd, qd = (int64_t) g_.n_head * g_.hd;
    const int V = solo_v_, D = rows - V;
    float* z = x.mlp + (size_t) D * qd;
    bk::bf16_gemv_fp32_mmvf_multi(x.mlp, qd, w.out_a, z, kSoloRank, qd, kSoloRank, D, st);
    solo_up({x.tmp + (size_t) V * E, E, z, kSoloRank, w.out_b, (int) E, (int) E, 1, 0, s.scale}, D, st);
}

// Row t < V is the request's token t; row V + i a mask at the position after row i. Every row's k and v sit in the cell of
// r.pos + t (prep's key table), so a verified row's keys are a plain window's and the mask rows, attending as the window's
// last row, see them all. The cells past the kept rows are the next window's to write.
bool Session::solo_window(const model::DecodeRequest& r, model::Result& res) {
    const int V = r.n_tokens, d = m_.solo()->depth, T = 2 * V + d;
    if (T > kRows || r.pos + T > m_.context() || !(r.row_tokens || (V == 1 && r.next_token)) || !kv_back(r.pos + T).ok()) return false;
    int32_t tok[kRows], pos[kRows];
    int32_t* at = tree_h_ + (size_t) kRows * kTreeSlots;   // the rows' rotary positions
    for (int t = 0; t < T; ++t) {
        const int depth = t < V ? t : t - V + 1;
        tok[t] = t < V ? r.tokens[t] : kSoloMask;
        pos[t] = (int32_t) (r.pos + (t < V ? t : T - 1));
        at[t] = (int32_t) (r.pos + depth);
        int32_t* row = tree_h_ + (size_t) t * kTreeSlots;
        row[0] = (int32_t) r.pos;
        row[1 + depth] = (int32_t) (r.pos + t);
    }
    std::string err;
    solo_v_ = V;
    const bool ran = forward(tok, T, r.pos, T, err, pos, true);
    solo_v_ = 0;
    if (!ran) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    head_rows_ = V;
    const int n = V + d - 1;   // mask row V predicts the window's own next token: the drafts begin after it
    float* lg = logits_ + (size_t) (V + 1) * g_.n_vocab;
    solo_mask(lg, g_.n_vocab, n, kSoloMask, stream_);
    if (!bk::sample_greedy_top_prob(lg, n, g_.n_vocab, nullptr, solo_ids_, solo_p_, stream_)) {
        res = {model::Status::Error, "museglimmer: solospec needs a card with thread-block clusters"};
        return true;
    }
    cudaMemcpyAsync(solo_ids_h_, solo_ids_, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(solo_p_h_, solo_p_, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    const int32_t* p = draw(r, 0, V, err, stream_);
    if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: the pick failed"};
        return true;
    }
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + V);
    if (r.row_tokens) std::copy(p, p + V, r.row_tokens);
    if (r.next_token) *r.next_token = p[V - 1];
    if (r.logits && core::device_copy(r.logits, logits_ + (size_t) (V - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: copying the logits failed"};
        return true;
    }
    solo_w0_ = r.pos, solo_rows_ = V;
    res = {};
    return true;
}

// The drafts after `pos`, the position of the last window's pick after its kept rows.
void Session::solo_begin(int64_t pos) {
    const int64_t a = pos - solo_w0_ - 1;
    solo_n_ = solo_rows_ > 0 && a >= 0 && a < solo_rows_ ? m_.solo()->depth : 0;
    solo_at_ = (int) a;
}

void Session::solo_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = std::min(solo_n_, max_n);
    // every draft at the chance 2, a tree's mark: the window takes them all (its mask rows, the larger part of its cost, run
    // whatever it verifies)
    for (int i = 0; i < n; ++i) ids[i] = solo_ids_h_[solo_at_ + i], conf[i] = 2.0f;
    solo_n_ = 0;
}

}  // namespace basalt::models::museglimmer
