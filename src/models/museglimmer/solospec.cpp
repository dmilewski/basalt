// src/models/museglimmer/solospec.cpp - SoloSpec (solospec.hpp): the adapter to the card, a session's windows with their mask
// rows, and the drafts those leave.
#include "models/museglimmer/solospec.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "models/museglimmer/session_internal.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>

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

constexpr float kSoloPairWeight = 0.4f;   // the pair counts beside a mask row's own chances
constexpr float kSoloSharp = 0.7f;        // drawn drafts: at this part of the reply's temperature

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
        const std::filesystem::path pairs = std::filesystem::path(p8).parent_path() / kSoloPairsFile;
        if (std::filesystem::exists(pairs)) {
            if (!w->pairs.read(pairs, g.n_vocab)) throw std::runtime_error(std::string(kSoloPairsFile) + " is not a pair table of this vocabulary");
            basalt::log::info("basalt museglimmer", "drafter: %zu token pairs reorder the drafts", w->pairs.second.size());
        }
        const std::filesystem::path head = std::filesystem::path(p8).parent_path() / kSoloHeadFile;
        if (!w->pairs.empty() && std::filesystem::exists(head)) {
            if (!w->head.read(head, g.n_vocab) || w->head.width != E) throw std::runtime_error(std::string(kSoloHeadFile) + " is not a head for this model");
            const std::vector<float> ones((size_t) E, 1.f);
            const size_t n = w->head.state.size() * 2;
            uint8_t* at = (uint8_t*) device_buf(n + (size_t) E * 4);
            if (!at || core::device_copy(at, w->head.state.data(), n, cudaMemcpyHostToDevice) != cudaSuccess ||
                core::device_copy(at + n, ones.data(), (size_t) E * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("no room for the head");
            w->head_state = (const uint16_t*) at, w->ones = (const float*) (at + n);
            w->head.state = {}, weight_bytes_ += n + (size_t) E * 4;
            basalt::log::info("basalt museglimmer", "drafter: a trained head (rank %d) reorders the drafts", w->head.rank);
        }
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
    constexpr size_t kIds = kSoloDepth * (1 + kSoloDraw), kQ = kSoloDepth * kSoloDraw;
    solo_ids_ = (int32_t*) alloc((kIds + kRows) * 4, ok), solo_q_ = (float*) alloc(kQ * 4, ok);
    void* h = nullptr;
    if (!ok || cudaMemset(solo_ids_, 0, (kIds + kRows) * 4) != cudaSuccess ||
        cudaMallocHost(&h, (kIds + kQ + (size_t) kRows * bk::kLogprobStride) * 4) != cudaSuccess) return false;
    pinned_.push_back(h);
    if (const SoloHead& hd = m_.solo()->head; !hd.empty()) {
        const size_t n = (size_t) kRows * 2 * hd.rank * 4;
        void* s = nullptr;
        solo_st_ = (float*) alloc(n, ok);
        if (!ok || cudaMallocHost(&s, n) != cudaSuccess) return false;
        pinned_.push_back(s), solo_st_h_ = (float*) s;
    }
    solo_ids_h_ = (int32_t*) h, solo_q_h_ = (float*) h + kIds, solo_lp_h_ = solo_q_h_ + kQ;
    if (cudaMallocHost((void**) &tree_h_, (size_t) m_.window_rows() * (kTreeSlots + 1) * 4) != cudaSuccess) return false;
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

// Row t < V is the request's token t; mask row i the position after row i. Every row's k and v sit in the cell of r.pos + t
// (prep's key table), the mask rows after the V, so a verified row's keys are a plain window's and the mask rows, attending
// as the window's last row, see them all. The cells past the kept rows are the next window's to write.
void Session::solo_lay(const model::DecodeRequest& r, int d, int v0, int m0, int32_t* tok, int32_t* pos, int32_t* table, int size) {
    const int V = r.n_tokens, T = d > 0 ? 2 * V + d : V;
    int32_t* at = table + (size_t) size * kTreeSlots;   // the rows' rotary positions
    for (int t = 0; t < T; ++t) {
        const int depth = t < V ? t : t - V + 1, i = t < V ? v0 + t : m0 + t - V;
        tok[i] = t < V ? r.tokens[t] : kSoloMask;
        pos[i] = (int32_t) (r.pos + (t < V ? t : T - 1));
        at[i] = (int32_t) (r.pos + depth);
        int32_t* row = table + (size_t) i * kTreeSlots;
        row[0] = (int32_t) r.pos;
        row[1 + depth] = (int32_t) (r.pos + t);
    }
}

const int32_t* Session::solo_draw(const model::DecodeRequest& r, int d, float* lg, const float* x, std::string& err, cudaStream_t st) {
    const int V = r.n_tokens, n = V + d - 1;
    // drawn drafts are kept each by min(1, p / q) (sampler.hpp): the reply's distribution stays the model's
    bool own = r.drawn_drafts && solo_temp_ > 0.f;
    for (int t = 1; t < V && own; ++t) own = r.tokens[t] == solo_ids_h_[t - 1];
    solo_test_ = own ? V - 1 : 0;
    if (own) {
        cudaMemcpyAsync(solo_ids_, solo_ids_h_, kSoloDepth * (1 + kSoloDraw) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(solo_q_, solo_q_h_, kSoloDepth * kSoloDraw * 4, cudaMemcpyHostToDevice, st);
    }
    const int32_t* p = draw(r, 0, V, err, st);
    solo_test_ = 0;
    float* lp = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    solo_mask(lg, g_.n_vocab, n, kSoloMask, st);
    if (p) bk::row_logprobs(lg, n, g_.n_vocab, solo_ids_ + kSoloDepth * (1 + kSoloDraw), kSoloBest, lp, lp_, st);
    if (const SoloWeights& s = *m_.solo(); !s.head.empty()) {   // the draft rows' last states, at an rms of 1, into the head's products
        const int64_t E = g_.n_embd, R2 = 2 * s.head.rank;
        bk::rms_norm_rows(x, s.ones, n, (int) E, 1e-12f, x_->mlp, st);
        bk::bf16_gemv_fp32_mmvf_multi(x_->mlp, E, s.head_state, solo_st_, R2, E, R2, n, st);
        cudaMemcpyAsync(solo_st_h_, solo_st_, (size_t) (n * R2) * 4, cudaMemcpyDeviceToHost, st);
    }
    if (p && cudaMemcpyAsync(solo_lp_h_, lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess) return p;
    err = "the pick failed";
    return nullptr;
}

void Session::solo_keep(const model::DecodeRequest& r, int d) {
    const bool drawn = r.sampling && r.sampling->draw_drafts && !r.sampling->greedy && r.sampling->temperature > 0.f;
    solo_temp_ = drawn ? r.sampling->temperature * kSoloSharp : 0.f;
    solo_seed_ = drawn ? r.sampling->seed : 0;
    solo_w0_ = r.pos, solo_rows_ = r.n_tokens, solo_d_ = d;
}

bool Session::solo_window(const model::DecodeRequest& r, model::Result& res) {
    const int V = r.n_tokens, d = m_.solo()->depth, T = 2 * V + d;
    if (T > kRows || r.pos + T > m_.context() || !(r.row_tokens || (V == 1 && r.next_token)) || !kv_back(r.pos + T).ok()) return false;
    int32_t tok[kRows], pos[kRows];
    solo_lay(r, d, 0, V, tok, pos, tree_h_, x_->tree_rows);
    std::string err;
    solo_v_ = V;
    const bool ran = forward(tok, T, r.pos, T, err, pos, true);
    solo_v_ = 0;
    if (!ran) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    head_rows_ = V;
    // mask row V predicts the window's own next token: the drafts begin after it
    const int32_t* p = solo_draw(r, d, logits_ + (size_t) (V + 1) * g_.n_vocab, x_->x + (size_t) (V + 1) * g_.n_embd, err, stream_);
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
    solo_keep(r, d);
    res = {};
    return true;
}

// The windows of several sessions as one: the rows of all, as the batch driver lays them, then the mask rows of all. A session
// that takes copied drafts or reads its prompt has no mask rows; when none has, the driver runs the window.
bool Session::batch_own(model::ModelSession* const* peers, const model::DecodeRequest* reqs, int n, model::Result& res) {
    if (!m_.solo() || n < 2 || n > kSoloSlots) return false;
    Session* ss[kSoloSlots];
    int d[kSoloSlots] = {}, head[kSoloSlots] = {}, V = 0, M = 0;
    for (int i = 0; i < n; ++i) {
        ss[i] = static_cast<Session*>(peers[i]);
        const model::DecodeRequest& r = reqs[i];
        const int v = r.n_tokens, most = std::min(m_.solo()->depth, solo_shared_drafts(n)), T = 2 * v + most;
        if ((r.row_tokens || (v == 1 && r.next_token)) && T <= kRows && !ss[i]->stale_ && r.pos + T <= m_.context() &&
            ss[i]->kv_back(r.pos + T).ok())
            d[i] = most, M += v + most;
        head[i] = r.row_tokens ? v : (r.next_token || r.logits) ? 1 : 0;
        V += v;
    }
    if (n > 2 && V <= kRows)
        for (int k = 0; k < n && V + M > kRows; ++k) {
            const int i = sh_->solo_turn++ % n;
            if (d[i] > 0) M -= reqs[i].n_tokens + d[i], d[i] = 0;
        }
    if (M == 0 || V + M > sh_->R) return false;
    const auto fail = [&](model::Status s, const std::string& e) {
        res = {s, "museglimmer: " + e};
        return true;
    };
    std::string err;
    model::BatchWindow w;
    if (!w.build(reqs, n, sh_->R, m_.context(), err)) return fail(model::Status::Error, err);
    for (int i = 0; i < n; ++i)
        if (!ss[i]->batch_reserve(reqs[i], err)) return fail(model::Status::Refused, err);
    for (int i = 1; i < n; ++i)
        if (cudaStreamSynchronize(ss[i]->stream_) != cudaSuccess) return fail(model::Status::Error, "a session's stream failed");
    int32_t tok[kSoloSlots * kRows], pos[kSoloSlots * kRows];
    SoloSegs segs;
    std::vector<uint64_t> key{(uint64_t) kSoloMask};   // no batch window's key starts with it: theirs is a power of two
    int m0[kSoloSlots];
    for (int i = 0; i < n; ++i) segs.at.row0[segs.at.n] = w.segs[(size_t) i].row0, segs.ss[segs.at.n++] = ss[i];
    for (int i = 0, at = V; i < n; ++i) {
        m0[i] = at;
        solo_lay(reqs[i], d[i], w.segs[(size_t) i].row0, at, tok, pos, tree_h_, x_->tree_rows);
        key.insert(key.end(), {(uint64_t) (uintptr_t) ss[i], (uint64_t) reqs[i].n_tokens, (uint64_t) d[i]});
        if (d[i] == 0) continue;
        segs.at.row0[segs.at.n] = at, segs.ss[segs.at.n++] = ss[i];
        at += reqs[i].n_tokens + d[i];
    }
    segs.at.row0[segs.at.n] = V + M;
    stage(tok, V + M, 0, pos);
    cudaMemcpyAsync(x_->tree, tree_h_, (size_t) x_->tree_rows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, stream_);
    solo_segs_ = &segs, solo_v_ = V;
    const bool ran = solo_shared(key, V + M, err);
    solo_segs_ = nullptr, solo_v_ = 0;
    if (!ran) {
        cudaStreamSynchronize(stream_);
        return fail(model::Status::Error, err);
    }
    model::BatchSession* bs[kSoloSlots] = {};
    std::copy(ss, ss + n, bs);
    const model::BatchView v{w, bs, reqs, head, n, stream_};
    const int32_t* p[kSoloSlots] = {};
    for (int i = 0; i < n; ++i) {
        ss[i]->batch_take(v, i);
        if (d[i] > 0) {
            const size_t row = (size_t) (m0[i] + 1);
            p[i] = ss[i]->solo_draw(reqs[i], d[i], sh_->blog + row * g_.n_vocab, x_->x + row * g_.n_embd, err, stream_);
        } else if (head[i] > 0) {
            p[i] = ss[i]->batch_draw(v, i, err);
        }
        if (head[i] > 0 && !p[i]) return fail(model::Status::Error, err);
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return fail(model::Status::Error, "the window failed");
    for (int i = 0; i < n; ++i) {
        if (head[i] > 0 && reqs[i].row_tokens) std::copy(p[i], p[i] + head[i], reqs[i].row_tokens);
        if (head[i] > 0 && reqs[i].next_token) *reqs[i].next_token = p[i][head[i] - 1];
        if (d[i] > 0) ss[i]->solo_keep(reqs[i], d[i]);
        else ss[i]->solo_rows_ = 0;
    }
    res = {};
    return true;
}

// As the batch driver runs a composition: its first window as launched, then by a graph; as launched too while a prompt chunk
// reads beside it or when the card has no room for the graph.
bool Session::solo_shared(const std::vector<uint64_t>& key, int rows, std::string& err) {
    model::BatchShared& b = sh_->batch;
    if (core::CapturedGraph* g = b.graphs.find(key)) return g->launch(stream_, err) && check(err);
    uint8_t* seen = b.seen.find(key);
    if (!seen) b.seen.insert(key, uint8_t(model::BatchShared::kSeenOnce));
    if (!seen || *seen == model::BatchShared::kGraphless || model::batch_capture_held().load(std::memory_order_relaxed)) {
        body(rows, rows, sh_->blog, true);
        return check(err);
    }
    core::CapturedGraph g;
    if (!g.begin(stream_, err)) return false;
    body(rows, rows, sh_->blog, true);
    if (!g.end(stream_, err)) {
        if (g.status() != cudaErrorMemoryAllocation) return false;
        cudaGetLastError();
        err.clear();
        *seen = model::BatchShared::kGraphless;
        body(rows, rows, sh_->blog, true);
        return check(err);
    }
    return b.graphs.insert(key, std::move(g)).launch(stream_, err) && check(err);
}

// The drafts after `anchor`, the last window's pick after its kept rows, at `pos`: the mask rows' candidates in turn, each
// reordered by the token now in front of it, the best taken or, for a sampled request, one drawn.
void Session::solo_begin(int32_t anchor, int64_t pos) {
    const int64_t a = pos - solo_w0_ - 1;
    solo_n_ = solo_rows_ > 0 && a >= 0 && a < solo_rows_ ? solo_d_ : 0;
    const SoloPairs& pairs = m_.solo()->pairs;
    const SoloHead& head = m_.solo()->head;
    std::mt19937_64 rng(solo_seed_ ^ ((uint64_t) pos * 0x9e3779b97f4a7c15ull));
    int32_t prev = anchor;
    for (int i = 0; i < solo_n_; ++i) {
        const float* row = solo_lp_h_ + (size_t) (a + i) * bk::kLogprobStride + 2;   // (id, log probability), the best first
        std::pair<float, int32_t> c[kSoloBest];
        float lp[kSoloBest], gain[kSoloBest], by_head[kSoloBest];
        int32_t id[kSoloBest];
        const bool trained = !head.empty();
        int n = 0;
        for (; n < (trained ? kSoloBest / 2 : kSoloBest); ++n) {   // the head knows the best 32
            std::memcpy(&id[n], row + 2 * n, 4);
            lp[n] = row[2 * n + 1];
            if (id[n] < 0 || !std::isfinite(lp[n])) break;
            gain[n] = pairs.empty() ? 0.f : pairs.gain(prev, id[n]);
        }
        if (trained) head.score(i, prev, id, lp, gain, solo_st_h_ + (size_t) (a + i) * 2 * head.rank, n, by_head);
        for (int k = 0; k < n; ++k) {
            const float table = lp[k] + kSoloPairWeight * gain[k];
            c[k] = {trained ? 0.5f * (table + by_head[k]) : table, id[k]};
        }
        if (n == 0) {
            solo_n_ = i;
            break;
        }
        const int m = std::min(n, kSoloDraw);
        std::partial_sort(c, c + m, c + n, [](const auto& x, const auto& y) { return x.first > y.first; });
        int pick = 0;
        if (solo_temp_ > 0.f) {
            int32_t* ids = solo_ids_h_ + kSoloDepth + i * kSoloDraw;
            float *q = solo_q_h_ + i * kSoloDraw, sum = 0.f;
            for (int k = 0; k < kSoloDraw; ++k) {
                ids[k] = k < m ? c[k].second : -1;
                q[k] = k < m ? std::exp((c[k].first - c[0].first) / solo_temp_) : 0.f;
                sum += q[k];
            }
            float left = std::uniform_real_distribution<float>(0.f, sum)(rng);
            for (int k = 0; k < m; ++k) {
                if (q[k] <= 0.f) break;
                pick = k;
                if ((left -= q[k]) < 0.f) break;
            }
            for (int k = 0; k < m; ++k) q[k] /= sum;
        }
        prev = solo_ids_h_[i] = c[pick].second;
    }
}

void Session::solo_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = std::min(solo_n_, max_n);
    // every draft at the chance 2, a tree's mark: the window takes them all (its mask rows, the larger part of its cost, run
    // whatever it verifies)
    for (int i = 0; i < n; ++i) ids[i] = solo_ids_h_[i], conf[i] = 2.0f;
    solo_n_ = 0;
}

}  // namespace basalt::models::museglimmer
