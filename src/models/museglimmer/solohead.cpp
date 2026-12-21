// src/models/museglimmer/solohead.cpp - see solohead.hpp.
#include "models/museglimmer/solohead.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace basalt::models::museglimmer {
namespace {

template <class T>
bool take(std::ifstream& f, std::vector<T>& v, size_t n) {
    v.resize(n);
    return (bool) f.read((char*) v.data(), (std::streamsize) (n * sizeof(T)));
}
float gelu(float x) { return 0.5f * x * (1.f + std::erf(x * 0.70710678f)); }
void widen(const uint16_t* from, int n, float* to) {
    for (int i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) from[i] << 16;
        std::memcpy(to + i, &u, 4);
    }
}

}  // namespace

bool SoloPairs::read(const std::filesystem::path& file, int64_t vocab) {
    std::ifstream f(file, std::ios::binary);
    char magic[8];
    int32_t head[2];
    int64_t all = 0;
    if (!f.read(magic, 8) || std::memcmp(magic, "SOLOPAIR", 8) != 0 || !f.read((char*) head, 8) || head[0] < 1 || head[0] > 2 ||
        head[1] != vocab || !f.read((char*) &all, 8))
        return false;
    tokens = (double) all;
    const size_t V = (size_t) vocab;
    if (head[0] == 1) {   // plain counts
        std::vector<uint32_t> n;
        if (!take(f, n, V) || !take(f, start, V + 1) || !take(f, second, start.back())) return false;
        count.assign(n.begin(), n.end()), before = count;
        if (!take(f, n, second.size())) return false;
        times.assign(n.begin(), n.end());
    } else if (!take(f, count, V) || !take(f, before, V) || !take(f, start, V + 1) || !take(f, second, start.back()) ||
               !take(f, times, second.size())) {
        return false;
    }
    return std::is_sorted(start.begin(), start.end());
}

float SoloPairs::gain(int32_t prev, int32_t next) const {
    if (prev < 0 || (size_t) prev >= count.size() || next < 0 || (size_t) next >= count.size()) return 0.f;
    const auto from = second.begin() + start[(size_t) prev], to = second.begin() + start[(size_t) prev + 1];
    const auto it = std::lower_bound(from, to, next);
    const double n = it != to && *it == next ? times[(size_t) (it - second.begin())] : 0.0;
    const double u = (count[(size_t) next] + 0.5) / tokens, m = 3.0;   // m: tokens' worth of the plain frequency
    return (float) std::log((n + m * u) / ((before[(size_t) prev] + m) * u));
}

bool SoloHead::read(const std::filesystem::path& file, int64_t vocab) {
    std::ifstream f(file, std::ios::binary);
    char magic[8];
    int32_t head[4];
    if (!f.read(magic, 8) || std::memcmp(magic, "SOLOHEAD", 8) != 0 || !f.read((char*) head, 16) || head[0] != 1 || head[1] != vocab ||
        head[2] < 1 || head[3] < 1 || head[3] > 1024)
        return false;
    width = head[2];
    const size_t V = (size_t) vocab, r = (size_t) head[3];
    std::vector<float> last;
    if (!take(f, front, V * r) || !take(f, cand, V * r) || !take(f, state, 2 * r * (size_t) width) || !take(f, mul_b, r) ||
        !take(f, add_b, r) || !take(f, mix, r * r) || !take(f, depth, kDepth * r) || !take(f, tau, kDepth) || !take(f, lam, kDepth) ||
        !take(f, w0, kMid * kIn) || !take(f, b0, kMid) || !take(f, w2, kMid) || !take(f, last, 1))
        return false;
    b2 = last[0], rank = (int) r;
    return true;
}

void SoloHead::score(int d, int32_t prev, const int32_t* ids, const float* lp, const float* gain, const float* h, int n, float* out) const {
    const int r = rank;
    std::vector<float> buf((size_t) 3 * r);
    float *q = buf.data(), *v = q + r, *c = v + r;
    widen(front.data() + (size_t) prev * r, r, v);
    for (int k = 0; k < r; ++k)
        v[k] = gelu((v[k] + depth[(size_t) (d * r + k)]) * (1.f + h[k] + mul_b[(size_t) k]) + h[r + k] + add_b[(size_t) k]);
    for (int k = 0; k < r; ++k) {
        float s = 0.f;
        for (int j = 0; j < r; ++j) s += mix[(size_t) (k * r + j)] * v[j];
        q[k] = s / std::sqrt((float) r);
    }
    for (int k = 0; k < n; ++k) {
        const float x[5] = {lp[k] / 4.f, gain[k] / 4.f, std::log1p((float) k) / 3.f, lp[k] * gain[k] / 16.f, 1.f};
        const int at[5] = {0, 1, 4, 5, 6 + d};   // inputs 2 and 3 are unused, 6 .. 9 mark the depth
        float y = b2;
        for (int m = 0; m < kMid; ++m) {
            float s = b0[(size_t) m];
            for (int j = 0; j < 5; ++j) s += w0[(size_t) (m * kIn + at[j])] * x[j];
            y += w2[(size_t) m] * gelu(s);
        }
        widen(cand.data() + (size_t) ids[k] * r, r, c);
        for (int j = 0; j < r; ++j) y += c[j] * q[j];
        out[k] = y + tau[(size_t) d] * lp[k] + lam[(size_t) d] * gain[k];
    }
}

}  // namespace basalt::models::museglimmer
