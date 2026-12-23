// src/models/mistral5/kernels/head_screen.cu - the head in two stages (basalt/models/mistral5/kernels.hpp): a 2-bit copy
// scores the whole vocabulary, then the MXFP8 head computes the tokens near the top, with native_mxfp8_mmvq's bits.
#include "basalt/models/mistral5/kernels.hpp"

#include "../../../kernels/cuda/mx_mma.cuh"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::kernels::mxmma;

namespace {

constexpr int kThreads = 256;
constexpr int kGroup = 64;     // values that share a scale and a base
constexpr int kFine = 128;     // dimensions kept in 8 bits: those that carry most of a score's variance
constexpr int kTile = 16;      // rows of an mma tile
constexpr int kWarpTiles = 2;  // tiles a warp of the screen takes
constexpr int kFilterSpan = 4096;
constexpr float kLogRange = 5.2983174f;   // ln(1 / kHeadScreenMinP)
constexpr float kSigmas = 8.0f;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

// The copy's parts, the codes first.
struct Parts {
    size_t affine, fine, fine_scale, var, dims, masked, bytes;
    Parts(int64_t V, int64_t K) {
        size_t at = (size_t) (V * K / 4);
        const auto take = [&](size_t b) {
            const size_t o = at;
            at += (b + 255) / 256 * 256;
            return o;
        };
        affine = take((size_t) (V * (K / kGroup) * 4));
        fine = take((size_t) V * kFine);
        fine_scale = take((size_t) V * 4);
        var = take((size_t) K * 4);
        dims = take(kFine * 4);
        masked = take((size_t) K);
        bytes = at;
    }
};

struct Scratch {
    int32_t* count;    // [rows]
    int32_t* top;      // [rows] the best screened score, ordered as an int
    float* margin;     // [rows]
    float* d;          // [rows][K / 32] the activation blocks' scales
    float* sum;        // [rows][K / 32] each block's sum, the fine dimensions left out
    uint16_t* fine;    // [rows][kFine] f16
    int8_t* q;         // [rows][K] the codes, 0 at the fine dimensions
    int32_t* ids;      // [rows][kHeadScreenCap]
    size_t bytes;
    Scratch(void* base, int64_t K) {
        size_t at = 0;
        const int64_t R = kHeadScreenRows;
        const auto take = [&](size_t b) {
            uint8_t* p = (uint8_t*) base + at;
            at += (b + 255) / 256 * 256;
            return p;
        };
        count = (int32_t*) take((size_t) R * 4);
        top = (int32_t*) take((size_t) R * 4);
        margin = (float*) take((size_t) R * 4);
        d = (float*) take((size_t) (R * K / 32 * 4));
        sum = (float*) take((size_t) (R * K / 32 * 4));
        fine = (uint16_t*) take((size_t) R * kFine * 2);
        q = (int8_t*) take((size_t) (R * K));
        ids = (int32_t*) take((size_t) R * kHeadScreenCap * 4);
        bytes = at;
    }
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int ordered(float f) {
    const int b = __float_as_int(f);
    return b >= 0 ? b : b ^ 0x7fffffff;
}
__device__ __forceinline__ float from_ordered(int b) { return __int_as_float(b >= 0 ? b : b ^ 0x7fffffff); }

/// Value k of an MXFP8 row.
__device__ __forceinline__ float mx_value(const uint8_t* row, int k) {
    const uint8_t* b = row + (k >> 7) * 132;
    const uint32_t two = mx::e4m3x2_half2(b[4 + (k & 127)]);
    return __half2float(__ushort_as_half((unsigned short) (two & 0xffffu))) * mx::ue8m0_f32(b[(k >> 5) & 3]);
}

// ---- the build, at load

/// energy[k] += the rows' squared values at k. A block takes 256 rows.
__global__ void __launch_bounds__(kThreads) energy_kernel(const uint8_t* W, int K, float* energy) {
    const int64_t rb = (int64_t) K / 128 * 132;
    for (int k = threadIdx.x; k < K; k += kThreads) {
        float s = 0.f;
        for (int r = 0; r < 256; ++r) {
            const float v = mx_value(W + ((int64_t) blockIdx.x * 256 + r) * rb, k);
            s += v * v;
        }
        atomicAdd(&energy[k], s);
    }
}

/// A tile's 2-bit rows: each group's scale and base by least squares, its codes into the lanes' words, its squared error
/// into `var`.
__global__ void __launch_bounds__(kThreads) quantize_kernel(const uint8_t* W, const uint8_t* __restrict__ masked, int K,
                                                             uint32_t* codes, half2* affine, float* var) {
    const int tile = blockIdx.x, groups = K / kGroup;
    const int64_t rb = (int64_t) K / 128 * 132;
    for (int it = threadIdx.x; it < kTile * groups; it += kThreads) {
        const int r = it / groups, g = it % groups, k0 = g * kGroup;
        const uint8_t* row = W + ((int64_t) tile * kTile + r) * rb;
        float h[kGroup];
        bool use[kGroup];
        float n = 0.f, mean = 0.f, sq = 0.f;
        for (int i = 0; i < kGroup; ++i) {
            h[i] = mx_value(row, k0 + i);
            use[i] = !masked[k0 + i];
            if (use[i]) n += 1.f, mean += h[i], sq += h[i] * h[i];
        }
        n = fmaxf(n, 1.f);
        mean /= n;
        const float range = 2.94f * sqrtf(fmaxf(sq / n - mean * mean, 0.f));
        float s = range / 3.f, b = mean - range / 2.f;
        const auto code = [&](float v) { return s > 0.f ? fminf(fmaxf(rintf((v - b) / s), 0.f), 3.f) : 0.f; };
        for (int pass = 0; pass < 8 && s > 0.f; ++pass) {
            float cm = 0.f, cc = 0.f, ch = 0.f;
            for (int i = 0; i < kGroup; ++i)
                if (use[i]) {
                    const float c = code(h[i]);
                    cm += c, cc += c * c, ch += c * h[i];
                }
            cm /= n;
            const float v = cc / n - cm * cm;
            if (v < 1e-6f) break;
            s = fmaxf((ch / n - cm * mean) / v, 0.f);
            b = mean - s * cm;
        }
        const half2 sb = __floats2half2_rn(s, b);
        s = __low2float(sb), b = __high2float(sb);
        affine[((size_t) tile * (groups / 2) + g / 2) * 32 + (r & 7) * 4 + (r >> 3) * 2 + (g & 1)] = sb;
        for (int i = 0; i < kGroup; ++i) {
            const int k = k0 + i, u = (k >> 5) & 3, in = k & 31;   // the 32-value block of its 128, the value in it
            const unsigned c = use[i] ? (unsigned) code(h[i]) : 0u;
            const int lane = (r & 7) * 4 + ((in >> 2) & 3), reg = (in >> 4) * 2 + (r >> 3);
            atomicOr(&codes[(((size_t) tile * (K / 128) + (k >> 7)) * 32 + lane) * 4 + u], c << (8 * (in & 3) + 2 * reg));
            if (use[i]) {
                const float e = (float) c * s + b - h[i];
                atomicAdd(&var[k], e * e);
            }
        }
    }
}

/// A tile's fine dimensions: int8 with a scale a row, two words a k16 product in the lanes' order.
__global__ void __launch_bounds__(kThreads) fine_kernel(const uint8_t* W, const int32_t* __restrict__ dims, int K, int8_t* fine,
                                                         float* scale) {
    const int tile = blockIdx.x, r = threadIdx.x;
    if (r >= kTile) return;
    const int64_t rr = (int64_t) tile * kTile + r;
    const uint8_t* row = W + rr * ((int64_t) K / 128 * 132);
    float top = 0.f;
    for (int i = 0; i < kFine; ++i) top = fmaxf(top, fabsf(mx_value(row, dims[i])));
    const float s = top / 127.f;
    scale[rr] = s;
    for (int i = 0; i < kFine; ++i) {
        const int in = i & 15, lane = (r & 7) * 4 + ((in >> 1) & 3);
        const size_t word = (((size_t) tile * (kFine / 32) + (i >> 5)) * 32 + lane) * 4 + ((i >> 4) & 1) * 2 + (r >> 3);
        fine[word * 4 + (in >> 3) * 2 + (in & 1)] = (int8_t) (s > 0.f ? rintf(mx_value(row, dims[i]) / s) : 0.f);
    }
}

// ---- a window's head

/// A row's activation for the screen, and its margin: ln(1 / min_p) and kSigmas deviations of the copy's error at this x.
__global__ void __launch_bounds__(kThreads) prepare_kernel(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ masked,
                                                            const int32_t* __restrict__ dims, const float* __restrict__ var, int K,
                                                            int V, const Scratch o) {
    const int r = blockIdx.x, lane = threadIdx.x & 31, nb = K / 32;
    __shared__ float part[kThreads / 32];
    const uint8_t* x = xq + (size_t) r * nb * 36;
    float err = 0.f;
    for (int b = threadIdx.x >> 5; b < nb; b += kThreads / 32) {
        const uint8_t* bl = x + (size_t) b * 36;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) bl));
        const int k = b * 32 + lane;
        const int q = masked[k] ? 0 : (int) (int8_t) bl[4 + lane];
        o.q[(size_t) r * K + k] = (int8_t) q;
        err += d * d * (float) (q * q) * var[k];
        const float sum = warp_sum((float) q);
        if (lane == 0) o.d[r * nb + b] = d, o.sum[r * nb + b] = d * sum;
    }
    if (threadIdx.x < kFine) {
        const int k = dims[threadIdx.x];
        const uint8_t* bl = x + (size_t) (k >> 5) * 36;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) bl));
        o.fine[r * kFine + threadIdx.x] = __half_as_ushort(__float2half_rn(d * (float) (int8_t) bl[4 + (k & 31)]));
    }
    err = warp_sum(err);
    if (lane == 0) part[threadIdx.x >> 5] = err;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        o.margin[r] = kLogRange + kSigmas * sqrtf(s / (float) V);
        o.top[r] = INT_MIN;
        o.count[r] = 0;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
/// d = a b on mma.m16n8k32, a of u8, b of s8.
__device__ __forceinline__ void mma_u8s8_k32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
#endif

/// Every token's approximate score for up to 8 rows (the tile's columns), and each row's best.
__global__ void __launch_bounds__(kThreads) screen_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ affine,
                                                           const uint8_t* __restrict__ fine, const float* __restrict__ fine_scale,
                                                           int tiles, int K, int V, int rows, const Scratch o,
                                                           float* __restrict__ logits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nk = K / 128, nb = K / 32;
    const int first = ((int) blockIdx.x * (kThreads / 32) + (int) (threadIdx.x >> 5)) * kWarpTiles;
    const bool cg = g < rows, c0 = 2 * t < rows, c1 = 2 * t + 1 < rows;
    const uint32_t* xq = (const uint32_t*) (o.q + (size_t) g * K);
    const uint32_t* xf = (const uint32_t*) (o.fine + (size_t) g * kFine);
    const float *d0 = o.d + 2 * t * nb, *d1 = d0 + nb, *s0 = o.sum + 2 * t * nb, *s1 = s0 + nb;
    float best0 = -INFINITY, best1 = -INFINITY;
    for (int tile = first; tile < min(first + kWarpTiles, tiles); ++tile) {
        float acc[4] = {};
        const uint8_t* cp = codes + ((size_t) tile * nk * 32 + lane) * 16;
        const uint8_t* ap = affine + ((size_t) tile * nk * 8 + g) * 16;
#pragma unroll 2
        for (int m = 0; m < nk; ++m) {
            const uint4 w4 = stream_u4(cp + (size_t) m * 512);
            const uint4 a4 = __ldg((const uint4*) (ap + (size_t) m * 128));   // rows g and g + 8, two groups each
            const uint32_t w[4] = {w4.x, w4.y, w4.z, w4.w}, af[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float v[4] = {}, e0 = 0.f, e1 = 0.f;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int u = 4 * m + 2 * p + h;
                    const uint32_t c = w[2 * p + h];
                    const uint32_t a[4] = {c & 0x03030303u, (c >> 2) & 0x03030303u, (c >> 4) & 0x03030303u, (c >> 6) & 0x03030303u};
                    int y[4];
                    mma_u8s8_k32(y, a, cg ? __ldg(xq + 8 * u + t) : 0u, cg ? __ldg(xq + 8 * u + 4 + t) : 0u);
                    const float x0 = c0 ? __ldg(d0 + u) : 0.f, x1 = c1 ? __ldg(d1 + u) : 0.f;
                    v[0] += x0 * (float) y[0], v[1] += x1 * (float) y[1], v[2] += x0 * (float) y[2], v[3] += x1 * (float) y[3];
                    e0 += c0 ? __ldg(s0 + u) : 0.f, e1 += c1 ? __ldg(s1 + u) : 0.f;
                }
                const half2 lo = *(const half2*) &af[p], hi = *(const half2*) &af[2 + p];
                const float sl = __low2float(lo), bl = __high2float(lo), sh = __low2float(hi), bh = __high2float(hi);
                acc[0] += sl * v[0] + bl * e0, acc[1] += sl * v[1] + bl * e1;
                acc[2] += sh * v[2] + bh * e0, acc[3] += sh * v[3] + bh * e1;
            }
        }
        float f[4] = {};
        const uint8_t* fp = fine + ((size_t) tile * kFine + lane) * 16;
#pragma unroll
        for (int m = 0; m < kFine / 32; ++m) {
            const uint4 w4 = stream_u4(fp + (size_t) m * 512);
            const uint32_t w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t a[4];
                mx::s8x4_half2(w[2 * h], a[0], a[2]);
                mx::s8x4_half2(w[2 * h + 1], a[1], a[3]);
                const int at = (2 * m + h) * 8;
                mx::mma_f16_k16(f, a, cg ? __ldg(xf + at + t) : 0u, cg ? __ldg(xf + at + 4 + t) : 0u, f);
            }
        }
        const int64_t r0 = (int64_t) tile * kTile + g;
        const float fl = __ldg(fine_scale + r0), fh = __ldg(fine_scale + r0 + 8);
        acc[0] += fl * f[0], acc[1] += fl * f[1], acc[2] += fh * f[2], acc[3] += fh * f[3];
        if (c0) {
            float* y = logits + (size_t) (2 * t) * V + r0;
            y[0] = acc[0], y[8] = acc[2];
            best0 = fmaxf(best0, fmaxf(acc[0], acc[2]));
        }
        if (c1) {
            float* y = logits + (size_t) (2 * t + 1) * V + r0;
            y[0] = acc[1], y[8] = acc[3];
            best1 = fmaxf(best1, fmaxf(acc[1], acc[3]));
        }
    }
#pragma unroll
    for (int s = 4; s < 32; s <<= 1) {
        best0 = fmaxf(best0, __shfl_xor_sync(0xffffffffu, best0, s));
        best1 = fmaxf(best1, __shfl_xor_sync(0xffffffffu, best1, s));
    }
    if (g == 0 && c0) atomicMax(&o.top[2 * t], ordered(best0));
    if (g == 0 && c1) atomicMax(&o.top[2 * t + 1], ordered(best1));
#else
    (void) codes; (void) affine; (void) fine; (void) fine_scale; (void) tiles; (void) K; (void) V; (void) rows; (void) logits;
    __trap();
#endif
}

/// The tokens within a row's margin of its best.
__global__ void __launch_bounds__(kThreads) filter_kernel(const float* __restrict__ logits, int V, const Scratch o) {
    const int r = blockIdx.y, v0 = blockIdx.x * kFilterSpan;
    const float from = from_ordered(o.top[r]) - o.margin[r];
    const float* l = logits + (size_t) r * V;
    for (int v = v0 + threadIdx.x; v < min(v0 + kFilterSpan, V); v += kThreads)
        if (l[v] >= from) {
            const int at = atomicAdd(&o.count[r], 1);
            if (at < kHeadScreenCap) o.ids[(size_t) r * kHeadScreenCap + at] = v;
        }
}

}  // namespace

size_t head_screen_bytes(int V, int K) { return Parts(V, K).bytes; }
size_t head_screen_scratch_bytes(int K) { return Scratch(nullptr, K).bytes; }

void head_screen_build(const uint8_t* w, int V, int K, const float* norm, void* copy, void* stream) {
    if (V % 256 || K % 128) throw std::invalid_argument("mistral5 head screen: the head's shape");
    const cudaStream_t s = (cudaStream_t) stream;
    const Parts p(V, K);
    uint8_t* c = (uint8_t*) copy;
    cudaMemsetAsync(c, 0, p.bytes, s);
    energy_kernel<<<V / 256, kThreads, 0, s>>>(w, K, (float*) (c + p.var));
    std::vector<float> energy((size_t) K), gain((size_t) K);
    cudaMemcpyAsync(energy.data(), c + p.var, (size_t) K * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(gain.data(), norm, (size_t) K * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    check("head screen energy");
    // the input is an RMS-normed state times `norm`: a dimension's share of a score's variance goes as norm^2 energy
    for (int k = 0; k < K; ++k) energy[(size_t) k] *= gain[(size_t) k] * gain[(size_t) k];
    std::vector<int32_t> dims((size_t) K);
    std::iota(dims.begin(), dims.end(), 0);
    std::stable_sort(dims.begin(), dims.end(), [&](int a, int b) { return energy[(size_t) a] > energy[(size_t) b]; });
    dims.resize(kFine);
    std::vector<uint8_t> masked((size_t) K, 0);
    for (int k : dims) masked[(size_t) k] = 1;
    cudaMemcpyAsync(c + p.dims, dims.data(), kFine * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(c + p.masked, masked.data(), (size_t) K, cudaMemcpyHostToDevice, s);
    cudaMemsetAsync(c + p.var, 0, (size_t) K * 4, s);
    quantize_kernel<<<V / kTile, kThreads, 0, s>>>(w, c + p.masked, K, (uint32_t*) c, (half2*) (c + p.affine), (float*) (c + p.var));
    fine_kernel<<<V / kTile, kThreads, 0, s>>>(w, (const int32_t*) (c + p.dims), K, (int8_t*) (c + p.fine), (float*) (c + p.fine_scale));
    cudaStreamSynchronize(s);
    check("head screen build");
}

void head_screen(const uint8_t* w, const void* copy, int V, int K, const void* xq, int rows, float* logits, void* scratch,
                 void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const Parts p(V, K);
    const uint8_t* c = (const uint8_t*) copy;
    const Scratch o(scratch, K);
    const int tiles = V / kTile, per = kThreads / 32 * kWarpTiles;
    prepare_kernel<<<rows, kThreads, 0, s>>>((const uint8_t*) xq, c + p.masked, (const int32_t*) (c + p.dims),
                                             (const float*) (c + p.var), K, V, o);
    screen_kernel<<<(tiles + per - 1) / per, kThreads, 0, s>>>(c, c + p.affine, c + p.fine, (const float*) (c + p.fine_scale), tiles,
                                                               K, V, rows, o, logits);
    filter_kernel<<<dim3((unsigned) ((V + kFilterSpan - 1) / kFilterSpan), (unsigned) rows), kThreads, 0, s>>>(logits, V, o);
    check("head screen");
    bk::native_mxfp8_mmvq_picked(w, xq, logits, K, V, rows, o.ids, o.count, kHeadScreenCap, stream);
}

}  // namespace basalt::models::mistral5
