// src/models/museglimmer/kernels/solo.cu - SoloSpec's adapter rows (solospec.hpp): the up product of a low-rank pair added
// to a projection's output, and the mask token out of the draft rows' logits.
#include "basalt/models/museglimmer/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// grid (outputs / 256, rows), a thread an output
__global__ void __launch_bounds__(kThreads) solo_up_kernel(SoloUp u) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int c = blockIdx.x * kThreads + threadIdx.x, r = blockIdx.y;
    if (c >= u.n_out) return;
    const bool first = c < u.n_first;
    const int g = first ? 0 : 1 + (c - u.n_first) / u.n_group;
    const float* z = u.z + (size_t) r * u.ld_z + (size_t) g * kSoloRank;
    float s = 0.f;
    for (int k = 0; k < kSoloRank; ++k) s += bk::f32_from_bf16(u.bt[(size_t) k * u.n_out + c]) * z[k];
    u.y[(size_t) r * u.ld_y + c + (first ? 0 : u.skip)] += u.scale * s;
}

__global__ void solo_mask_kernel(float* logits, int64_t ld, int rows, int token) {
    if ((int) threadIdx.x < rows) logits[threadIdx.x * ld + token] = -INFINITY;
}

}  // namespace

void solo_up(const SoloUp& u, int rows, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(solo_up_kernel, dim3((unsigned) ((u.n_out + kThreads - 1) / kThreads), (unsigned) rows), dim3(kThreads), 0,
                   (cudaStream_t) stream, u);
    check("solo_up");
}

void solo_mask(float* logits, int64_t ld, int rows, int token, void* stream) {
    solo_mask_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(logits, ld, rows, token);
    check("solo_mask");
}

}  // namespace basalt::models::museglimmer
