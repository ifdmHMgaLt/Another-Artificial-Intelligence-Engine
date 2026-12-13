// AAIE — RMSNorm forward kernel. Portable RDNA3/RDNA4/CDNA (wave width from the host).
//
// STATUS: written, never compiled or run. Not verified.
//
// One workgroup per token; the row is split across one wavefront. The host passes the
// device warpSize (32 RDNA / 64 CDNA).
// 128-bit (float4) loads are used when dim % 4 == 0 — on RDNA3 that is what makes this
// memory-bound kernel competitive.

#include <hip/hip_runtime.h>

extern "C" __global__ void aaie_rmsnorm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int tokens,
    int dim,
    float eps, int wave_width)
{
    const int token = blockIdx.x;
    const int lane = threadIdx.x;
    if (token >= tokens) return;

    const float* row = x + (long)token * dim;
    float* dst = out + (long)token * dim;

    float ss = 0.0f;
    const int vecs = dim / 4;
    const float4* row4 = (const float4*)row;
    for (int i = lane; i < vecs; i += wave_width) {
        float4 v = row4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    // Tail when dim is not a multiple of 4.
    for (int i = vecs * 4 + lane; i < dim; i += wave_width) {
        ss += row[i] * row[i];
    }

    // Wavefront reduction at the device wave width.
    for (int off = wave_width >> 1; off > 0; off >>= 1) {
        ss += __shfl_down(ss, off, wave_width);
    }
    ss = __shfl(ss, 0, wave_width);

    const float inv = rsqrtf(ss / (float)dim + eps);

    for (int i = lane; i < vecs; i += wave_width) {
        float4 v = row4[i];
        float4 o;
        o.x = v.x * inv * w[i * 4 + 0];
        o.y = v.y * inv * w[i * 4 + 1];
        o.z = v.z * inv * w[i * 4 + 2];
        o.w = v.w * inv * w[i * 4 + 3];
        ((float4*)dst)[i] = o;
    }
    for (int i = vecs * 4 + lane; i < dim; i += wave_width) {
        dst[i] = row[i] * inv * w[i];
    }
}
