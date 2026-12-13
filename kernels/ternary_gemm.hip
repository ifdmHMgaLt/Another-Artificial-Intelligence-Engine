// AAIE — ternary (BitNet b1.58) GEMM kernels. Portable: RDNA3/RDNA4 (wave32) and
// CDNA server GPUs (wave64) — the wave width comes from the device properties at
// runtime (last kernel argument), never from a compile-time arch assumption.
//
// Two kernels:
//   1. aaie_ternary_gemm_int8 — W1.58A8: int8 activations x {-1,0,+1} trits, i32 accumulation.
//   2. aaie_ternary_dot_popcount — XNOR + popcount for ternary x ternary dot products
//      (no multipliers at all).
//
// ## Why there is no V_DOT4 here
//
// `__builtin_amdgcn_sdot4` (V_DOT4_I32_I8) is gated behind the `dot1-insts` target feature in
// the clang 21 shipped with HIP SDK 7.2, and gfx1102 does not enable it. Forcing
// `-Xclang -target-feature -Xclang +dot1-insts` makes the compiler emit an *empty* module
// (amdhsa.kernels: [], no .text) instead of an error, so it silently produces an unusable code
// object — verified on 2026-12-08. The int8 multiply-accumulate below is therefore the portable
// path. Revisit when ROCm exposes the gfx11 U8-dot intrinsic properly.
//
// RDNA3 notes baked into the code:
//   * a workgroup is one wavefront. The host passes the device warpSize (32 on RDNA,
//     64 on CDNA) and launches one wavefront of threads, so reductions use that width;
//     on an unknown width the host refuses the kernel and the CPU reference runs.
//   * 2-bit codes are decoded with shifts, never into separate bytes on the slow path.

#include <hip/hip_runtime.h>

// 2-bit decode: 4 trits per byte, 2 bits each: 0=-1, 1=0, 2=+1, 3 unused.
static __device__ __forceinline__ int aaie_tq1(unsigned int byte, int k)
{
    unsigned int code = (byte >> (2 * k)) & 3u;
    return (code == 0u) ? -1 : ((code == 2u) ? 1 : 0);
}


// One workgroup handles 4 output rows for one token (grid.x = ceil(rows/4), grid.y = tokens).
// Each lane walks the K dimension in steps of 4 trits (one code byte) and one int32 of int8
// activations.
extern "C" __global__ void aaie_ternary_gemm_int8(
    const signed char* __restrict__ acts,    // [tokens, cols]
    const unsigned char* __restrict__ codes, // [rows, ceil(cols/4)] — 2-bit codes, 4 trits per byte
    const float* __restrict__ scales,        // [tokens]
    float* __restrict__ out,                 // [tokens, rows]
    int tokens,
    int rows,
    int cols,
    float wgamma, const float* wgamma_dev, int wave_width)
{
    const float wg = (wgamma_dev != nullptr) ? *wgamma_dev : wgamma;
    const int token = blockIdx.y;
    const int lane = threadIdx.x;
    const int row0 = blockIdx.x * 4;
    const int bytes_per_row = (cols + 3) / 4;

    if (token >= tokens) return;

    const signed char* arow = acts + (long)token * cols;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        if (row >= rows) break;
        const unsigned char* crow = codes + (long)row * bytes_per_row;

        int acc = 0;
        // Each lane takes every wave_width-th code byte.
        for (int b = lane; b < bytes_per_row; b += wave_width) {
            const int j0 = b * 4;
            unsigned int v = crow[b];
            int rem = cols - j0;
            if (rem > 4) rem = 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= rem) break;
                unsigned int code = (v >> (2 * i)) & 3u;
                int trit = (code == 0u) ? -1 : ((code == 2u) ? 1 : 0);
                acc += (int)arow[j0 + i] * trit;
            }
        }

        // Wavefront reduction at the device wave width (32 on RDNA, 64 on CDNA).
        for (int off = wave_width >> 1; off > 0; off >>= 1) {
            acc += __shfl_down(acc, off, wave_width);
        }

        if (lane == 0) {
            float scale = scales[token];
            out[(long)token * rows + row] = (scale == 0.0f) ? 0.0f : (float)acc / scale * wg;
        }
    }
}

// Ternary x ternary dot product via bit-planes: no multiplier, one popcount per word pair.
// out[r] = popc(xpos&wpos) + popc(xneg&wneg) - popc(xpos&wneg) - popc(xneg&wpos)
extern "C" __global__ void aaie_ternary_dot_popcount(
    const unsigned long* __restrict__ xpos,
    const unsigned long* __restrict__ xneg,
    const unsigned long* __restrict__ wpos,
    const unsigned long* __restrict__ wneg,
    int* __restrict__ out,
    int rows,
    int words_per_row,
    int wave_width)
{
    const int lane = threadIdx.x;
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const unsigned long* wp = wpos + (long)r * words_per_row;
        const unsigned long* wn = wneg + (long)r * words_per_row;
        int acc = 0;
        for (int w = lane; w < words_per_row; w += wave_width) {
            acc += __builtin_popcountll(xpos[w] & wp[w]);
            acc += __builtin_popcountll(xneg[w] & wn[w]);
            acc -= __builtin_popcountll(xpos[w] & wn[w]);
            acc -= __builtin_popcountll(xneg[w] & wp[w]);
        }
        for (int off = wave_width >> 1; off > 0; off >>= 1) {
            acc += __shfl_down(acc, off, wave_width);
        }
        if (lane == 0) {
            out[r] = acc;
        }
    }
}
