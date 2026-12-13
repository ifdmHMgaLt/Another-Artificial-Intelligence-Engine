// AAIE_ARCH_GATE: this file uses the RDNA wave32 WMMA builtin, so build.rs compiles it
// only for RDNA targets (gfx11xx/gfx12xx). On CDNA the host keeps this handle null and the
// scalar GEMM runs. Do not add this file to the all-targets list in build.rs.
// AAIE — WMMA ternary GEMM (RDNA wave32). One builtin call computes two 8x16x8 int8 tiles summed
// into an 8x16 i32 accumulator (measured layout, session 23; see context/TESTS.md):
//   A operand (i32v4 per lane): regs 0,1 = k 0..7 tile, regs 2,3 = k 8..15 tile.
//     A row m (0..7) sits in lane 2*m: reg pair (0,1) holds bytes k=0..7 (byte b = k b),
//     reg pair (2,3) holds k=8..15. Odd lanes and lanes 16..31 of A are ignored by hardware.
//   B operand: lane n (0..15) holds column n: regs 0,1 bytes = k 0..7, regs 2,3 bytes = k 8..15.
//     Lanes 16..31 of B are ignored.
//   C accumulator (i32v8 per lane): lanes 0..15, reg r = C[r][lane]. Lanes 16..31 are zero.
//
// out[t, r] = sum_c acts[t, c] * trit(r, c), acts int8 [tokens, cols], trits from TQ1_0 codes
// [rows, ceil(cols/4)]. Tiles are 8 tokens x 16 rows x 16 k. Requires tokens%8==0, rows%16==0,
// cols%16==0 (host gate); the caller falls back to the scalar kernel otherwise. Integer
// accumulation is exact, so results are bit-identical to the scalar GEMM (int addition is
// order-free), then divided by the per-token scale exactly like the scalar kernel.

#include <hip/hip_runtime.h>

// AAIE_WMMA_GATE: RDNA3 only today. HIP SDK 7.2 cannot select the wave32 WMMA intrinsic
// on RDNA4 (gfx1200/gfx1201) or any CDNA target (verified 2026-12-10), so build.rs skips
// this file there and the host keeps the handle null (scalar GEMM). Keep this gate, the
// gates in block.hip/head.hip, and `arch_is_rdna` in hip.rs in agreement.
#if !(defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__))
#error "wmma_gemm.hip is RDNA3-only: build.rs must not compile it for this target"
#endif

typedef int32_t i32v4 __attribute__((__ext_vector_type__(4)));
typedef int32_t i32v8 __attribute__((__ext_vector_type__(8)));

// Multitile layout: launched with 128 threads it covers a 2x2 block of 8x16 tiles
// (16 tokens x 32 outputs, one wave per tile, both B tiles shared); launched with 32
// threads it is the original single-tile kernel. The host picks per shape, so the
// single-tile path stays the fallback for shapes the 2x2 grid cannot divide.
extern "C" __global__ void aaie_wmma_gemm_int8(
    const signed char* __restrict__ acts,
    const unsigned char* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ out,
    int tokens,
    int rows,
    int cols,
    float wgamma, const float* wgamma_dev)
{
    const float wg = (wgamma_dev != nullptr) ? *wgamma_dev : wgamma;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const bool mt = (blockDim.x >> 5) == 4;
    const int t0 = (mt ? (int)blockIdx.y * 16 : (int)blockIdx.y * 8) + ((wave & 1) ? 8 : 0);
    const int rbase = (mt ? (int)blockIdx.x * 32 : (int)blockIdx.x * 16) + ((wave & 2) ? 16 : 0);
    const int cbase = rbase;
    const int brow = mt ? (int)blockIdx.x * 32 : (int)blockIdx.x * 16;
    const int cblock = brow;
    const int ctile = mt ? (wave >> 1) : 0;
    const int bytes_per_row = (cols + 3) / 4;

    __shared__ signed char btiles[2][2][16 * 16]; // [buf][col tile][k][n], double-buffered
    i32v8 acc = {0, 0, 0, 0, 0, 0, 0, 0};

    const auto fill_tile = [&](int buf, int k0) {
        const int lim = mt ? 512 : 256;
        for (int idx = tid; idx < lim; idx += (int)blockDim.x) {
            int s = idx >> 8;
            int loc = idx & 255;
            const int nn = loc / 16;
            const int kk = loc % 16;
            const int col = k0 + kk;
            const int byte_idx = col / 4;
            const int pos = col % 4;
            unsigned int code = (codes[(long)(brow + s * 16 + nn) * bytes_per_row + byte_idx] >> (2 * pos)) & 3u;
            btiles[buf][s][kk * 16 + nn] = (signed char)((code == 0u) ? -1 : ((code == 2u) ? 1 : 0));
        }
    };
    if (cols > 0) fill_tile(0, 0);
    __syncthreads();
    for (int k0 = 0, buf = 0; k0 < cols; k0 += 16, buf ^= 1) {
        const signed char* bt = btiles[buf][ctile];
        i32v4 A = {0, 0, 0, 0};
        if (lane < 16 && (lane & 1) == 0) {
            const signed char* arow = acts + (long)(t0 + lane / 2) * cols + k0;
            const unsigned int* ap = reinterpret_cast<const unsigned int*>(arow);
            A[0] = (int32_t)ap[0]; A[1] = (int32_t)ap[1]; A[2] = (int32_t)ap[2]; A[3] = (int32_t)ap[3]; // u32 loads: row stride %16==0 (host gate), base 256B-aligned, k0 %16==0
        }
        i32v4 B = {0, 0, 0, 0};
        if (lane < 16) {
            B[0] = (int32_t)(uint32_t)(unsigned char)bt[0 * 16 + lane]
                             | ((int32_t)(uint32_t)(unsigned char)bt[1 * 16 + lane] << 8)
                             | ((int32_t)(uint32_t)(unsigned char)bt[2 * 16 + lane] << 16)
                             | ((int32_t)(uint32_t)(unsigned char)bt[3 * 16 + lane] << 24);
            B[1] = (int32_t)(uint32_t)(unsigned char)bt[4 * 16 + lane]
                             | ((int32_t)(uint32_t)(unsigned char)bt[5 * 16 + lane] << 8)
                             | ((int32_t)(uint32_t)(unsigned char)bt[6 * 16 + lane] << 16)
                             | ((int32_t)(uint32_t)(unsigned char)bt[7 * 16 + lane] << 24);
            B[2] = (int32_t)(uint32_t)(unsigned char)bt[8 * 16 + lane]
                             | ((int32_t)(uint32_t)(unsigned char)bt[9 * 16 + lane] << 8)
                             | ((int32_t)(uint32_t)(unsigned char)bt[10 * 16 + lane] << 16)
                             | ((int32_t)(uint32_t)(unsigned char)bt[11 * 16 + lane] << 24);
            B[3] = (int32_t)(uint32_t)(unsigned char)bt[12 * 16 + lane]
                             | ((int32_t)(uint32_t)(unsigned char)bt[13 * 16 + lane] << 8)
                             | ((int32_t)(uint32_t)(unsigned char)bt[14 * 16 + lane] << 16)
                             | ((int32_t)(uint32_t)(unsigned char)bt[15 * 16 + lane] << 24);
        }
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A, true, B, acc, true);
        if (k0 + 16 < cols) fill_tile(buf ^ 1, k0 + 16);
        __syncthreads();
    }
    if (lane < 16) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float s = scales[t0 + r];
            out[(long)(t0 + r) * rows + (rbase + lane)] =
                (s == 0.0f) ? 0.0f : ((float)acc[r] / s * wg);
        }
    }
}

