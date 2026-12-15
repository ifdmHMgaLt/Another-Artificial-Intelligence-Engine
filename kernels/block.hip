// AAIE — fused residual-block kernels (one block, one exchange per direction).
// Scalar kernels run on every target; the WMMA kernels and the wave GEMV kernels below
// are RDNA-only and are skipped at runtime (null handle) on CDNA — see hip.rs.

//

// A block is: RMSNorm -> causal gated conv mixer (no tap gate) + Hadamard -> residual ->

// RMSNorm -> ternary MLP (up, SiLU, down) -> residual. Before this file every sub-op ran on

// the CPU and the GPU only saw the head, so a training step paid ~24 block sub-steps on the

// CPU plus a PCIe round trip per dispatched GEMM. Here the whole block forward runs on the

// device with one host->device copy and one device->host copy, and likewise for backward.

//

// Activations computed in the forward pass (norm outputs/means, mixer gate/value/Hadamard,

// MLP pre-activation and SiLU output) stay in the per-slot device buffer between the forward

// and backward calls, so backward does not re-download them. The host uploads only the block

// input (or `dy`) plus the weights, and downloads only the block output (or `dx` + gradients).

//

// Numerics vs the CPU reference (same A8 training path):

//   * ternary GEMMs are exact integer accumulations (order-free);

//   * `dx = dy*Wq` and `dW = dy^T x` walk the reduction in the CPU's ascending order;

//   * RMSNorm forward, the Hadamard transform, the conv taps and the FWHT butterflies keep

//     the CPU's serial per-row/per-token order in a single thread, so they match bit for bit

//     given the same inputs;

//   * sigmoid/SiLU use the device `expf`, so gate/act values can differ from the host libm

//     in the last bits — the same documented exception as the fused head softmax.

//   * per-channel gradient sums (norm weights, mixer gain) accumulate over tokens in one

//     accumulator and are added to the host gradient once, like the parallel CPU mixer code.

//

// Only the plain convolution mixer (tap_gate off) is supported; the caller falls back to CPU

// for the tap-gated and window-memory mixers.



#include <hip/hip_runtime.h>



static __device__ __forceinline__ int blk_trit(unsigned int code)

{

    return (code == 0x2u) ? 1 : ((code == 0x0u) ? -1 : 0);

}



// 2-bit decode: 4 trits per byte, 2 bits each: 0=-1, 1=0, 2=+1, 3 unused.

static __device__ __forceinline__ int blk_tq1(unsigned int byte, int k)

{

    unsigned int code = (byte >> (2 * k)) & 3u;

    return (code == 0u) ? -1 : ((code == 2u) ? 1 : 0);

}





static __device__ __forceinline__ float blk_sigmoid(float x)

{

    return 1.0f / (1.0f + expf(-x));

}



// ---------------------------------------------------------------------------------------------

// RMSNorm forward: one thread per token, serial ascending sums (matches the CPU loop).

// z = x * inv_rms, out = z * w, rms[t] stored for the backward pass.

// ---------------------------------------------------------------------------------------------

extern "C" __global__ void aaie_blk_rms_fwd(

    const float* __restrict__ x,   // [tokens, dim]

    const float* __restrict__ w,   // [dim]

    float* __restrict__ out,       // [tokens, dim]

    float* __restrict__ z,         // [tokens, dim]

    float* __restrict__ rms,       // [tokens]

    int tokens,

    int dim,

    float eps)

{

    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= tokens) return;

    const float* row = x + (long)t * dim;

    float* zrow = z + (long)t * dim;

    float* orow = out + (long)t * dim;



    float ss = 0.0f;

    for (int i = 0; i < dim; ++i) ss += row[i] * row[i];

    const float r = sqrtf(ss / (float)dim + eps);

    rms[t] = r;

    const float inv = 1.0f / r;

    for (int i = 0; i < dim; ++i) {

        const float zv = row[i] * inv;

        zrow[i] = zv;

        orow[i] = zv * w[i];

    }

}



// ---------------------------------------------------------------------------------------------

// RMSNorm backward, phase A: per-token dx. One thread per token.

// dz = dy*w (into tmp), mean = mean(dz*z) ascending, dx = (dz - z*mean) * (1/rms).

// ---------------------------------------------------------------------------------------------

extern "C" __global__ void aaie_blk_rms_bwd_dx(

    const float* __restrict__ dy,  // [tokens, dim]

    const float* __restrict__ z,   // [tokens, dim]

    const float* __restrict__ rms, // [tokens]

    const float* __restrict__ w,   // [dim]

    float* __restrict__ dx,        // [tokens, dim]

    float* __restrict__ tmp,       // [tokens, dim] scratch for dz

    int tokens,

    int dim)

{

    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= tokens) return;

    const float* zrow = z + (long)t * dim;

    const float* grow = dy + (long)t * dim;

    float* dz = tmp + (long)t * dim;

    float* drow = dx + (long)t * dim;



    float mean = 0.0f;

    for (int i = 0; i < dim; ++i) {

        dz[i] = grow[i] * w[i];

        mean += dz[i] * zrow[i];

    }

    mean /= (float)dim;

    const float inv_rms = 1.0f / rms[t];

    for (int i = 0; i < dim; ++i) {

        drow[i] = (dz[i] - zrow[i] * mean) * inv_rms;

    }

}



// RMSNorm backward, phase B: dw[c] = sum_t dy[t,c] * z[t,c], tokens ascending.

extern "C" __global__ void aaie_blk_rms_bwd_dw(

    const float* __restrict__ dy, // [tokens, dim]

    const float* __restrict__ z,  // [tokens, dim]

    float* __restrict__ dw,       // [dim]

    int tokens,

    int dim)

{

    const int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (c >= dim) return;

    float acc = 0.0f;

    for (int t = 0; t < tokens; ++t) {

        acc += dy[(long)t * dim + c] * z[(long)t * dim + c];

    }

    dw[c] = acc;

}



// ---------------------------------------------------------------------------------------------

// Mixer forward (tap gate off): one thread per (token, channel).

// z[c] = sum_j gate_w[c,j] * x[t-o_j,c]; v likewise; gate = sigmoid(z); p = v*gate.

// Taps ascend in j, as on the CPU.

// ---------------------------------------------------------------------------------------------

extern "C" __global__ void aaie_blk_mixer_zv(

    const float* __restrict__ x,      // [tokens, dim] mixer input `a`

    const float* __restrict__ gate_w, // [dim, taps]

    const float* __restrict__ val_w,  // [dim, taps]

    const int* __restrict__ offs,     // [taps]

    float* __restrict__ z,            // [tokens, dim]

    float* __restrict__ v,            // [tokens, dim]

    float* __restrict__ gate,         // [tokens, dim]

    float* __restrict__ p,            // [tokens, dim]

    int tokens,

    int dim,

    int taps,

    int seg_len)

{

    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;

    const long total = (long)tokens * dim;

    if (idx >= total) return;

    const int t = (int)(idx / dim);

    const int c = (int)(idx % dim);

    const int lt = (seg_len > 0) ? (t % seg_len) : t;



    float zz = 0.0f;

    float vv = 0.0f;

    for (int j = 0; j < taps; ++j) {

        const int o = offs[j];

        if (o > lt) continue;

        const float xv = x[(long)(t - o) * dim + c];

        zz += gate_w[c * taps + j] * xv;

        vv += val_w[c * taps + j] * xv;

    }

    const float g = blk_sigmoid(zz);

    z[idx] = zz;

    v[idx] = vv;

    gate[idx] = g;

    p[idx] = vv * g;

}



// In-place unnormalised FWHT of one row, serial butterfly order (same as the CPU).

static __device__ __forceinline__ void blk_fwht(float* buf, int n)

{

    for (int h = 1; h < n; h <<= 1) {

        for (int i = 0; i < n; i += 2 * h) {

            for (int j = i; j < i + h; ++j) {

                const float a = buf[j];

                const float b = buf[j + h];

                buf[j] = a + b;

                buf[j + h] = a - b;

            }

        }

    }

}



// Scaled Hadamard (in_masks): had = scale * H(p) written back into `had`; m = had * gain.

extern "C" __global__ void aaie_blk_fwht_gain(

    float* __restrict__ had,        // [tokens, dim] in: p, out: scaled Hadamard

    const float* __restrict__ gain, // [dim]

    float* __restrict__ m,          // [tokens, dim]

    int tokens,

    int dim,

    float scale)

{

    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= tokens) return;

    float* row = had + (long)t * dim;

    float* mrow = m + (long)t * dim;

    blk_fwht(row, dim);

    for (int c = 0; c < dim; ++c) {

        row[c] *= scale;

        mrow[c] = row[c] * gain[c];

    }

}



// Scaled Hadamard in place (backward: dp = scale * H(dh)).

extern "C" __global__ void aaie_blk_fwht_scale(

    float* __restrict__ buf, // [tokens, dim]

    int tokens,

    int dim,

    float scale)

{

    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= tokens) return;

    float* row = buf + (long)t * dim;

    blk_fwht(row, dim);

    for (int c = 0; c < dim; ++c) row[c] *= scale;

}



// ---------------------------------------------------------------------------------------------

// Elementwise helpers (one thread per element).

// ---------------------------------------------------------------------------------------------

extern "C" __global__ void aaie_blk_add2(

    const float* __restrict__ a,

    const float* __restrict__ b,

    float* __restrict__ out,

    long n)

{

    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    out[i] = a[i] + b[i];

}



extern "C" __global__ void aaie_blk_mul_gain(

    const float* __restrict__ a,    // [tokens, dim]

    const float* __restrict__ gain, // [dim]

    float* __restrict__ out,        // [tokens, dim]

    long n,

    int dim)

{

    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    out[i] = a[i] * gain[i % dim];

}



extern "C" __global__ void aaie_blk_silu(

    const float* __restrict__ h,

    float* __restrict__ g,

    long n)

{

    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    const float hv = h[i];

    g[i] = hv * blk_sigmoid(hv);

}



// dh = dg * silu'(h), silu'(h) = s * (1 + h*(1-s)), s = sigmoid(h) — CPU expression order.

extern "C" __global__ void aaie_blk_silu_bwd(

    const float* __restrict__ dg,

    const float* __restrict__ h,

    float* __restrict__ dh,

    long n)

{

    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    const float hv = h[i];

    const float s = blk_sigmoid(hv);

    const float grad = s * (1.0f + hv * (1.0f - s));

    dh[i] = dg[i] * grad;

}



// Per-token absmax quantization (same scheme as kernels/head.hip).

extern "C" __global__ void aaie_blk_quantize(

    const float* __restrict__ x,

    signed char* __restrict__ acts,

    float* __restrict__ scales,

    int cols)

{

    const int t = blockIdx.x;

    const int lane = threadIdx.x;

    const int nthreads = blockDim.x;

    const float* row = x + (long)t * cols;



    float m = 0.0f;

    for (int j = lane; j < cols; j += nthreads) {

        const float a = fabsf(row[j]);

        if (a > m) m = a;

    }

    __shared__ float sm[256];

    sm[lane] = m;

    __syncthreads();

    for (int s = nthreads / 2; s > 0; s >>= 1) {

        if (lane < s && sm[lane + s] > sm[lane]) sm[lane] = sm[lane + s];

        __syncthreads();

    }

    const float scale = (sm[0] == 0.0f) ? 0.0f : (127.0f / sm[0]);

    if (lane == 0) scales[t] = scale;



    signed char* arow = acts + (long)t * cols;

    for (int j = lane; j < cols; j += nthreads) {

        float q = roundf(row[j] * scale);

        q = fminf(127.0f, fmaxf(-128.0f, q));

        arow[j] = (signed char)q;

    }

}



// W1.58A8 GEMM: out[t,r] = (acts[t] . trits[r]) / scale[t]. Same kernel body as head logits.

extern "C" __global__ void aaie_blk_gemm(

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

    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;

    const long total = (long)tokens * rows;

    if (idx >= total) return;



    const int token = (int)(idx / rows);

    const int row = (int)(idx % rows);

    const int bytes_per_row = (cols + 3) / 4;

    const signed char* arow = acts + (long)token * cols;

    const unsigned char* crow = codes + (long)row * bytes_per_row;



    int acc = 0;

    for (int b = 0; b < bytes_per_row; ++b) {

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

    const float scale = scales[token];

    out[(long)token * rows + row] = (scale == 0.0f) ? 0.0f : ((float)acc / scale * wg);

}



// ---------------------------------------------------------------------------------------------
// AAIE_WMMA_GATE: the two WMMA kernels below use the RDNA wave32 builtin and are compiled
// only on RDNA targets. On CDNA the host never resolves them (null handle) and the scalar
// kernels run. See kernels/wmma_gemm.hip and build.rs (DEFAULT_ARCHES).
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) )
#define AAIE_HAS_RDNA_WMMA 1
#else
#define AAIE_HAS_RDNA_WMMA 0
#endif

// ---------------------------------------------------------------------------------------------

#if AAIE_HAS_RDNA_WMMA
// WMMA GEMM (session 23): same contract as aaie_ternary_gemm_int8, tiles 8x16x16 through the

// RDNA matrix cores. See kernels/wmma_gemm.hip for the measured fragment layout. The host

// calls this only when tokens%8==0, rows%16==0, cols%16==0; integer accumulation is exact, so

// the result is bit-identical to aaie_blk_gemm above.

// ---------------------------------------------------------------------------------------------

typedef int32_t aaie_i32v4 __attribute__((__ext_vector_type__(4)));

typedef int32_t aaie_i32v8 __attribute__((__ext_vector_type__(8)));



// Multitile layout: launched with 128 threads it covers a 2x2 block of 8x16 tiles
// (16 tokens x 32 outputs, one wave per tile, both B tiles shared); launched with 32
// threads it is the original single-tile kernel. The host picks per shape, so the
// single-tile path stays the fallback for shapes the 2x2 grid cannot divide.
extern "C" __global__ void aaie_blk_gemm_wmma(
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
    aaie_i32v8 acc = {0, 0, 0, 0, 0, 0, 0, 0};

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
        aaie_i32v4 A = {0, 0, 0, 0};
        if (lane < 16 && (lane & 1) == 0) {
            const signed char* arow = acts + (long)(t0 + lane / 2) * cols + k0;
            const unsigned int* ap = reinterpret_cast<const unsigned int*>(arow);
            A[0] = (int32_t)ap[0]; A[1] = (int32_t)ap[1]; A[2] = (int32_t)ap[2]; A[3] = (int32_t)ap[3]; // u32 loads: row stride %16==0 (host gate), base 256B-aligned, k0 %16==0
        }
        aaie_i32v4 B = {0, 0, 0, 0};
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


extern "C" __global__ void aaie_blk_bwd_dx_wmma(
    const signed char* __restrict__ args_dy,
    const unsigned char* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ dx,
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
    aaie_i32v8 acc = {0, 0, 0, 0, 0, 0, 0, 0};

    const auto fill_tile = [&](int buf, int k0) {
        const int lim = mt ? 512 : 256;
        for (int idx = tid; idx < lim; idx += (int)blockDim.x) {
            int s = idx >> 8;
            int loc = idx & 255;
            const int nn = loc / 16;
            const int kk = loc % 16;
            const int col = cblock + s * 16 + nn;
            const int byte_idx = col / 4;
            const int pos = col % 4;
            unsigned int code = (codes[(long)(k0 + kk) * bytes_per_row + byte_idx] >> (2 * pos)) & 3u;
            btiles[buf][s][kk * 16 + nn] = (signed char)((code == 0u) ? -1 : ((code == 2u) ? 1 : 0));
        }
    };
    if (rows > 0) fill_tile(0, 0);
    __syncthreads();
    for (int k0 = 0, buf = 0; k0 < rows; k0 += 16, buf ^= 1) {
        const signed char* bt = btiles[buf][ctile];
        aaie_i32v4 A = {0, 0, 0, 0};
        if (lane < 16 && (lane & 1) == 0) {
            const signed char* arow = args_dy + (long)(t0 + lane / 2) * rows + k0;
            const unsigned int* ap = reinterpret_cast<const unsigned int*>(arow);
            A[0] = (int32_t)ap[0]; A[1] = (int32_t)ap[1]; A[2] = (int32_t)ap[2]; A[3] = (int32_t)ap[3]; // u32 loads: row stride %16==0 (host gate), base 256B-aligned, k0 %16==0
        }
        aaie_i32v4 B = {0, 0, 0, 0};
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
        __syncthreads();
        if (k0 + 16 < rows) fill_tile(buf ^ 1, k0 + 16);
        __syncthreads();
    }
    if (lane < 16) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float s = scales[t0 + r];
            dx[(long)(t0 + r) * cols + (cbase + lane)] =
                (s == 0.0f) ? 0.0f : ((float)acc[r] / s * wg);
        }
    }
}


#endif // AAIE_HAS_RDNA_WMMA

// Split-K dW: dw_partial[split, r, c] accumulated over a token slice; host sums slices
// in a second kernel (or atomically adds). Keeps ascending-t order inside each slice.

extern "C" __global__ void aaie_blk_gemm_tn8_sk(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dw,
    int t_begin,
    int t_end,
    int rows,
    int cols)
{
    const int c = threadIdx.x;
    if (c >= cols) return;
    const int r0 = blockIdx.x * 8;
    int n = rows - r0;
    if (n > 8) n = 8;
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    for (int t = t_begin; t < t_end; ++t) {
        const float xv = x[(long)t * cols + c];
        const float* g = dy + (long)t * rows + r0;
        for (int j = 0; j < n; ++j) {
            acc[j] += g[j] * xv;
        }
    }
    for (int j = 0; j < n; ++j) dw[(long)(r0 + j) * cols + c] = acc[j];
}


// dx[t,c] = sum_r dy[t,r] * trit(r,c) — ascending r, like TernaryWeights::backward_input.

extern "C" __global__ void aaie_blk_bwd_dx(

    const float* __restrict__ dy,

    const unsigned char* __restrict__ codes,

    float* __restrict__ dx,

    int tokens,

    int rows,

    int cols,

    float wgamma, const float* wgamma_dev)

{

    const float wg = (wgamma_dev != nullptr) ? *wgamma_dev : wgamma;

    const int t = blockIdx.y;

    const int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= tokens || c >= cols) return;



    const int bytes_per_row = (cols + 3) / 4;

    const long cbyte = c / 4;

    const int cpos = c % 4;



    float acc = 0.0f;

    for (int r = 0; r < rows; ++r) {

        const float g = dy[(long)t * rows + r];

        if (g == 0.0f) continue;

        const float w = (float)blk_tq1(codes[(long)r * bytes_per_row + cbyte], cpos);

        acc += g * w * wg;

    }

    dx[(long)t * cols + c] = acc;

}



// dw[r,c] = sum_t dy[t,r] * x[t,c] — ascending t (8 rows per workgroup, as in head bwd_dw).

extern "C" __global__ void aaie_blk_gemm_tn8(

    const float* __restrict__ dy, // [tokens, rows]

    const float* __restrict__ x,  // [tokens, cols]

    float* __restrict__ dw,       // [rows, cols]

    int tokens,

    int rows,

    int cols)

{

    const int c = threadIdx.x;

    if (c >= cols) return;

    const int r0 = blockIdx.x * 8;

    int n = rows - r0;

    if (n > 8) n = 8;



    float acc[8];

    #pragma unroll

    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;



    for (int t = 0; t < tokens; ++t) {

        const float xv = x[(long)t * cols + c];

        const float* g = dy + (long)t * rows + r0;

        for (int j = 0; j < n; ++j) {

            const float gj = g[j];

            if (gj != 0.0f) acc[j] += gj * xv;

        }

    }

    for (int j = 0; j < n; ++j) dw[(long)(r0 + j) * cols + c] = acc[j];

}



// ---------------------------------------------------------------------------------------------

// Mixer backward pieces.

// ---------------------------------------------------------------------------------------------



// dv = dp*gate; dz = dp*v*gate*(1-gate) — CPU expression order ((dp*v)*g)*(1-g).

extern "C" __global__ void aaie_blk_dv_dz(

    const float* __restrict__ dp,   // [tokens, dim]

    const float* __restrict__ gate, // [tokens, dim]

    const float* __restrict__ v,    // [tokens, dim]

    float* __restrict__ dv,         // [tokens, dim]

    float* __restrict__ dz,         // [tokens, dim]

    long n)

{

    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    const float d = dp[i];

    const float g = gate[i];

    dv[i] = d * g;

    dz[i] = d * v[i] * g * (1.0f - g);

}



// dw[c,j] = sum_{t>=o_j} dq[t,c] * a[t-o_j,c], tokens ascending — one thread per (c, j).

extern "C" __global__ void aaie_blk_conv_dw(

    const float* __restrict__ dq, // [tokens, dim]

    const float* __restrict__ a,  // [tokens, dim]

    const int* __restrict__ offs, // [taps]

    float* __restrict__ dw,       // [dim, taps]

    int tokens,

    int dim,

    int taps,

    int seg_len)

{

    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= (long)dim * taps) return;

    const int c = (int)(idx / taps);

    const int j = (int)(idx % taps);

    const int o = offs[j];



    float acc = 0.0f;

    if (seg_len > 0) {

        for (int s0 = 0; s0 < tokens; s0 += seg_len) {

            const int te = (tokens - s0 < seg_len) ? tokens : s0 + seg_len;

            for (int t = s0 + o; t < te; ++t) {

                acc += dq[(long)t * dim + c] * a[(long)(t - o) * dim + c];

            }

        }

    } else {

        for (int t = o; t < tokens; ++t) {

            acc += dq[(long)t * dim + c] * a[(long)(t - o) * dim + c];

        }

    }

    dw[idx] = acc;

}



// dx[r,c] = sum_j dq[r+o_j,c] * w[c,j] (gate pass): writes the dx buffer, taps ascending.

extern "C" __global__ void aaie_blk_conv_dx_gate(

    const float* __restrict__ dq, // [tokens, dim]

    const float* __restrict__ w,  // [dim, taps]

    const int* __restrict__ offs, // [taps]

    float* __restrict__ dx,       // [tokens, dim]

    int tokens,

    int dim,

    int taps,

    int seg_len)

{

    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;

    const long total = (long)tokens * dim;

    if (idx >= total) return;

    const int r = (int)(idx / dim);

    const int c = (int)(idx % dim);

    const int lt = (seg_len > 0) ? (r % seg_len) : r;



    float acc = 0.0f;

    for (int j = 0; j < taps; ++j) {

        const int t = r + offs[j];

        if (t >= tokens || (seg_len > 0 && lt + offs[j] >= seg_len)) continue;

        acc += dq[(long)t * dim + c] * w[c * taps + j];

    }

    dx[idx] = acc;

}



// Same, but adds into dx (value pass): dx[c] += dq*w per tap, read-modify-write each step,

// which is the CPU's rounding order (gate pass fully before value pass).

extern "C" __global__ void aaie_blk_conv_dx_val(

    const float* __restrict__ dq, // [tokens, dim]

    const float* __restrict__ w,  // [dim, taps]

    const int* __restrict__ offs, // [taps]

    float* __restrict__ dx,       // [tokens, dim]

    int tokens,

    int dim,

    int taps,

    int seg_len)

{

    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;

    const long total = (long)tokens * dim;

    if (idx >= total) return;

    const int r = (int)(idx / dim);

    const int c = (int)(idx % dim);

    const int lt = (seg_len > 0) ? (r % seg_len) : r;



    for (int j = 0; j < taps; ++j) {

        const int t = r + offs[j];

        if (t >= tokens || (seg_len > 0 && lt + offs[j] >= seg_len)) continue;

        dx[idx] += dq[(long)t * dim + c] * w[c * taps + j];

    }

}



// ---------------------------------------------------------------------------------------------
// Tap-gate kernels (input-dependent tap weights r[t,j] = 2*sigmoid((u_j . x_t)/d)).
// With u = 0 every r is exactly 1 and these match aaie_blk_mixer_zv / aaie_blk_conv_dw /
// aaie_blk_conv_dx_gate+aaie_blk_conv_dx_val numerically; the plain path stays untouched
// and is used whenever tap_gate is off. Backward mirrors CPU gated_conv_backward:
//   dq = dz*G + dv*V; dx[xi] += dq*r; dr[t,j] = sum_c dq_c * x[xi,c];
//   dG += dz*x[xi]*r; dV += dv*x[xi]*r; ds = dr*r*(1-r/2);
//   dsel[j,c] += ds*x[t,c]/d; dx[t,c] += ds*u[j,c]/d.
// sel_bwd runs in three modes (0: dr, 1: dsel, 2: dx-add) so no atomics are needed.
// ---------------------------------------------------------------------------------------------

extern "C" __global__ void aaie_blk_sel_fwd(
    const float* __restrict__ x,     // [tokens, dim]
    const float* __restrict__ sel_w, // [taps, dim]
    float* __restrict__ r,           // [tokens, taps]
    int tokens,
    int dim,
    int taps)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    const float* row = x + (long)t * dim;
    float* rr = r + (long)t * taps;
    const float inv_d = 1.0f / (float)dim;
    for (int j = 0; j < taps; ++j) {
        const float* u = sel_w + (long)j * dim;
        float acc = 0.0f;
        for (int c = 0; c < dim; ++c) acc += u[c] * row[c];
        rr[j] = 2.0f * blk_sigmoid(acc * inv_d);
    }
}

extern "C" __global__ void aaie_blk_mixer_zv_gated(
    const float* __restrict__ x,
    const float* __restrict__ gate_w,
    const float* __restrict__ val_w,
    const int* __restrict__ offs,
    const float* __restrict__ r,     // [tokens, taps]
    float* __restrict__ z,
    float* __restrict__ v,
    float* __restrict__ gate,
    float* __restrict__ p,
    int tokens,
    int dim,
    int taps,
    int seg_len)
{
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long total = (long)tokens * dim;
    if (idx >= total) return;
    const int t = (int)(idx / dim);
    const int c = (int)(idx % dim);
    const int lt = (seg_len > 0) ? (t % seg_len) : t;
    float zz = 0.0f;
    float vv = 0.0f;
    for (int j = 0; j < taps; ++j) {
        const int o = offs[j];
        if (o > lt) continue;
        const float xv = x[(long)(t - o) * dim + c] * r[(long)t * taps + j];
        zz += gate_w[c * taps + j] * xv;
        vv += val_w[c * taps + j] * xv;
    }
    const float g = blk_sigmoid(zz);
    z[idx] = zz;
    v[idx] = vv;
    gate[idx] = g;
    p[idx] = vv * g;
}

// dw[c,j] = sum_{t>=o_j} dq[t,c] * a[t-o_j,c] * r[t,j], tokens ascending.
extern "C" __global__ void aaie_blk_conv_dw_gated(
    const float* __restrict__ dq,
    const float* __restrict__ a,
    const int* __restrict__ offs,
    const float* __restrict__ r,
    float* __restrict__ dw,
    int tokens,
    int dim,
    int taps,
    int seg_len)
{
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)dim * taps) return;
    const int c = (int)(idx / taps);
    const int j = (int)(idx % taps);
    const int o = offs[j];
    float acc = 0.0f;
    if (seg_len > 0) {
        for (int s0 = 0; s0 < tokens; s0 += seg_len) {
            const int te = (tokens - s0 < seg_len) ? tokens : s0 + seg_len;
            for (int t = s0 + o; t < te; ++t) {
                acc += dq[(long)t * dim + c] * a[(long)(t - o) * dim + c] * r[(long)t * taps + j];
            }
        }
    } else {
        for (int t = o; t < tokens; ++t) {
            acc += dq[(long)t * dim + c] * a[(long)(t - o) * dim + c] * r[(long)t * taps + j];
        }
    }
    dw[idx] = acc;
}

// dx[r,c] = sum_j (dz[r+o_j,c]*G[c,j] + dv[r+o_j,c]*V[c,j]) * r[r+o_j, j] — writes dx.
extern "C" __global__ void aaie_blk_conv_dx_gate_gated(
    const float* __restrict__ dz,
    const float* __restrict__ dv,
    const float* __restrict__ gate_w,
    const float* __restrict__ val_w,
    const int* __restrict__ offs,
    const float* __restrict__ r,
    float* __restrict__ dx,
    int tokens,
    int dim,
    int taps,
    int seg_len)
{
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long total = (long)tokens * dim;
    if (idx >= total) return;
    const int row = (int)(idx / dim);
    const int c = (int)(idx % dim);
    const int lt = (seg_len > 0) ? (row % seg_len) : row;
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) {
        const int t = row + offs[j];
        if (t >= tokens || (seg_len > 0 && lt + offs[j] >= seg_len)) continue;
        const float dq = dz[(long)t * dim + c] * gate_w[c * taps + j]
            + dv[(long)t * dim + c] * val_w[c * taps + j];
        acc += dq * r[(long)t * taps + j];
    }
    dx[idx] = acc;
}

// mode 0: dr[t,j] = sum_c dq[t,c] * a[t-o_j,c] (0 when the tap is out of segment)
// mode 1: dsel[j,c] = inv_d * sum_t ds[t,j] * a[t,c], ds = dr*r*(1-r/2)
// mode 2: dx[t,c] += inv_d * sum_j ds[t,j] * u[j,c]
extern "C" __global__ void aaie_blk_sel_bwd(
    const float* __restrict__ dz,
    const float* __restrict__ dv,
    const float* __restrict__ gate_w,
    const float* __restrict__ val_w,
    const float* __restrict__ a,
    const float* __restrict__ r,
    const float* __restrict__ u,
    const int* __restrict__ offs,
    float* __restrict__ dr,
    float* __restrict__ dsel,
    float* __restrict__ dx,
    int tokens,
    int dim,
    int taps,
    int seg_len,
    float inv_d,
    int mode)
{
    if (mode == 0) {
        const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (long)tokens * taps) return;
        const int t = (int)(idx / taps);
        const int j = (int)(idx % taps);
        const int lt = (seg_len > 0) ? (t % seg_len) : t;
        const int o = offs[j];
        if (o > lt) { dr[idx] = 0.0f; return; }
        const int xi = t - o;
        float acc = 0.0f;
        for (int c = 0; c < dim; ++c) {
            const float dq = dz[(long)t * dim + c] * gate_w[c * taps + j]
                + dv[(long)t * dim + c] * val_w[c * taps + j];
            acc += dq * a[(long)xi * dim + c];
        }
        dr[idx] = acc;
    } else if (mode == 1) {
        const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (long)taps * dim) return;
        const int j = (int)(idx / dim);
        const int c = (int)(idx % dim);
        float acc = 0.0f;
        for (int t = 0; t < tokens; ++t) {
            const float rv = r[(long)t * taps + j];
            const float ds = dr[(long)t * taps + j] * rv * (1.0f - 0.5f * rv);
            acc += ds * a[(long)t * dim + c];
        }
        dsel[idx] = acc * inv_d;
    } else {
        const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (long)tokens * dim) return;
        const int t = (int)(idx / dim);
        const int c = (int)(idx % dim);
        float acc = 0.0f;
        for (int j = 0; j < taps; ++j) {
            const float rv = r[(long)t * taps + j];
            const float ds = dr[(long)t * taps + j] * rv * (1.0f - 0.5f * rv);
            acc += ds * u[(long)j * dim + c];
        }
        dx[idx] += acc * inv_d;
    }
}

// dgamma[c] = sum_t dy[t,c] * had[t,c], tokens ascending.

extern "C" __global__ void aaie_blk_gain_dw(

    const float* __restrict__ dy,  // [tokens, dim]

    const float* __restrict__ had, // [tokens, dim]

    float* __restrict__ dw,        // [dim]

    int tokens,

    int dim)

{

    const int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (c >= dim) return;

    float acc = 0.0f;

    for (int t = 0; t < tokens; ++t) {

        acc += dy[(long)t * dim + c] * had[(long)t * dim + c];

    }

    dw[c] = acc;

}





// ---------------------------------------------------------------------------------------------

// LDS row kernels (session 33): one workgroup (64 or 256 lanes) per token row in __shared__.

// Serial order is kept inside each butterfly stage, but lanes split the elements: for

// dim=512/1024 this replaces 512 serial global-memory accesses by one lane per element.

// The host launches these only when dim is a power of two <= 2048 (shared row fits LDS).

// Fallback to the serial kernels above stays for larger dims.

// ---------------------------------------------------------------------------------------------

extern "C" __global__ void aaie_blk_rms_fwd_lds(

    const float* __restrict__ x, const float* __restrict__ w,

    float* __restrict__ out, float* __restrict__ z, float* __restrict__ rms,

    int tokens, int dim, float eps)

{

    const int t = blockIdx.x;

    if (t >= tokens) return;

    const int lane = threadIdx.x;

    const int nthreads = blockDim.x;

    __shared__ float red[256];

    __shared__ float sval;

    __shared__ float buf[2048];

    for (int i = lane; i < dim; i += nthreads) buf[i] = x[(long)t * dim + i];

    __syncthreads();

    if (lane == 0) { float tot = 0.0f; for (int i = 0; i < dim; ++i) { const float v = buf[i]; tot += v * v; } red[0] = tot; }

    __syncthreads();

    if (lane == 0) sval = sqrtf(red[0] / (float)dim + eps);

    __syncthreads();

    const float r = sval;

    if (lane == 0) rms[t] = r;

    const float inv = 1.0f / r;

    for (int i = lane; i < dim; i += nthreads) {

        const float zv = buf[i] * inv;

        z[(long)t * dim + i] = zv;

        out[(long)t * dim + i] = zv * w[i];

    }

}



extern "C" __global__ void aaie_blk_rms_bwd_dx_lds(

    const float* __restrict__ dy, const float* __restrict__ z, const float* __restrict__ rms,

    const float* __restrict__ w, float* __restrict__ dx, float* __restrict__ tmp,

    int tokens, int dim)

{

    const int t = blockIdx.x;

    if (t >= tokens) return;

    const int lane = threadIdx.x;

    const int nthreads = blockDim.x;

    __shared__ float red[256];

    __shared__ float mval;

    __shared__ float dzbuf[2048];

    __shared__ float zbuf[2048];

    for (int i = lane; i < dim; i += nthreads) {

        const float dz = dy[(long)t * dim + i] * w[i];

        dzbuf[i] = dz;

        zbuf[i] = z[(long)t * dim + i];

        tmp[(long)t * dim + i] = dz;

    }

    __syncthreads();

    if (lane == 0) { float tot = 0.0f; for (int i = 0; i < dim; ++i) tot += dzbuf[i] * zbuf[i]; red[0] = tot; }

    __syncthreads();

    if (lane == 0) mval = red[0] / (float)dim;

    __syncthreads();

    const float inv_rms = 1.0f / rms[t];

    for (int i = lane; i < dim; i += nthreads) {

        dx[(long)t * dim + i] = (dzbuf[i] - zbuf[i] * mval) * inv_rms;

    }

}



extern "C" __global__ void aaie_blk_fwht_gain_lds(

    float* __restrict__ had, const float* __restrict__ gain, float* __restrict__ m,

    int tokens, int dim, float scale)

{

    const int t = blockIdx.x;

    if (t >= tokens) return;

    const int lane = threadIdx.x;

    const int nthreads = blockDim.x;

    __shared__ float buf[2048];

    float* row = had + (long)t * dim;

    float* mrow = m + (long)t * dim;

    for (int i = lane; i < dim; i += nthreads) buf[i] = row[i];

    __syncthreads();

    for (int h = 1; h < dim; h <<= 1) {

        const int pairs = dim / (2 * h);

        for (int idx = lane; idx < pairs * h; idx += nthreads) {

            const int q = idx / h;

            const int j = q * 2 * h + (idx % h);

            const float a = buf[j];

            const float b = buf[j + h];

            buf[j] = a + b;

            buf[j + h] = a - b;

        }

        __syncthreads();

    }

    for (int i = lane; i < dim; i += nthreads) {

        const float v = buf[i] * scale;

        had[(long)t * dim + i] = v;

        mrow[i] = v * gain[i];

    }

}



extern "C" __global__ void aaie_blk_fwht_scale_lds(

    float* __restrict__ bufp, int tokens, int dim, float scale)

{

    const int t = blockIdx.x;

    if (t >= tokens) return;

    const int lane = threadIdx.x;

    const int nthreads = blockDim.x;

    __shared__ float buf[2048];

    float* row = bufp + (long)t * dim;

    for (int i = lane; i < dim; i += nthreads) buf[i] = row[i];

    __syncthreads();

    for (int h = 1; h < dim; h <<= 1) {

        const int pairs = dim / (2 * h);

        for (int idx = lane; idx < pairs * h; idx += nthreads) {

            const int q = idx / h;

            const int j = q * 2 * h + (idx % h);

            const float a = buf[j];

            const float b = buf[j + h];

            buf[j] = a + b;

            buf[j + h] = a - b;

        }

        __syncthreads();

    }

    for (int i = lane; i < dim; i += nthreads) row[i] = buf[i] * scale;

}



// ---------------------------------------------------------------------------------------------

// Single-token decode step (chat/generate): one row only, history in a device ring buffer.
// `hist` is seeded in CPU window order (oldest row 0, newest row window-1), and the CPU path
// reads tap offset o from the row o steps before the current one: g-o where the current token
// is at g = window. The first GPU step therefore takes pos = 0 (the slot just past the newest
// seeded row, which wraps to the oldest) and writes the current row at pos. From then on the
// newest row is always at (pos-1) mod window, so tap o reads (pos-o) mod window — the same
// rows the CPU window holds after the same number of tokens, only rotated. Offset 0 reads
// a_cur directly. Lane c writes only its own channel cell after its reads, so no race.
// Tap order and arithmetic match aaie_blk_mixer_zv / the CPU stateful path.

// ---------------------------------------------------------------------------------------------


// ---------------------------------------------------------------------------------------------
// Mega decode step (one token, ONE workgroup of 256 lanes): the whole residual block in one
// launch — norm1, ring mixer, FWHT+gain, residual add, norm2, int8 quantize, up GEMM, silu,
// int8 quantize, down GEMM, residual add. One launch per block instead of eleven cuts launch
// overhead, which dominates single-token decode. Arithmetic matches the individual kernels:
// RMS sums in CPU order (lane 0 over the shared row), GEMM dots in int32 (order-free).
// Up GEMM: warp-per-row (8 warps stride over d_ff rows, lanes stride over code bytes).
// Requires dim a power of two <= 1024 and d_ff <= 2048 (host gate); shared use ~20 KB.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void aaie_blk_step_mega(
    const float* __restrict__ x,
    const float* __restrict__ n1w,
    const float* __restrict__ n2w,
    float* __restrict__ hist,
    const float* __restrict__ gate_w,
    const float* __restrict__ val_w,
    const int* __restrict__ offs,
    const float* __restrict__ gain,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ down_codes,
    float* __restrict__ out,
    float eps,
    float up_gamma,
    float down_gamma,
    int dim,
    int d_ff,
    int taps,
    int window,
    int pos)
{
    const int lane = threadIdx.x;
    __shared__ float bufA[1024];        // a, then h1
    __shared__ float bufB[1024];        // p/m, then n2out
    __shared__ float sval;
    __shared__ float qsc;
    __shared__ signed char actsA[1024];
    __shared__ signed char actsB[2048];
    __shared__ float hupS[2048];

    // norm: bufA currently holds src; write dst[i] = src[i] * inv * w[i].
    auto rms_from_bufA = [&](float* __restrict__ dst, const float* __restrict__ w) {
        if (lane == 0) {
            float tot = 0.0f;
            for (int i = 0; i < dim; ++i) { const float v = bufA[i]; tot += v * v; }
            sval = sqrtf(tot / (float)dim + eps);
        }
        __syncthreads();
        const float inv = 1.0f / sval;
        for (int i = lane; i < dim; i += 256) dst[i] = bufA[i] * inv * w[i];
        __syncthreads();
    };

    // 1. norm1: x -> a (bufA)
    for (int i = lane; i < dim; i += 256) bufA[i] = x[i];
    __syncthreads();
    rms_from_bufA(bufA, n1w); // in-place: dst == bufA, lane-wise safe

    // 2. ring mixer -> p (bufB); publish a_cur into hist[pos] per channel after reads
    for (int c = lane; c < dim; c += 256) {
        float zz = 0.0f;
        float vv = 0.0f;
        const float ac = bufA[c];
        for (int j = 0; j < taps; ++j) {
            const int o = offs[j];
            float xv;
            if (o == 0) {
                xv = ac;
            } else {
                int src = (pos - o) % window;
                if (src < 0) src += window;
                xv = hist[(long)src * dim + c];
            }
            zz += gate_w[c * taps + j] * xv;
            vv += val_w[c * taps + j] * xv;
        }
        bufB[c] = vv * blk_sigmoid(zz);
        hist[(long)pos * dim + c] = ac;
    }
    __syncthreads();

    // 3. FWHT in place over bufB; m = had * (1/sqrt(dim)) * gain; h1 = x + m -> bufA
    {
        const float scale = 1.0f / sqrtf((float)dim);
        for (int h = 1; h < dim; h <<= 1) {
            const int pairs = dim / (2 * h);
            for (int idx = lane; idx < pairs * h; idx += 256) {
                const int q = idx / h;
                const int j = q * 2 * h + (idx % h);
                const float a = bufB[j];
                const float b = bufB[j + h];
                bufB[j] = a + b;
                bufB[j + h] = a - b;
            }
            __syncthreads();
        }
        for (int i = lane; i < dim; i += 256) {
            const float m = bufB[i] * scale * gain[i];
            bufA[i] = x[i] + m;
        }
        __syncthreads();
    }

    // 4. norm2: h1 (bufA) -> n2out (bufB)
    rms_from_bufA(bufB, n2w);

    // 5. quantize n2out -> actsA
    {
        float m = 0.0f;
        for (int i = lane; i < dim; i += 256) { const float a = fabsf(bufB[i]); if (a > m) m = a; }
        __shared__ float sm[256];
        sm[lane] = m;
        __syncthreads();
        for (int ss = 128; ss > 0; ss >>= 1) {
            if (lane < ss && sm[lane + ss] > sm[lane]) sm[lane] = sm[lane + ss];
            __syncthreads();
        }
        const float sc = (sm[0] == 0.0f) ? 0.0f : (127.0f / sm[0]);
        if (lane == 0) qsc = sc;
        __syncthreads();
        for (int i = lane; i < dim; i += 256) {
            float q = roundf(bufB[i] * qsc);
            q = fminf(127.0f, fmaxf(-128.0f, q));
            actsA[i] = (signed char)q;
        }
        __syncthreads();
    }

    // 6. up GEMM, warp per row: hupS[r] for r = warp, warp+8, ... (actsA x up_codes[r])
    {
        const float sc = qsc;
        const int bpr = (dim + 3) / 4;
        const int warp = lane >> 5;
        for (int r = warp; r < d_ff; r += 8) {
            const unsigned char* crow = up_codes + (long)r * bpr;
            int acc = 0;
            for (int b = (lane & 31); b < bpr; b += 32) {
                const int j0 = b * 4;
                unsigned int v = crow[b];
                int rem = dim - j0;
                if (rem > 4) rem = 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i >= rem) break;
                    acc += (int)actsA[j0 + i] * blk_tq1(v, i);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
            if ((lane & 31) == 0) {
                hupS[r] = (sc == 0.0f) ? 0.0f : ((float)acc / sc * up_gamma);
            }
        }
        __syncthreads();
    }

    // 7. silu + quantize hup -> actsB (absmax over full d_ff inside this one workgroup)
    {
        float m = 0.0f;
        for (int i = lane; i < d_ff; i += 256) {
            const float hv = hupS[i];
            const float a = fabsf(hv * blk_sigmoid(hv));
            if (a > m) m = a;
        }
        __shared__ float sm[256];
        sm[lane] = m;
        __syncthreads();
        for (int ss = 128; ss > 0; ss >>= 1) {
            if (lane < ss && sm[lane + ss] > sm[lane]) sm[lane] = sm[lane + ss];
            __syncthreads();
        }
        const float sc = (sm[0] == 0.0f) ? 0.0f : (127.0f / sm[0]);
        if (lane == 0) qsc = sc;
        __syncthreads();
        for (int i = lane; i < d_ff; i += 256) {
            const float hv = hupS[i];
            float q = roundf(hv * blk_sigmoid(hv) * qsc);
            q = fminf(127.0f, fmaxf(-128.0f, q));
            actsB[i] = (signed char)q;
        }
        __syncthreads();
    }

    // 8. down GEMM, warp per row: out[c] = x[c] + dot(actsB, down_codes[c]) / sc * gamma
    {
        const float sc = qsc;
        const int bpr = (d_ff + 3) / 4;
        const int warp = lane >> 5;
        for (int c = warp; c < dim; c += 8) {
            const unsigned char* crow = down_codes + (long)c * bpr;
            int acc = 0;
            for (int b = (lane & 31); b < bpr; b += 32) {
                const int j0 = b * 4;
                unsigned int v = crow[b];
                int rem = d_ff - j0;
                if (rem > 4) rem = 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i >= rem) break;
                    acc += (int)actsB[j0 + i] * blk_tq1(v, i);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
            if ((lane & 31) == 0) {
                const float fout = (sc == 0.0f) ? 0.0f : ((float)acc / sc * down_gamma);
                out[c] = x[c] + fout;
            }
        }
    }
}


// Decode front fusion (one token, one workgroup of 256): norm1 + ring mixer + FWHT*gain +
// residual add + norm2, writing n2out. Replaces 5 launches (rms, mixer_step, fwht_gain,
// add2, rms) with one. Arithmetic matches the individual kernels (RMS in CPU order via
// lane 0; mixer taps in the same order; FWHT in shared memory). dim power of two <= 1024.

// Single-token GEMV (decode): warp per output row, acts staged in shared once per workgroup.
// cols <= 4096 (shared acts), any rows. Grid: ceil(rows/8) workgroups of 256 (8 warps).
// Dot products in int32 like aaie_blk_gemm; result bit-identical.
extern "C" __global__ void aaie_blk_gemv1(
    const signed char* __restrict__ acts,    // [cols]
    const unsigned char* __restrict__ codes, // [rows, ceil(cols/4)]
    const float* __restrict__ scales,        // [1]
    float* __restrict__ out,                 // [rows]
    int rows,
    int cols,
    float wgamma)
{
    __shared__ signed char sacts[4096];
    const int lane = threadIdx.x;
    for (int i = lane; i < cols; i += (int)blockDim.x) sacts[i] = acts[i];
    __syncthreads();
    const int warp = (int)threadIdx.x >> 5;
    const int wl = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int bpr = (cols + 3) / 4;
    const unsigned char* crow = codes + (long)row * bpr;
    int acc = 0;
    for (int b = wl; b < bpr; b += 32) {
        const int j0 = b * 4;
        unsigned int v = crow[b];
        int rem = cols - j0;
        if (rem > 4) rem = 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= rem) break;
            acc += (int)sacts[j0 + i] * blk_tq1(v, i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (wl == 0) {
        const float sc = scales[0];
        out[row] = (sc == 0.0f) ? 0.0f : ((float)acc / sc * wgamma);
    }
}

extern "C" __global__ void aaie_blk_front_step(
    const float* __restrict__ x,
    const float* __restrict__ n1w,
    const float* __restrict__ n2w,
    float* __restrict__ hist,
    const float* __restrict__ gate_w,
    const float* __restrict__ val_w,
    const int* __restrict__ offs,
    const float* __restrict__ gain,
    float* __restrict__ n2out,
    float* __restrict__ h1_out,
    float eps,
    int dim,
    int taps,
    int window,
    int pos)
{
    const int lane = threadIdx.x;
    __shared__ float bufA[1024];
    __shared__ float bufB[1024];
    __shared__ float sval;

    // norm1: a = x * (1/rms) * n1w (rms sum in CPU order via lane 0)
    for (int i = lane; i < dim; i += 256) bufA[i] = x[i];
    __syncthreads();
    if (lane == 0) {
        float tot = 0.0f;
        for (int i = 0; i < dim; ++i) { const float v = bufA[i]; tot += v * v; }
        sval = sqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    {
        const float inv = 1.0f / sval;
        for (int i = lane; i < dim; i += 256) bufA[i] = bufA[i] * inv * n1w[i];
    }
    __syncthreads();

    // ring mixer -> p (bufB); publish a_cur per channel after reads
    for (int c = lane; c < dim; c += 256) {
        float zz = 0.0f;
        float vv = 0.0f;
        const float ac = bufA[c];
        for (int j = 0; j < taps; ++j) {
            const int o = offs[j];
            float xv;
            if (o == 0) {
                xv = ac;
            } else {
                int src = (pos - o) % window;
                if (src < 0) src += window;
                xv = hist[(long)src * dim + c];
            }
            zz += gate_w[c * taps + j] * xv;
            vv += val_w[c * taps + j] * xv;
        }
        bufB[c] = vv * blk_sigmoid(zz);
        hist[(long)pos * dim + c] = ac;
    }
    __syncthreads();

    // FWHT over bufB; m = had*scale*gain; h1 = x + m -> bufA
    {
        const float scale = 1.0f / sqrtf((float)dim);
        for (int h = 1; h < dim; h <<= 1) {
            const int pairs = dim / (2 * h);
            for (int idx = lane; idx < pairs * h; idx += 256) {
                const int q = idx / h;
                const int j = q * 2 * h + (idx % h);
                const float a = bufB[j];
                const float b = bufB[j + h];
                bufB[j] = a + b;
                bufB[j + h] = a - b;
            }
            __syncthreads();
        }
        for (int i = lane; i < dim; i += 256) {
            const float h1v = x[i] + bufB[i] * scale * gain[i];
            bufA[i] = h1v;
            h1_out[i] = h1v;
        }
        __syncthreads();
    }

    // norm2: h1 (bufA) -> n2out
    {
        if (lane == 0) {
            float tot = 0.0f;
            for (int i = 0; i < dim; ++i) { const float v = bufA[i]; tot += v * v; }
            sval = sqrtf(tot / (float)dim + eps);
        }
        __syncthreads();
        const float inv = 1.0f / sval;
        for (int i = lane; i < dim; i += 256) n2out[i] = bufA[i] * inv * n2w[i];
    }
}

// Decode tail fusion (one token): g = silu(h); quantize g -> acts/scales. Replaces the
// silu launch + quantize launch with one. h is [d_ff] in global memory.
extern "C" __global__ void aaie_blk_silu_quantize(
    const float* __restrict__ h,
    signed char* __restrict__ acts,
    float* __restrict__ scales,
    int d_ff)
{
    const int lane = threadIdx.x;
    const int nt = blockDim.x;
    float m = 0.0f;
    for (int i = lane; i < d_ff; i += nt) {
        const float hv = h[i];
        const float a = fabsf(hv * blk_sigmoid(hv));
        if (a > m) m = a;
    }
    __shared__ float sm[256];
    sm[lane] = m;
    __syncthreads();
    for (int ss = nt / 2; ss > 0; ss >>= 1) {
        if (lane < ss && sm[lane + ss] > sm[lane]) sm[lane] = sm[lane + ss];
        __syncthreads();
    }
    const float sc = (sm[0] == 0.0f) ? 0.0f : (127.0f / sm[0]);
    if (lane == 0) scales[0] = sc;
    for (int i = lane; i < d_ff; i += nt) {
        const float hv = h[i];
        float q = roundf(hv * blk_sigmoid(hv) * sc);
        q = fminf(127.0f, fmaxf(-128.0f, q));
        acts[i] = (signed char)q;
    }
}


extern "C" __global__ void aaie_blk_mixer_step(

    const float* __restrict__ hist,     // [window, dim] ring buffer (device-resident)

    const float* __restrict__ a_cur,    // [dim] current mixer input row

    const float* __restrict__ gate_w,   // [dim, taps]

    const float* __restrict__ val_w,    // [dim, taps]

    const int* __restrict__ offs,       // [taps]

    float* __restrict__ z,              // [dim]

    float* __restrict__ v,              // [dim]

    float* __restrict__ gate,           // [dim]

    float* __restrict__ p,              // [dim]

    int dim,

    int taps,

    int window,

    int pos)

{

    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= dim) return;

    const int c = (int)idx;



    float zz = 0.0f;

    float vv = 0.0f;

    for (int j = 0; j < taps; ++j) {

        const int o = offs[j];

        float xv;

        if (o == 0) {

            xv = a_cur[c];

        } else {

            int src = (pos - o) % window;

            if (src < 0) src += window;

            xv = hist[(long)src * dim + c];

        }

        zz += gate_w[c * taps + j] * xv;

        vv += val_w[c * taps + j] * xv;

    }

    const float g = blk_sigmoid(zz);

    z[idx] = zz;

    v[idx] = vv;

    gate[idx] = g;

    p[idx] = vv * g;

    // Publish the current row into the ring for the next token (own channel only).

    const_cast<float*>(hist)[(long)pos * dim + c] = a_cur[c];

}

