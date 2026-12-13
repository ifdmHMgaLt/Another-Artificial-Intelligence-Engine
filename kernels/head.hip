// AAIE — fused head (vocabulary projection) kernels. Scalar kernels run on every
// target; the two WMMA kernels below are RDNA-only (see kernels/wmma_gemm.hip).
//
// Purpose: keep the whole head step on the device so the 16 MB `logits` / 16 MB `dlogits`
// round trip per step disappears. Before this file, one training step moved ~70 MB over PCIe at
// ~2 GB/s, which is 87% of the GPU time (measured, see context/CHANGELOG.md session 14).
//
//   tokens = rows of the batch (e.g. 512), cols = d_model, rows = vocab
//
// Pipeline, all on one stream, one synchronize at the end:
//   1. aaie_head_quantize  x[f32]      -> acts[i8] + scales[f32]   (per-token absmax, as on CPU)
//   2. aaie_head_logits    acts,codes  -> logits[f32]  [tokens, rows]
//   3. aaie_head_ce        logits      -> dlogits[f32], tloss[f32]  (per-token cross-entropy)
//   4. aaie_head_bwd_dx    dlogits     -> dx[f32]      [tokens, cols]
//   5. aaie_head_bwd_dw    dlogits, x  -> dw[f32]      [rows, cols]
//
// Everything except the softmax reproduces the CPU reference bit for bit (same integer
// accumulation, same float32 order). The softmax uses the device `expf`/`logf`, which are not
// required to match the host libm in the last bit — that difference is measured and documented,
// not hidden.

#include <hip/hip_runtime.h>

static __device__ __forceinline__ int aaie_trit(unsigned int code)
{
    // 0b00 = -1, 0b01 = 0, 0b10 = +1 (2-bit code decode, used by kernels below)
    return (code == 0x2u) ? 1 : ((code == 0x0u) ? -1 : 0);
}

// 2-bit decode: 4 trits per byte, 2 bits each: 0=-1, 1=0, 2=+1, 3 unused.
static __device__ __forceinline__ int aaie_tq1(unsigned int byte, int k)
{
    unsigned int code = (byte >> (2 * k)) & 3u;
    return (code == 0u) ? -1 : ((code == 2u) ? 1 : 0);
}


// Per-token absmax quantization. One workgroup per token, one lane per 64 columns.
extern "C" __global__ void aaie_head_quantize(
    const float* __restrict__ x,       // [tokens, cols]
    signed char* __restrict__ acts,    // [tokens, cols]
    float* __restrict__ scales,        // [tokens]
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
    __shared__ float sm[64];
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

// W1.58A8: logits[t, r] = (acts[t] · trits[r]) / scale[t].
// Same layout, same wave32 reduction and same 4-rows-per-workgroup scheme as
// `aaie_ternary_gemm_int8`, so the numbers are identical to the CPU reference kernel.
extern "C" __global__ void aaie_head_logits(
    const signed char* __restrict__ acts,    // [tokens, cols]
    const unsigned char* __restrict__ codes, // [rows, ceil(cols/4)]
    const float* __restrict__ scales,        // [tokens]
    float* __restrict__ logits,              // [tokens, rows]
    int tokens,
    int rows,
    int cols,
    float wgamma, const float* wgamma_dev)
{
    const float wg = (wgamma_dev != nullptr) ? *wgamma_dev : wgamma;
    // One lane per output element `(token, row)`; each lane walks the whole row of trits.
    //
    // Measured alternatives on this RX 7600 (session 15): one warp + shuffle per (token, row)
    // with a workgroup per row gave 1 048 576 workgroups and ~7 ms per call, and one workgroup
    // per 4 rows looping over all tokens gave ~7 ms as well. Serial per lane is both the simplest
    // and the fastest of the three, because the work is integer and therefore order-free.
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
    logits[(long)token * rows + row] = (scale == 0.0f) ? 0.0f : ((float)acc / scale * wg);
}

// ---------------------------------------------------------------------------------------------
// WMMA GEMM (session 23): same contract as aaie_ternary_gemm_int8, tiles 8x16x16 through the
// RDNA matrix cores. See kernels/wmma_gemm.hip for the measured fragment layout. The host
// calls this only when tokens%8==0, rows%16==0, cols%16==0; integer accumulation is exact, so
// the result is bit-identical to aaie_blk_gemm above.
// ---------------------------------------------------------------------------------------------
typedef int32_t aaie_i32v4 __attribute__((__ext_vector_type__(4)));
typedef int32_t aaie_i32v8 __attribute__((__ext_vector_type__(8)));

// AAIE_WMMA_GATE: RDNA-only (see kernels/block.hip). CDNA runs the scalar head kernels.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) )
#define AAIE_HAS_RDNA_WMMA 1
#else
#define AAIE_HAS_RDNA_WMMA 0
#endif

#if AAIE_HAS_RDNA_WMMA
// Multitile layout: launched with 128 threads it covers a 2x2 block of 8x16 tiles
// (16 tokens x 32 outputs, one wave per tile, both B tiles shared); launched with 32
// threads it is the original single-tile kernel. The host picks per shape, so the
// single-tile path stays the fallback for shapes the 2x2 grid cannot divide.
extern "C" __global__ void aaie_head_logits_wmma(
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


extern "C" __global__ void aaie_head_ce(
    const float* __restrict__ logits, // [tokens, vocab]
    const int* __restrict__ targets,  // [tokens]
    float* __restrict__ dlogits,      // [tokens, vocab]
    float* __restrict__ tloss,        // [tokens]
    int tokens,
    int vocab)
{
    const int t = blockIdx.x;
    if (t >= tokens) return;
    const int lane = threadIdx.x;
    const int nthreads = blockDim.x;

    const float* row = logits + (long)t * vocab;

    float mx = -INFINITY;
    for (int j = lane; j < vocab; j += nthreads) {
        if (row[j] > mx) mx = row[j];
    }
    __shared__ float red[256];
    __shared__ float s_max, s_sum;
    red[lane] = mx;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (lane < s && red[lane + s] > red[lane]) red[lane] = red[lane + s];
        __syncthreads();
    }
    if (lane == 0) s_max = red[0];
    __syncthreads();
    const float max = s_max;

    float sum = 0.0f;
    for (int j = lane; j < vocab; j += nthreads) {
        sum += expf(row[j] - max);
    }
    red[lane] = sum;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (lane < s) red[lane] += red[lane + s];
        __syncthreads();
    }
    if (lane == 0) s_sum = red[0];
    __syncthreads();
    const float log_sum_exp = max + logf(s_sum);

    int target = targets[t];
    if (target < 0 || target >= vocab) target = vocab - 1;

    const float inv_tokens = 1.0f / (float)tokens;
    float* d = dlogits + (long)t * vocab;
    for (int j = lane; j < vocab; j += nthreads) {
        d[j] = expf(row[j] - log_sum_exp) * inv_tokens;
    }
    if (lane == 0) {
        d[target] -= inv_tokens;
        tloss[t] = log_sum_exp - row[target];
    }
    __syncthreads();
}


// Fast backward_input (training only): dx = dy_q @ Wtrit, dy quantized per token to int8.
// A[t,k]=dy_q[t, r0+k], B[k,n]=trit(r0+k, c0+n) from codes. Integer MMA exact; the only
// approximation vs the f32 kernel is dy int8 quantization (same scheme as forward acts).
// Multitile layout: launched with 128 threads it covers a 2x2 block of 8x16 tiles
// (16 tokens x 32 outputs, one wave per tile, both B tiles shared); launched with 32
// threads it is the original single-tile kernel. The host picks per shape, so the
// single-tile path stays the fallback for shapes the 2x2 grid cannot divide.
extern "C" __global__ void aaie_head_bwd_dx_wmma(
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
extern "C" __global__ void aaie_head_bwd_dw_sk(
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

// dx[t, c] = Σ_r dlogits[t, r] * trit(r, c) — ascending r, like the CPU reference.
extern "C" __global__ void aaie_head_bwd_dx(
    const float* __restrict__ dlogits,       // [tokens, rows]
    const unsigned char* __restrict__ codes, // [rows, ceil(cols/4)]
    float* __restrict__ dx,                  // [tokens, cols]
    int rows,
    int cols,
    float wgamma, const float* wgamma_dev)
{
    const float wg = (wgamma_dev != nullptr) ? *wgamma_dev : wgamma;
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;

    const int bytes_per_row = (cols + 3) / 4;
    const long cbyte = c / 4;
    const int cpos = c % 4;

    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        const float g = dlogits[(long)t * rows + r];
        if (g == 0.0f) continue;
        const float w = (float)aaie_tq1(codes[(long)r * bytes_per_row + cbyte], cpos);
        acc += g * w * wg;
    }
    dx[(long)t * cols + c] = acc;
}

// dw[r, c] = Σ_t dlogits[t, r] * x[t, c] — ascending t, like `tensor::gemm_tn`.
//
// One lane per column, eight rows per workgroup, one accumulator per row in registers. The
// obvious version (one thread per output element) measured 17.8 ms per call on the real head:
// every thread streamed `dlogits` on its own and the accumulator chain was the only work in
// flight. Eight independent accumulators per lane give the scheduler something to overlap, and
// each `dlogits[t, r]` load is now a single broadcast per workgroup.
extern "C" __global__ void aaie_head_bwd_dw(
    const float* __restrict__ dlogits, // [tokens, rows]
    const float* __restrict__ x,       // [tokens, cols]
    float* __restrict__ dw,            // [rows, cols]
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
        const float* g = dlogits + (long)t * rows + r0;
        for (int j = 0; j < n; ++j) {
            acc[j] += g[j] * xv;
        }
    }

    for (int j = 0; j < n; ++j) dw[(long)(r0 + j) * cols + c] = acc[j];
}

// Decode head fusion (one token, one workgroup): final RMSNorm + quantize, writing acts.
// Replaces rms_fwd_lds + quantize launches. x is [cols], out acts [cols], scale* [1].
// z scratch: shared read of x (norm needs x twice: sum then scale - done from shared copy).
extern "C" __global__ void aaie_head_norm_quantize(
    const float* __restrict__ x,
    const float* __restrict__ w,
    signed char* __restrict__ acts,
    float* __restrict__ scales,
    float eps,
    int cols)
{
    const int lane = threadIdx.x;
    const int nt = blockDim.x;
    __shared__ float buf[2048];
    __shared__ float sval;
    for (int i = lane; i < cols; i += nt) buf[i] = x[i];
    __syncthreads();
    if (lane == 0) {
        float tot = 0.0f;
        for (int i = 0; i < cols; ++i) { const float v = buf[i]; tot += v * v; }
        sval = sqrtf(tot / (float)cols + eps);
    }
    __syncthreads();
    const float inv = 1.0f / sval;
    float m = 0.0f;
    for (int i = lane; i < cols; i += nt) {
        const float xn = buf[i] * inv * w[i];
        const float a = fabsf(xn);
        if (a > m) m = a;
        buf[i] = xn;
    }
    __syncthreads();
    __shared__ float sm[256];
    sm[lane] = m;
    __syncthreads();
    for (int ss = nt / 2; ss > 0; ss >>= 1) {
        if (lane < ss && sm[lane + ss] > sm[lane]) sm[lane] = sm[lane + ss];
        __syncthreads();
    }
    const float sc = (sm[0] == 0.0f) ? 0.0f : (127.0f / sm[0]);
    if (lane == 0) scales[0] = sc;
    for (int i = lane; i < cols; i += nt) {
        float q = roundf(buf[i] * sc);
        q = fminf(127.0f, fmaxf(-128.0f, q));
        acts[i] = (signed char)q;
    }
}

