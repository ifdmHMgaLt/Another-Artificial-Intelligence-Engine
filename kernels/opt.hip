// AAIE — device-side AdamW step + ternary re-pack. Portable across RDNA3/RDNA4/CDNA:
// no wave shuffle reductions, blockDim-driven loops only.
//
// The training step used to finish on the CPU: gradients were downloaded, AdamW ran in
// Rust, and every ternary matrix was re-packed on the CPU before the next step uploaded
// the codes again. Here the latent weights, the gradients, the AdamW moments and the
// packed codes can all stay resident on the device:
//
//   aaie_opt_adamw     one thread per element; m/v/p buffers are flat over all params
//   aaie_opt_rowsum    one workgroup per row; per-row sum |x| into a scratch buffer
//   aaie_opt_scale     one workgroup; global absmean = sum(rowsums) / (rows*cols)
//   aaie_opt_pack      one workgroup per row; 2-bit codes + pos/neg bit planes
//
// Numerical contract: the AdamW element update is the same f32 arithmetic as the CPU
// `AdamW::update` (same order of operations, same bias corrections). The pack matches
// `TernaryWeights::pack_from` and `absmean`: ONE scale for the whole matrix (not per
// row), codes 0b00=-1 / 0b01=0 / 0b10=+1, pos/neg planes 64 wide. The CPU absmean is a
// sequential f64 sum; here it is a tree reduction in f32, so the scale can differ in
// the last ulp and a borderline latent can flip its trit. `test/hip_kernels.rs` pins
// the pack output against the CPU packer on random latents (exact for almost all
// elements; tolerance set from the measured flip rate, see context/TESTS.md).

#include <hip/hip_runtime.h>

// p[i] -= lr * (m_hat / (sqrt(v_hat) + eps)) + lr * wd * p[i]   (decoupled decay, as CPU)
// m, v are updated in place. bc1/bc2 are computed on the host from t, exactly as CPU.
extern "C" __global__ void aaie_opt_adamw(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    long n,
    float b1,
    float b2,
    float bc1,
    float bc2,
    float lr,
    float eps,
    float wd)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const float m_hat = mi / bc1;
    const float v_hat = vi / bc2;
    float pi = p[i];
    pi -= lr * (m_hat / (sqrtf(v_hat) + eps));
    if (wd != 0.0f) pi -= lr * wd * pi;
    p[i] = pi;
}

// Per-row sum of |x| (partial sums for the global absmean). One workgroup per row.
extern "C" __global__ void aaie_opt_rowsum(
    const float* __restrict__ latent, // [rows, cols]
    float* __restrict__ rowsums,      // [rows]
    int rows,
    int cols)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const int nthreads = blockDim.x;
    const float* row = latent + (long)r * cols;
    float s = 0.0f;
    for (int j = lane; j < cols; j += nthreads) s += fabsf(row[j]);
    __shared__ float red[256];
    red[lane] = s;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (lane < stride) red[lane] += red[lane + stride];
        __syncthreads();
    }
    if (lane == 0) rowsums[r] = red[0];
}

// Single workgroup: global absmean from the per-row sums.
extern "C" __global__ void aaie_opt_scale(
    const float* __restrict__ rowsums, // [rows]
    float* __restrict__ scale_out,     // [1]
    int rows,
    int cols)
{
    const int lane = threadIdx.x;
    const int nthreads = blockDim.x;
    float s = 0.0f;
    for (int r = lane; r < rows; r += nthreads) s += rowsums[r];
    __shared__ float red[256];
    red[lane] = s;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (lane < stride) red[lane] += red[lane + stride];
        __syncthreads();
    }
    if (lane == 0) {
        const long total = (long)rows * (long)cols;
        scale_out[0] = (total > 0) ? (red[0] / (float)total) : 0.0f;
    }
}

static __device__ __forceinline__ int aaie_opt_trit(float v, float scale)
{
    if (scale == 0.0f || !isfinite(v)) return 0;
    const float q = roundf(v / scale);
    if (q >= 1.0f) return 1;
    if (q <= -1.0f) return -1;
    return 0;
}

// One workgroup per row. One lane owns each output byte / bit-plane word, so there are
// no atomics and no zero-initialisation requirement on the output buffers.
extern "C" __global__ void aaie_opt_pack(
    const float* __restrict__ latent,  // [rows, cols]
    unsigned char* __restrict__ codes, // [rows, ceil(cols/4)]
    unsigned long long* __restrict__ pos,
    unsigned long long* __restrict__ neg,
    const float* __restrict__ scale1, // [1] global absmean
    int rows,
    int cols)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const int nthreads = blockDim.x;
    const float* row = latent + (long)r * cols;
    const float scale = *scale1;

    const int bytes_per_row = (cols + 3) / 4;
    const int words_per_row = (cols + 63) / 64;
    unsigned char* crow = codes + (long)r * bytes_per_row;
    unsigned long long* prow = pos + (long)r * words_per_row;
    unsigned long long* nrow = neg + (long)r * words_per_row;

    for (int b = lane; b < bytes_per_row; b += nthreads) {
        // 2-bit codes: 4 trits per byte, trit k at bits 2k..2k+1: 0=-1, 1=0, 2=+1.
        unsigned int byte = 0u;
        for (int k = 0; k < 4; ++k) {
            const int j = b * 4 + k;
            unsigned int code = 1u; // trit 0
            if (j < cols) {
                int t = aaie_opt_trit(row[j], scale);
                code = (t < 0) ? 0u : ((t > 0) ? 2u : 1u);
            }
            byte |= code << (2 * k);
        }
        crow[b] = (unsigned char)byte;
    }

    for (int w = lane; w < words_per_row; w += nthreads) {
        unsigned long long pw = 0ull, nw = 0ull;
        const int j0 = w * 64;
        const int j1 = min(cols, j0 + 64);
        for (int j = j0; j < j1; ++j) {
            const int trit = aaie_opt_trit(row[j], scale);
            if (trit > 0) pw |= 1ull << (j - j0);
            else if (trit < 0) nw |= 1ull << (j - j0);
        }
        prow[w] = pw;
        nrow[w] = nw;
    }
}

// Codes-only pack: same codes/scale as aaie_opt_pack, but skips pos/neg planes.
extern "C" __global__ void aaie_opt_pack_codes(
    const float* __restrict__ latent,
    unsigned char* __restrict__ codes,
    const float* __restrict__ scale1,
    int rows,
    int cols)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const int nthreads = blockDim.x;
    const float* row = latent + (long)r * cols;
    const float scale = *scale1;
    const int bytes_per_row = (cols + 3) / 4;
    unsigned char* crow = codes + (long)r * bytes_per_row;
    for (int b = lane; b < bytes_per_row; b += nthreads) {
        unsigned int byte = 0u;
        for (int k = 0; k < 4; ++k) {
            const int j = b * 4 + k;
            unsigned int code = 1u;
            if (j < cols) {
                int t = aaie_opt_trit(row[j], scale);
                code = (t < 0) ? 0u : ((t > 0) ? 2u : 1u);
            }
            byte |= code << (2 * k);
        }
        crow[b] = (unsigned char)byte;
    }
}

// 8-bit Adam moments (session 23, block scheme): m int8 / v uint8 with PER-BLOCK scales
// (block = 2048 elements, scales laid out flat [nblocks] for m and v separately, passed as
// two pointers). Per-tensor scales measured badly (session 23: val 10..40 vs 6.57 f32 —
// one global scale wastes almost all codes on the largest gradient). Per-block scales are
// set on the host at seed from the actual f32 moments; the kernel keeps them fixed (fixed
// scales still risk saturation if moments grow past the seed range — see hip.rs for the
// lazy init: opt8 starts only after a few full f32 steps have populated real moments).
// v stored as uint8 (scale = block_max/255), m int8 symmetric (scale = block_max/127).
// Update math identical to aaie_opt_adamw, dequantize on read, quantize on write.
// Deterministic: roundf, clamp to range. Opt-in via AAIE_OPT8=1; f32 path stays default.

extern "C" __global__ void aaie_opt_adamw8(
    float* __restrict__ p,
    const float* __restrict__ g,
    signed char* __restrict__ mq,    // int8 quantized m [n], block b = i>>11
    unsigned char* __restrict__ vq,  // uint8 quantized v [n]
    const float* __restrict__ mscales, // [nblocks] per-block m scales (device ptr)
    const float* __restrict__ vscales, // [nblocks] per-block v scales
    long n,
    long base,                // global flat offset of element 0 (block index = (base+i)>>11)
    float b1,
    float b2,
    float bc1,
    float bc2,
    float lr,
    float eps,
    float wd)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long b = (base + i) >> 11; // block = 2048 elements
    const float ms = mscales[b];
    const float vs = vscales[b];
    const float gi = g[i];
    float mi = b1 * ((float)mq[i] * ms) + (1.0f - b1) * gi;
    float vi = b2 * ((float)vq[i] * vs) + (1.0f - b2) * gi * gi;
    float qm = (ms > 0.0f) ? roundf(mi / ms) : 0.0f;
    qm = fminf(127.0f, fmaxf(-127.0f, qm));
    // Anti-stall: a sub-half-step moment would round to 0 and never move again.
    if (qm == 0.0f && mi != 0.0f) qm = (mi > 0.0f) ? 1.0f : -1.0f;
    mq[i] = (signed char)qm;
    float qv = (vs > 0.0f) ? roundf(vi / vs) : 0.0f;
    qv = fminf(255.0f, fmaxf(1.0f, qv));
    vq[i] = (unsigned char)qv;
    const float m_hat = mi / bc1;
    const float v_hat = vi / bc2;
    float pi = p[i];
    pi -= lr * (m_hat / (sqrtf(v_hat) + eps));
    if (wd != 0.0f) pi -= lr * wd * pi;
    p[i] = pi;
}

// Dequantize int8/uint8 moments into f32 buffers (block scales, mirrors adamw8 layout).
extern "C" __global__ void aaie_opt_dequant8(
    const signed char* __restrict__ mq,
    const unsigned char* __restrict__ vq,
    const float* __restrict__ mscales,
    const float* __restrict__ vscales,
    float* __restrict__ m,
    float* __restrict__ v,
    long n,
    long base)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long b = (base + i) >> 11;
    m[i] = (float)mq[i] * mscales[b];
    v[i] = (float)vq[i] * vscales[b];
}
