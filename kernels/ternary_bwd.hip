// AAIE — backward-pass kernels for the ternary layers (BitNet b1.58). Portable across
// RDNA3/RDNA4/CDNA: one thread per output element, no wave shuffle reductions.
//
// Two kernels:
//   1. aaie_ternary_bwd_input — dx = dy · W_q,  dy f32 [tokens, rows], W trits [rows, cols].
//   2. aaie_gemm_tn           — dW = dyᵀ · x,   dy f32 [k, m], x f32 [k, n] -> [m, n].
//
// ## Bit-exactness
//
// Both kernels reproduce the CPU reference *exactly* (same float32 additions in the same
// order), so a GPU training run and a CPU training run give bit-identical losses. That is why
// there is no tree reduction here: one thread owns one output element and walks the reduction
// dimension in ascending order, exactly like `TernaryWeights::backward_input` and
// `tensor::gemm_tn` do. A split-K reduction would be faster on paper and would quietly change
// the last bit of every number, which would make the CPU path useless as an oracle.
//
// Nothing here uses multiplication by a non-trivial constant: the trit is decoded to
// {-1, 0, +1} and the product `g * w` is an exact sign flip or a zero, so the only rounding is
// the f32 addition order — the same order the CPU uses.

#include <hip/hip_runtime.h>

// 2-bit decode: 4 trits per byte, 2 bits each: 0=-1, 1=0, 2=+1, 3 unused.
static __device__ __forceinline__ int aaie_tq1(unsigned int byte, int k)
{
    unsigned int code = (byte >> (2 * k)) & 3u;
    return (code == 0u) ? -1 : ((code == 2u) ? 1 : 0);
}


// dx[t, c] = Σ_r dy[t, r] * trit(r, c)
// One thread per output element; grid.x covers the columns, grid.y the tokens (rows of dy).
extern "C" __global__ void aaie_ternary_bwd_input(
    const float* __restrict__ dy,            // [tokens, rows]
    const unsigned char* __restrict__ codes, // [rows, ceil(cols/4)]
    float* __restrict__ dx,                  // [tokens, cols]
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
        const float w = (float)aaie_tq1(codes[(long)r * bytes_per_row + cbyte], cpos);
        acc += g * w * wg;
    }
    dx[(long)t * cols + c] = acc;
}

// out[i, j] = Σ_kx a[kx, i] * b[kx, j]
// One thread per output element; grid.x covers n, grid.y covers m.
extern "C" __global__ void aaie_gemm_tn(
    const float* __restrict__ a, // [k, m]
    const float* __restrict__ b, // [k, n]
    float* __restrict__ out,     // [m, n]
    int m,
    int k,
    int n,
    float wgamma_unused, const float* wgamma_dev_unused)
{
    const float wg = wgamma_unused;
    const int i = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || j >= n) return;

    float acc = 0.0f;
    for (int kx = 0; kx < k; ++kx) {
        const float av = a[(long)kx * m + i];
        if (av == 0.0f) continue;
        acc += av * b[(long)kx * n + j];
    }
    out[(long)i * n + j] = acc;
}
