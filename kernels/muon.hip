// AAIE — device Muon kernels (opt-in, --opt muon on the resident path).
//
// The host HybridOpt runs Newton-Schulz on the CPU, which drops the resident
// training step to the slow path. These kernels keep the whole step on the
// device: per-matrix momentum update, quintic NS orthogonalization, decay and
// the latent update, all on the same stream as the rest of the step.
//
//   aaie_muon_momentum  buf = mom*buf + g; dir = g + mom*buf (Nesterov) or buf
//   aaie_muon_frob       one workgroup: Frobenius norm -> inv scale (matches the
//                        host `orthogonalize`: inv = 1/(norm + 1e-7); zero -> 0)
//   aaie_muon_gram       A = X X^T on the [rows<=cols] orientation (symmetric:
//                        upper triangle then mirror; reduction order differs from
//                        the host rayon sum, so last-bit equality is NOT claimed)
//   aaie_muon_poly       B = b*A + c*A*A ([rows, rows], one workgroup per row)
//   aaie_muon_apply      X = a*X + B*X (one workgroup per row)
//   aaie_muon_transpose  [r, c] -> [c, r] in place via a scratch buffer
//   aaie_muon_update     p -= lr*mult*(wd*p) + lr*mult*fan_scale*ortho
//   aaie_opt_hyperball   rescale one 2-D latent to a fixed Frobenius norm
//
// The working set of one matrix lives in a scratch buffer owned by the host
// side (`OptState::muon_scratch`), sized for the largest Muon matrix.

#include <hip/hip_runtime.h>

static __device__ __forceinline__ float aaie_red_sum(const float* v, int n, int lane, int nt) {
    __shared__ float red[256];
    float s = 0.0f;
    for (int i = lane; i < n; i += nt) s += v[i];
    red[lane] = s;
    __syncthreads();
    for (int stride = nt / 2; stride > 0; stride >>= 1) {
        if (lane < stride) red[lane] += red[lane + stride];
        __syncthreads();
    }
    return red[0];
}

// buf = mom*buf + g ; dir = g + mom*buf (nesterov) else buf
extern "C" __global__ void aaie_muon_momentum(
    float* __restrict__ buf, const float* __restrict__ g, float* __restrict__ dir,
    long n, float mom, int nesterov)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float b = mom * buf[i] + g[i];
    buf[i] = b;
    dir[i] = nesterov ? (g[i] + mom * b) : b;
}

// inv = 1.0 / (frobenius(g) + 1e-7); zero/non-finite gradient -> 0 (host matches).
extern "C" __global__ void aaie_muon_frob(
    const float* __restrict__ g, float* __restrict__ inv_out, long n)
{
    const int lane = threadIdx.x;
    const int nt = blockDim.x;
    float s = 0.0f;
    for (long i = lane; i < n; i += nt) { const float v = g[i]; s += v * v; }
    __shared__ float red[256];
    red[lane] = s;
    __syncthreads();
    for (int stride = nt / 2; stride > 0; stride >>= 1) {
        if (lane < stride) red[lane] += red[lane + stride];
        __syncthreads();
    }
    if (lane == 0) {
        const float norm = sqrtf(red[0]);
        inv_out[0] = (norm > 0.0f && isfinite(norm)) ? (1.0f / (norm + 1e-7f)) : 0.0f;
    }
}

// A = X X^T, X is [rows, cols] with rows <= cols. One workgroup per output row.
// Reduction is a tree over columns (not the host serial order) — see header.
extern "C" __global__ void aaie_muon_gram(
    const float* __restrict__ x, float* __restrict__ a, int rows, int cols)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const int nt = blockDim.x;
    const float* xr = x + (long)r * cols;
    for (int j = r; j < rows; ++j) {
        const float* xj = x + (long)j * cols;
        float s = 0.0f;
        for (int k = lane; k < cols; k += nt) s += xr[k] * xj[k];
        __shared__ float red[256];
        red[lane] = s;
        __syncthreads();
        for (int stride = nt / 2; stride > 0; stride >>= 1) {
            if (lane < stride) red[lane] += red[lane + stride];
            __syncthreads();
        }
        if (lane == 0) {
            a[(long)r * cols + j] = red[0];
            a[(long)j * cols + r] = red[0];
        }
        __syncthreads();
    }
}

// B = b*A + c*A*A, A is [rows, rows] stored in a [rows, cols]-strided buffer.
extern "C" __global__ void aaie_muon_poly(
    const float* __restrict__ a, float* __restrict__ bmat, int rows, int cols,
    float bcoef, float ccoef)
{
    const int i = blockIdx.x;
    if (i >= rows) return;
    const int lane = threadIdx.x;
    const int nt = blockDim.x;
    for (int j = lane; j < rows; j += nt) {
        float acc = 0.0f;
        for (int k = 0; k < rows; ++k) acc += a[(long)i * cols + k] * a[(long)k * cols + j];
        bmat[(long)i * cols + j] = bcoef * a[(long)i * cols + j] + ccoef * acc;
    }
}

// X = a*X + B*X. One workgroup per output row.
extern "C" __global__ void aaie_muon_apply(
    const float* __restrict__ x, const float* __restrict__ bmat, float* __restrict__ next,
    int rows, int cols, float acoef)
{
    const int i = blockIdx.x;
    if (i >= rows) return;
    const int lane = threadIdx.x;
    const int nt = blockDim.x;
    for (int j = lane; j < cols; j += nt) {
        float v = acoef * x[(long)i * cols + j];
        for (int k = 0; k < rows; ++k) v += bmat[(long)i * cols + k] * x[(long)k * cols + j];
        next[(long)i * cols + j] = v;
    }
}

// out[c*rows + r] = in[r*cols + c]
extern "C" __global__ void aaie_muon_transpose(
    const float* __restrict__ in, float* __restrict__ out, int rows, int cols)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * cols) return;
    const int r = (int)(i / cols);
    const int c = (int)(i % cols);
    out[(long)c * rows + r] = in[i];
}

// p -= lr*mult*wd*p (when wd != 0) then p -= lr*mult*fan_scale*ortho
extern "C" __global__ void aaie_muon_update(
    float* __restrict__ p, const float* __restrict__ ortho, long n,
    float lr_scaled, float wd, float fan_scale)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float pi = p[i];
    if (wd != 0.0f) pi -= lr_scaled * wd * pi;
    p[i] = pi - lr_scaled * fan_scale * ortho[i];
}

// Hyperball: rescale `x` ([rows, cols]) to Frobenius norm `radius`. Mode 0 =
// compute the norm and store it (scalar buffer); mode 1 = scale by radius/norm.
extern "C" __global__ void aaie_opt_hyperball(
    float* __restrict__ x, float* __restrict__ aux, long n, float radius, int mode)
{
    const int lane = threadIdx.x;
    const int nt = blockDim.x;
    if (mode == 0) {
        float s = 0.0f;
        for (long i = lane; i < n; i += nt) { const float v = x[i]; s += v * v; }
        __shared__ float red[256];
        red[lane] = s;
        __syncthreads();
        for (int stride = nt / 2; stride > 0; stride >>= 1) {
            if (lane < stride) red[lane] += red[lane + stride];
            __syncthreads();
        }
        if (lane == 0) aux[0] = sqrtf(red[0]);
        return;
    }
    const float norm = aux[0];
    const float s = (norm > 0.0f && isfinite(norm)) ? (radius / norm) : 1.0f;
    for (long i = (long)blockIdx.x * nt + lane; i < n; i += (long)gridDim.x * nt) x[i] *= s;
}
