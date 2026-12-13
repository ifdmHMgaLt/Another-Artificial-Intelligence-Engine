// AAIE — device-resident training step residue kernels for gfx1102.
//
// The fused block + head kernels already own the bulk math. What was left on the CPU in the
// old step: (a) the final RMSNorm between the last block and the head, (b) the embedding
// scatter of token gradients, (c) the global gradient-norm clip, and (d) the per-row grad
// accumulation of the block kernels, which wrote into a slot scratch buffer that then had to
// be downloaded and added on the host. These kernels close that gap so one training step is
// a single chain of enqueues on one stream:
//
//   aaie_step_rms_fwd    RMSNorm forward, same serial order as the CPU RmsNorm::forward
//   aaie_step_rms_bwd_dx RMSNorm backward dx, same serial order as RmsNorm::backward (`dx` part)
//   aaie_step_rms_bwd_dw RMSNorm backward `dw` accumulated over tokens, ascending token order
//   aaie_step_embed_gather  embed[ids] -> x rows (same clamping as MiniModel::forward)
//   aaie_step_embed_scatter_add  dx rows -> embed_grad[ids] (atomic add; rows are distinct
//                        sequences so two lanes never touch the same (token, dim) cell, and
//                        within one row the lanes are distinct — atomics are belt-and-braces
//                        for duplicate tokens across sequences processed in one chain)
//   aaie_step_axpy       dst += alpha * src  (gradient accumulation / 1/batch scaling)
//   aaie_step_partial_sq per-workgroup partial sum of squares over the flat grad buffer
//   aaie_step_scale_inplace  g *= factor  (clip rescale, one thread per element)
//
// The clip chain is: partial_sq (grid-stride, 256 workgroups) -> one workgroup sums the
// partials -> host computes factor (or a tiny second kernel `aaie_step_clip_factor` writes
// it; the host reads the two scalars only when the step ends anyway) -> scale_inplace.
// The norm itself is only reported, never needed on the host mid-step.

#include <hip/hip_runtime.h>

// ---------------------------------------------------------------- RMSNorm forward
// Identical arithmetic to `RmsNorm::forward` (serial ascending sums, one thread per token):
// ss = Σ x²; rms = sqrt(ss/dim + eps); z = x/rms; out = z * w.
extern "C" __global__ void aaie_step_rms_fwd(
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

// ---------------------------------------------------------------- RMSNorm backward (dx part)
// dx = (dz - z * mean(dz*z)) / rms, dz = dy * w. Identical order to `RmsNorm::backward`.
extern "C" __global__ void aaie_step_rms_bwd_dx(
    const float* __restrict__ dy,  // [tokens, dim]
    const float* __restrict__ z,   // [tokens, dim]
    const float* __restrict__ rms, // [tokens]
    const float* __restrict__ w,   // [dim]
    float* __restrict__ dx,        // [tokens, dim]
    int tokens,
    int dim)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    const float* zrow = z + (long)t * dim;
    const float* grow = dy + (long)t * dim;
    float* drow = dx + (long)t * dim;
    const float inv_rms = 1.0f / rms[t];

    float mean = 0.0f;
    for (int i = 0; i < dim; ++i) mean += (grow[i] * w[i]) * zrow[i];
    mean /= (float)dim;
    for (int i = 0; i < dim; ++i) {
        drow[i] = (grow[i] * w[i] - zrow[i] * mean) * inv_rms;
    }
}

// ---------------------------------------------------------------- RMSNorm backward (dw part)
// dw[j] = Σ_t dy[t, j] * z[t, j], ascending token order, one thread per lane. When the
// batch has several segments the host launches this per segment with `add` semantics —
// cheaper than atomics and exact same accumulation order as the CPU loop over rows.
extern "C" __global__ void aaie_step_rms_bwd_dw(
    const float* __restrict__ dy,  // [tokens, dim]
    const float* __restrict__ z,   // [tokens, dim]
    float* __restrict__ dw,        // [dim] (accumulated in place)
    int tokens,
    int dim)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;
    float acc = dw[j];
    for (int t = 0; t < tokens; ++t) {
        acc += dy[(long)t * dim + j] * z[(long)t * dim + j];
    }
    dw[j] = acc;
}

// ---------------------------------------------------------------- Embedding gather
// x[t, :] = embed[min(ids[t], vocab-1), :]. One thread per element.
extern "C" __global__ void aaie_step_embed_gather(
    const float* __restrict__ embed, // [vocab, dim]
    const int* __restrict__ ids,     // [tokens]
    float* __restrict__ x,           // [tokens, dim]
    int tokens,
    int dim,
    int vocab)
{
    // One block per token row, threads stride over the row: id is read once per row
    // (the flat kernel re-read it for every element), and consecutive lanes read/write
    // consecutive addresses, which matters more than the division it removes.
    const int t = blockIdx.x;
    if (t >= tokens) return;
    int id = ids[t];
    if (id < 0 || id >= vocab) id = vocab - 1;
    const float* __restrict__ src = embed + (long)id * dim;
    float* __restrict__ dst = x + (long)t * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) dst[j] = src[j];
}

// ---------------------------------------------------------------- Embedding scatter-add
// eg[id_t, :] += dx[t, :]. One thread per element; atomicAdd guards duplicate token ids.
extern "C" __global__ void aaie_step_embed_scatter_add(
    const float* __restrict__ dx,  // [tokens, dim]
    const int* __restrict__ ids,   // [tokens]
    float* __restrict__ eg,        // [vocab, dim]
    int tokens,
    int dim,
    int vocab)
{
    const int t = blockIdx.x;
    if (t >= tokens) return;
    int id = ids[t];
    if (id < 0 || id >= vocab) id = vocab - 1;
    float* __restrict__ dst = eg + (long)id * dim;
    const float* __restrict__ src = dx + (long)t * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) atomicAdd(dst + j, src[j]);
}

// ---------------------------------------------------------------- dst += alpha * src
extern "C" __global__ void aaie_step_axpy(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float alpha,
    long n)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += alpha * src[i];
}

// ---------------------------------------------------------------- Partial sums of squares
// One workgroup per chunk; the host sums `partials` (<= 256 floats) — negligible.
extern "C" __global__ void aaie_step_partial_sq(
    const float* __restrict__ g,
    float* __restrict__ partials, // [gridDim.x]
    long n,
    long chunk)
{
    const int wg = blockIdx.x;
    const int lane = threadIdx.x;
    const int nthreads = blockDim.x;
    const long begin = (long)wg * chunk;
    const long end = min(n, begin + chunk);
    float s = 0.0f;
    for (long i = begin + lane; i < end; i += nthreads) {
        const float v = g[i];
        s += v * v;
    }
    __shared__ float red[256];
    red[lane] = s;
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (lane < stride) red[lane] += red[lane + stride];
        __syncthreads();
    }
    if (lane == 0) partials[wg] = red[0];
}

// ---------------------------------------------------------------- In-place scale by value
extern "C" __global__ void aaie_step_scale_inplace(
    float* __restrict__ g,
    float factor,
    long n)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    g[i] *= factor;
}

// ---------------------------------------------------------------- In-place scale by pointer
// Same as above but the factor lives on the device (the clip chain never syncs mid-step).
extern "C" __global__ void aaie_step_scale_ptr(
    float* __restrict__ g,
    const float* __restrict__ factor,
    long n)
{
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    g[i] *= factor[0];
}

// ---------------------------------------------------------------- Clip factor
// factor = norm > max_norm ? max_norm / sqrt(total_sq) : 1. Computed by one thread from
// the reduced partial sum `total_sq[0]` written by the second partial kernel... in the
// two-kernel reduction below `total_sq` is produced by `aaie_step_partial_sq` over the
// partials buffer (grid 1), then this kernel writes the factor the scale kernel reads.
extern "C" __global__ void aaie_step_clip_factor(
    const float* __restrict__ total_sq, // [1]
    float* __restrict__ factor,         // [1]
    float max_norm)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float ts = total_sq[0];
    float norm = sqrtf(ts);
    factor[0] = (norm > max_norm && norm > 0.0f) ? (max_norm / norm) : 1.0f;
}


// LDS row kernels (session 33), same bodies as block.hip, final norm only.
extern "C" __global__ void aaie_step_rms_fwd_lds(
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

extern "C" __global__ void aaie_step_rms_bwd_dx_lds(
    const float* __restrict__ dy, const float* __restrict__ z, const float* __restrict__ rms,
    const float* __restrict__ w, float* __restrict__ dx,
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
    for (int i = lane; i < dim; i += nthreads) { dzbuf[i] = dy[(long)t * dim + i] * w[i]; zbuf[i] = z[(long)t * dim + i]; }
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



// ---------------------------------------------------------------- Stream sequence bump
// Increments *seq by 1 (one thread). Used by the host-side readiness wait: a 4-byte async
// D2H copy of this counter into pinned memory, enqueued after this kernel, is ordered after
// all prior stream work; observing the new value on the host proves the stream got here.
extern "C" __global__ void aaie_step_seq_bump(unsigned int* __restrict__ seq)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) seq[0] += 1u;
}
