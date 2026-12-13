//! Dense f32 tensors and the hand-written CPU GEMM family.
//!
//! There is deliberately no autodiff and no broadcasting framework here: shapes are explicit,
//! every gradient is written by hand in [`crate::nn`], [`crate::mixer`] and [`crate::model`].
//!
//! The CPU kernels below are the *reference* implementation. They are blocked (32-wide k-tiles)
//! and parallelised over output rows with `rayon`. The HIP versions live in `kernels/*.hip` and
//! are dispatched through [`crate::backend`].

use half::bf16;
use rayon::prelude::*;

/// Row-major dense f32 tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n = shape.iter().product();
        Self {
            shape,
            data: vec![0.0; n],
        }
    }

    pub fn filled(shape: Vec<usize>, value: f32) -> Self {
        let n = shape.iter().product();
        Self {
            shape,
            data: vec![value; n],
        }
    }

    pub fn from_vec(shape: Vec<usize>, data: Vec<f32>) -> Self {
        let n: usize = shape.iter().product();
        assert_eq!(n, data.len(), "shape {shape:?} does not match {} values", data.len());
        Self { shape, data }
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn dim(&self, i: usize) -> usize {
        self.shape[i]
    }

    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    pub fn cols(&self) -> usize {
        self.shape[1]
    }

    pub fn reshape(mut self, shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        assert_eq!(n, self.numel(), "cannot reshape {n} values into {shape:?}");
        self.shape = shape;
        self
    }

    pub fn row(&self, i: usize) -> &[f32] {
        let c = self.shape[1];
        &self.data[i * c..i * c + c]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        let c = self.shape[1];
        &mut self.data[i * c..i * c + c]
    }

    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape, "add: shape mismatch");
        Tensor {
            shape: self.shape.clone(),
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a + b)
                .collect(),
        }
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape, "sub: shape mismatch");
        Tensor {
            shape: self.shape.clone(),
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| a - b)
                .collect(),
        }
    }

    pub fn add_inplace(&mut self, other: &Tensor) {
        assert_eq!(self.shape, other.shape, "add_inplace: shape mismatch");
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += *b;
        }
    }

    pub fn scale(&mut self, s: f32) {
        for v in &mut self.data {
            *v *= s;
        }
    }

    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }

    /// Elementwise product of two same-shaped tensors.
    pub fn mul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape, "mul: shape mismatch");
        Tensor {
            shape: self.shape.clone(),
            data: self.data.iter().zip(&other.data).map(|(a, b)| a * b).collect(),
        }
    }

    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }

    pub fn max_abs(&self) -> f32 {
        self.data.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
    }

    pub fn transpose(&self) -> Tensor {
        assert_eq!(self.rank(), 2, "transpose expects a matrix");
        let (r, c) = (self.rows(), self.cols());
        let mut out = Tensor::zeros(vec![c, r]);
        for i in 0..r {
            for j in 0..c {
                out.data[j * r + i] = self.data[i * c + j];
            }
        }
        out
    }

    /// `A [m,k] · B [k,n] -> [m,n]`
    pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
        assert_eq!(a.rank(), 2);
        assert_eq!(b.rank(), 2);
        let (m, k) = (a.rows(), a.cols());
        assert_eq!(k, b.rows(), "matmul: inner dim mismatch");
        let n = b.cols();
        let mut out = Tensor::zeros(vec![m, n]);
        gemm(&a.data, &b.data, m, k, n, &mut out.data);
        out
    }

    /// `A [m,k] · B[n,k]^T -> [m,n]`
    pub fn matmul_nt(a: &Tensor, b: &Tensor) -> Tensor {
        let (m, k) = (a.rows(), a.cols());
        let n = b.rows();
        assert_eq!(k, b.cols(), "matmul_nt: inner dim mismatch");
        let mut out = Tensor::zeros(vec![m, n]);
        gemm_nt(&a.data, &b.data, m, k, n, &mut out.data);
        out
    }

    /// `A [k,m]^T · B [k,n] -> [m,n]`  (used for weight gradients `dy^T · x`)
    pub fn matmul_tn(a: &Tensor, b: &Tensor) -> Tensor {
        let (k, m) = (a.rows(), a.cols());
        assert_eq!(k, b.rows(), "matmul_tn: leading dim mismatch");
        let n = b.cols();
        let mut out = Tensor::zeros(vec![m, n]);
        gemm_tn(&a.data, &b.data, m, k, n, &mut out.data);
        out
    }

    /// Mixed-precision helper: round every value through BF16 and back.
    ///
    /// This is what the BF16 compute path actually does to its inputs; keeping it explicit lets
    /// tests measure the accuracy loss instead of guessing.
    pub fn to_bf16_roundtrip(&self) -> Tensor {
        Tensor {
            shape: self.shape.clone(),
            data: self
                .data
                .iter()
                .map(|&v| f32::from(bf16::from_f32(v)))
                .collect(),
        }
    }

    /// Index of the largest value in row `i`.
    pub fn argmax_in_row(&self, i: usize) -> usize {
        let r = self.row(i);
        let mut best = 0usize;
        for (j, &v) in r.iter().enumerate() {
            if v > r[best] {
                best = j;
            }
        }
        best
    }
}

/// Blocked `A[m,k] · B[k,n]`. Parallel over output rows, 32-deep k-tiles so the inner
/// `B` row stays in L1.
pub fn gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    assert_eq!(out.len(), m * n);
    const TB: usize = 32;
    out.par_chunks_mut(n.max(1))
        .enumerate()
        .for_each(|(i, orow)| {
            orow.fill(0.0);
            let arow = &a[i * k..i * k + k];
            let mut kk = 0;
            while kk < k {
                let kend = (kk + TB).min(k);
                for kx in kk..kend {
                    let av = arow[kx];
                    if av == 0.0 {
                        continue;
                    }
                    let brow = &b[kx * n..kx * n + n];
                    for j in 0..n {
                        orow[j] += av * brow[j];
                    }
                }
                kk = kend;
            }
        });
}

/// `A[m,k] · B[n,k]^T` — one dot product per output element.
pub fn gemm_nt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    assert_eq!(out.len(), m * n);
    out.par_chunks_mut(n.max(1))
        .enumerate()
        .for_each(|(i, orow)| {
            let arow = &a[i * k..i * k + k];
            for j in 0..n {
                let brow = &b[j * k..j * k + k];
                let mut acc = 0.0f32;
                for kx in 0..k {
                    acc += arow[kx] * brow[kx];
                }
                orow[j] = acc;
            }
        });
}

/// `A[k,m]^T · B[k,n]` — axpy over the leading dim, parallel over output rows.
pub fn gemm_tn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    assert_eq!(out.len(), m * n);
    out.par_chunks_mut(n.max(1))
        .enumerate()
        .for_each(|(i, orow)| {
            orow.fill(0.0);
            for kx in 0..k {
                let av = a[kx * m + i];
                if av == 0.0 {
                    continue;
                }
                let brow = &b[kx * n..kx * n + n];
                for j in 0..n {
                    orow[j] += av * brow[j];
                }
            }
        });
}

/// Naive triple-loop matmul. Used **only** as a test oracle (deliberately slow).
pub fn matmul_naive(a: &Tensor, b: &Tensor) -> Tensor {
    let (m, k) = (a.rows(), a.cols());
    let n = b.cols();
    let mut out = Tensor::zeros(vec![m, n]);
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for x in 0..k {
                acc += a.data[i * k + x] * b.data[x * n + j];
            }
            out.data[i * n + j] = acc;
        }
    }
    out
}
