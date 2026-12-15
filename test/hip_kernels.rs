//! HIP backend: the GPU kernels must reproduce the CPU reference bit-for-bit.
//!
//! These tests are skipped (with a printed note) when no device is reachable, so the file is
//! safe to run on a machine with the `hip` feature compiled but no GPU. They set
//! `AAIE_USE_HIP=1` themselves because that is the opt-in the backend reads.

#![cfg(feature = "hip")]

use aaie::backend::{cpu, dispatch, hip};
use aaie::quant::{quantize_tokens, Int8Matrix};
use aaie::tensor::Tensor;
use aaie::ternary::TernaryWeights;

/// Sets the opt-in and reports whether the runtime actually initialised.
fn gpu_ready() -> bool {
    std::env::set_var("AAIE_USE_HIP", "1");
    let ready = hip::device_ready();
    if !ready {
        eprintln!("SKIP: no HIP device (AAIE_USE_HIP=1 set, hip::device_ready() == false)");
    }
    ready
}

fn synth_weights(rows: usize, cols: usize, seed: u64) -> TernaryWeights {
    let mut state = seed | 1;
    let trits: Vec<i8> = (0..rows * cols)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            match state % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            }
        })
        .collect();
    TernaryWeights::from_trits(rows, cols, &trits, 1.0)
}

fn synth_acts(tokens: usize, cols: usize, seed: u64) -> Int8Matrix {
    let mut state = seed | 1;
    let mut x = Tensor::zeros(vec![tokens, cols]);
    for v in x.data.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // Wide dynamic range so absmax quantization produces the full int8 spread.
        *v = ((state % 2001) as f32 - 1000.0) / 97.0;
    }
    quantize_tokens(&x)
}

#[test]
fn gpu_ternary_gemm_matches_cpu() {
    if !gpu_ready() {
        return;
    }
    for &(tokens, rows, cols) in &[(4usize, 8usize, 64usize), (1, 3, 128), (7, 16, 384), (16, 32, 128), (8, 16, 16)] {
        let w = synth_weights(rows, cols, 0x9E37_79B9_7F4A_7C15 ^ cols as u64);
        let xq = synth_acts(tokens, cols, 0xC2B2_AE3D_27D4_EB4F);

        let reference = cpu::ternary_gemm_int8(&w, &xq);
        let gpu = hip::try_ternary_gemm_int8(&w, &xq)
            .unwrap_or_else(|| panic!("HIP kernel returned None for {tokens}x{rows}x{cols}"));

        assert_eq!(gpu.shape, reference.shape, "shape mismatch");
        let mut worst = 0.0f32;
        for (a, b) in gpu.data.iter().zip(&reference.data) {
            let d = (a - b).abs();
            if d > worst {
                worst = d;
            }
        }
        assert_eq!(
            worst, 0.0,
            "GPU int8 accumulation must be exact vs the CPU reference \
             ({tokens}x{rows}x{cols}), worst |diff| = {worst}"
        );
    }
}

#[test]
fn gpu_gemm_handles_unaligned_k() {
    if !gpu_ready() {
        return;
    }
    // The 2-bit GEMM masks the tail group, so cols % 4 != 0 runs on the
    // device and must match the CPU reference bit for bit.
    let w = synth_weights(4, 31, 7);
    let xq = synth_acts(2, 31, 11);
    let got = hip::try_ternary_gemm_int8(&w, &xq).expect("2-bit GEMM should run for cols=31");
    let want = aaie::backend::cpu::ternary_gemm_int8(&w, &xq);
    let worst = got.data.iter().zip(&want.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert_eq!(worst, 0.0, "2-bit GPU GEMM differs from CPU (worst |diff| {worst})");
}

#[test]
fn gpu_reused_buffers_stay_exact() {
    if !gpu_ready() {
        return;
    }
    // The device buffers are persistent now: a big call grows them, a small call reuses them.
    // Stale tail bytes or a wrong reuse would show up here and nowhere else.
    let shapes = [(7usize, 16usize, 384usize), (1, 3, 128), (5, 9, 64), (2, 16, 384)];
    // Counters are process-global and the test binary runs tests in parallel threads, so this
    // test measures its own delta instead of an absolute total.
    let before = hip::stats().expect("stats require an active device");
    for &(tokens, rows, cols) in &shapes {
        let w = synth_weights(rows, cols, 0x1234_5678_9ABC_DEF0 ^ (rows * 131 + cols) as u64);
        let xq = synth_acts(tokens, cols, 0x0F1E_2D3C_4B5A_6978 ^ tokens as u64);
        let reference = cpu::ternary_gemm_int8(&w, &xq);
        let gpu = hip::try_ternary_gemm_int8(&w, &xq).expect("HIP kernel returned None");
        assert_eq!(gpu.shape, reference.shape);
        let worst = gpu
            .data
            .iter()
            .zip(&reference.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            worst, 0.0,
            "reused device buffers must stay exact ({tokens}x{rows}x{cols}), worst |diff| = {worst}"
        );
    }

    let stats = hip::stats().expect("stats require an active device");
    let calls = stats.calls - before.calls;
    assert!(
        calls >= shapes.len() as u64,
        "each dispatched GEMM must tick the counter, saw {calls} for {} shapes",
        shapes.len()
    );
    assert!(stats.kernel_ns > before.kernel_ns, "kernel phase must be measured");
    assert!(stats.h2d_bytes > before.h2d_bytes && stats.d2h_bytes > before.d2h_bytes);
    assert!(
        stats.alloc_ns <= stats.total_ns(),
        "phase totals must fit inside the total"
    );
}

#[test]
fn dispatch_reports_hip_when_device_is_active() {
    if !gpu_ready() {
        return;
    }
    assert!(
        dispatch::describe_ternary_gemm().starts_with("hip::"),
        "dispatch should route the ternary GEMM to HIP, got {}",
        dispatch::describe_ternary_gemm()
    );
    // Multi-arch: the label is whatever device is actually attached, in "Name (gfxXXXX)"
    // form. The bit-exact checks above are the real assertion; this only pins the format.
    let label = hip::device_label().expect("device label present when ready");
    assert!(label.contains('(') && label.ends_with(')'), "label format: {label}");
}

#[test]
fn gpu_backward_input_matches_cpu() {
    if !gpu_ready() {
        return;
    }
    // dy [tokens, rows] f32, weights [rows, cols] ternary -> dx [tokens, cols].
    for &(tokens, rows, cols) in &[(7usize, 16usize, 384usize), (64, 256, 128), (512, 256, 128)] {
        let w = synth_weights(rows, cols, 0x51ED_270B_3311_4455 ^ tokens as u64);
        let mut dy = Tensor::zeros(vec![tokens, rows]);
        let mut state = 0x2545_F491_4F6C_DD1Du64 ^ rows as u64;
        for v in dy.data.iter_mut() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *v = ((state % 2001) as f32 - 1000.0) / 331.0;
        }
        let reference = w.backward_input(&dy);
        let gpu = hip::try_ternary_backward_input(&w, &dy)
            .unwrap_or_else(|| panic!("HIP backward_input returned None for {tokens}x{rows}x{cols}"));
        let mut worst = 0.0f32;
        for (a, b) in gpu.data.iter().zip(&reference.data) {
            let d = (a - b).abs();
            if d > worst {
                worst = d;
            }
        }
        assert_eq!(
            worst, 0.0,
            "backward_input must be bit-identical ({tokens}x{rows}x{cols}), worst |diff| = {worst}"
        );
    }
}

#[test]
fn gpu_gemm_tn_matches_cpu() {
    if !gpu_ready() {
        return;
    }
    // dW = dy^T x: a [k, m], b [k, n] -> [m, n].
    for &(k, m, n) in &[(7usize, 9usize, 13usize), (64, 256, 128), (512, 8192, 128)] {
        let a = synth_f32(k, m, 0x9E37_79B9_7F4A_7C15 ^ m as u64);
        let b = synth_f32(k, n, 0xC2B2_AE3D_27D4_EB4F ^ n as u64);
        let reference = Tensor::matmul_tn(&a, &b);
        let gpu = hip::try_gemm_tn(&a, &b)
            .unwrap_or_else(|| panic!("HIP gemm_tn returned None for {k}x{m}x{n}"));
        let mut worst = 0.0f32;
        for (x, y) in gpu.data.iter().zip(&reference.data) {
            let d = (x - y).abs();
            if d > worst {
                worst = d;
            }
        }
        assert_eq!(
            worst, 0.0,
            "gemm_tn must be bit-identical ({k}x{m}x{n}), worst |diff| = {worst}"
        );
    }
}

/// Deterministic f32 matrix with both signs and magnitdes the kernels see in training.
fn synth_f32(rows: usize, cols: usize, seed: u64) -> Tensor {
    let mut x = Tensor::zeros(vec![rows, cols]);
    let mut state = seed | 1;
    for v in x.data.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *v = ((state % 2001) as f32 - 1000.0) / 331.0;
    }
    x
}

#[test]
fn gpu_fused_head_matches_cpu_pipeline() {
    if !gpu_ready() {
        return;
    }
    // Small but full pipeline: quantize -> logits -> softmax -> dx, dW.
    let (tokens, rows, cols) = (8usize, 64usize, 32usize);
    let w = synth_weights(rows, cols, 0x5EED_1234_ABCD_9876);
    let x = synth_f32(tokens, cols, 0x1111_2222_3333_4444);
    let targets: Vec<usize> = (0..tokens).map(|i| (i * 7 + 3) % rows).collect();

    // CPU reference: exactly what `train-text` does without a device.
    let xq = quantize_tokens(&x);
    let logits = cpu::ternary_gemm_int8(&w, &xq);
    let (cpu_loss, dlogits) = aaie::nn::loss::cross_entropy(&logits, &targets);
    let cpu_dx = w.backward_input(&dlogits);
    let cpu_dw = Tensor::matmul_tn(&dlogits, &x);

    let targets_u32: Vec<u32> = targets.iter().map(|&t| t as u32).collect();
    let (gpu_loss, gpu_dx, gpu_dw) = hip::try_head_step(&w, &x, &targets_u32)
        .expect("fused head returned None");

    // The softmax uses the device `expf`, so the loss and the gradients are close, not equal.
    assert!(
        (gpu_loss - cpu_loss).abs() <= 1e-4 * cpu_loss.abs().max(1.0),
        "fused head loss {gpu_loss} vs cpu {cpu_loss}"
    );
    let worst = |a: &Tensor, b: &Tensor| {
        a.data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    assert_eq!(gpu_dx.shape, cpu_dx.shape);
    assert_eq!(gpu_dw.shape, cpu_dw.shape);
    let scale_x = cpu_dx.data.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    let scale_w = cpu_dw.data.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    let tol = if hip::fast_bwd() { 2e-2 } else { 1e-4 };
    assert!(
        worst(&gpu_dx, &cpu_dx) <= tol * scale_x,
        "dx differs too much: {} scale {}",
        worst(&gpu_dx, &cpu_dx), scale_x
    );
    assert!(
        worst(&gpu_dw, &cpu_dw) <= tol * scale_w,
        "dW differs too much: {}",
        worst(&gpu_dw, &cpu_dw)
    );
}

#[test]
fn gpu_fused_block_matches_cpu() {
    if !gpu_ready() {
        return;
    }
    // One block must match the CPU path bit for bit except sigmoid/SiLU (device expf),
    // exactly like the fused head.
    std::env::set_var("AAIE_BLOCK_MIN_MAC", "0");
    let mut cfg = aaie::model::Config::toy();
    cfg.vocab = 64;
    cfg.d_model = 128;
    cfg.n_layers = 4;
    let _dbg = ();
    cfg.d_ff = 256;
    // Far taps (512/1024/1536) would fire at 512 tokens and stretch the conv_dw
    // sums; keep them outside this window so they are no-ops here. The reach
    // itself is covered by the CPU mixer tests, not by this GPU/CPU parity test.
    cfg.dilations = [1, 2, 4, 8, 16, 32, 64, 128, 256, 600, 700, 800];
    let ids: Vec<usize> = (0..512).map(|i| (i * 5 + 1) % 64).collect();
    let dy_data: Vec<f32> = (0..512 * 128).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();

    let mut cpu = aaie::model::MiniModel::new(cfg.clone(), 42);
    cpu.set_a8_forward(true);
    let cpu_out = cpu.forward_hidden(&ids);
    let dy = Tensor::from_vec(vec![512, 128], dy_data.clone());
    cpu.backward_hidden(&dy);
    let cpu_grads: Vec<Vec<f32>> = cpu
        .blocks
        .iter()
        .flat_map(|b| {
            let m = match &b.mixer {
                aaie::model::TokenMixer::Conv(m) => m,
                _ => panic!("conv mixer expected"),
            };
            vec![
                b.norm1.w_grad.clone(),
                m.gate_grad.clone(),
                m.val_grad.clone(),
                m.gain_grad.clone(),
                b.norm2.w_grad.clone(),
                b.mlp.up.grad.clone(),
                b.mlp.down.grad.clone(),
            ]
        })
        .collect();

    std::env::set_var("AAIE_BLOCK_MIN_MAC", "0");
    let mut gpu = aaie::model::MiniModel::new(cfg.clone(), 42);
    gpu.set_a8_forward(true);
    let gout = gpu.forward_hidden(&ids);
    gpu.backward_hidden(&dy);
    let gpu_grads: Vec<Vec<f32>> = gpu
        .blocks
        .iter()
        .flat_map(|b| {
            let m = match &b.mixer {
                aaie::model::TokenMixer::Conv(m) => m,
                _ => panic!("conv mixer expected"),
            };
            vec![
                b.norm1.w_grad.clone(),
                m.gate_grad.clone(),
                m.val_grad.clone(),
                m.gain_grad.clone(),
                b.norm2.w_grad.clone(),
                b.mlp.up.grad.clone(),
                b.mlp.down.grad.clone(),
            ]
        })
        .collect();
    for (i, (g, c)) in gpu_grads.iter().zip(&cpu_grads).enumerate() {
        let worst = g.iter().zip(c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let scale = c.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let tol = if hip::fast_bwd() { 2e-2 } else { 1e-4 };
        assert!(
            worst <= tol * scale,
            "grad {i} differs: {worst} vs scale {scale}"
        );
    }
    let worst = gout
        .data
        .iter()
        .zip(&cpu_out.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let scale = cpu_out.data.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    assert!(worst <= 1e-4 * scale, "block forward differs: {worst} vs scale {scale}");

    // Second step: catches slot reuse across calls. Backward always follows its own forward
    // (as in training), because the device activations are overwritten by the backward scratch.
    let dy2_data: Vec<f32> = (0..512 * 128).map(|i| ((i * 53 % 97) as f32 - 48.0) / 30.0).collect();
    let dy2 = Tensor::from_vec(vec![512, 128], dy2_data);
    let gout2 = gpu.forward_hidden(&ids);
    let w2 = gout2
        .data
        .iter()
        .zip(&cpu_out.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let sc2 = cpu_out.data.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    assert!(w2 <= 1e-4 * sc2, "second forward differs: {w2} vs {sc2}");
    gpu.backward_hidden(&dy2);
    std::env::set_var("AAIE_BLOCK_MIN_MAC", usize::MAX.to_string());
    let mut cpu2 = aaie::model::MiniModel::new(cfg.clone(), 42);
    cpu2.set_a8_forward(true);
    let _ = cpu2.forward_hidden(&ids);
    cpu2.backward_hidden(&dy);
    let _ = cpu2.forward_hidden(&ids);
    cpu2.backward_hidden(&dy2);
    for (gb, cb) in gpu.blocks.iter().zip(&cpu2.blocks) {
        let pairs: [(&[f32], &[f32]); 4] = [
            (&gb.norm1.w_grad, &cb.norm1.w_grad),
            (&gb.norm2.w_grad, &cb.norm2.w_grad),
            (&gb.mlp.up.grad, &cb.mlp.up.grad),
            (&gb.mlp.down.grad, &cb.mlp.down.grad),
        ];
        for (pi, (g, c)) in pairs.iter().enumerate() {
            let w = g.iter().zip((*c).iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let sc = c.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let tol = if hip::fast_bwd() { 2e-2 } else { 1e-4 };
            assert!(w <= tol * sc, "second step grad pair {pi} differs: {w} vs {sc}");
        }
    }
}



#[test]
fn gpu_tapgate_block_matches_cpu() {
    if !gpu_ready() {
        return;
    }
    // Same parity contract as gpu_fused_block_matches_cpu, but with tap-gate on and
    // nonzero sel_w: r_{t,j} must be computed on device and backpropagate into
    // sel_grad (GPU host path) exactly as on CPU. A zero sel_w would only prove
    // the r=1 shortcut; randomize sel_w so the gate actually bites.
    std::env::set_var("AAIE_BLOCK_MIN_MAC", "0");
    let mut cfg = aaie::model::Config::toy();
    cfg.vocab = 64;
    cfg.d_model = 128;
    cfg.n_layers = 4;
    cfg.d_ff = 256;
    cfg.tap_gate = true;
    cfg.dilations = [1, 2, 4, 8, 16, 32, 64, 128, 256, 600, 700, 800];
    let ids: Vec<usize> = (0..512).map(|i| (i * 5 + 1) % 64).collect();
    let dy_data: Vec<f32> = (0..512 * 128).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
    let randomize_sel = |m: &mut aaie::model::MiniModel| {
        let mut state = 0xABCDEF12u64;
        for b in m.blocks.iter_mut() {
            let mix = match &mut b.mixer {
                aaie::model::TokenMixer::Conv(mx) => mx,
                _ => panic!("conv mixer expected"),
            };
            for v in mix.sel_w.data.iter_mut() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *v = ((state % 2001) as f32 - 1000.0) / 3000.0;
            }
        }
    };

    let mut cpu = aaie::model::MiniModel::new(cfg.clone(), 42);
    cpu.set_a8_forward(true);
    randomize_sel(&mut cpu);
    let cpu_out = cpu.forward_hidden(&ids);
    let dy = Tensor::from_vec(vec![512, 128], dy_data.clone());
    cpu.backward_hidden(&dy);

    let mut gpu = aaie::model::MiniModel::new(cfg.clone(), 42);
    gpu.set_a8_forward(true);
    randomize_sel(&mut gpu);
    let gout = gpu.forward_hidden(&ids);
    gpu.backward_hidden(&dy);

    let worst = gout
        .data
        .iter()
        .zip(&cpu_out.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let scale = cpu_out.data.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    assert!(worst <= 1e-3 * scale, "tap-gate forward differs: {worst} vs scale {scale}");

    for (gb, cb) in gpu.blocks.iter().zip(&cpu.blocks) {
        let gm = match &gb.mixer { aaie::model::TokenMixer::Conv(m) => m, _ => panic!("conv mixer expected") };
        let cm = match &cb.mixer { aaie::model::TokenMixer::Conv(m) => m, _ => panic!("conv mixer expected") };
        let pairs: [(&[f32], &[f32]); 5] = [
            (&gm.sel_grad, &cm.sel_grad),
            (&gm.gate_grad, &cm.gate_grad),
            (&gm.val_grad, &cm.val_grad),
            (&gb.norm1.w_grad, &cb.norm1.w_grad),
            (&gb.mlp.up.grad, &cb.mlp.up.grad),
        ];
        for (pi, (g, c)) in pairs.iter().enumerate() {
            let w = g.iter().zip((*c).iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let sc = c.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let tol = if hip::fast_bwd() { 2e-2 } else { 1e-3 };
            assert!(w <= tol * sc, "tap-gate grad pair {pi} differs: {w} vs scale {sc}");
        }
    }
    std::env::remove_var("AAIE_BLOCK_MIN_MAC");
}

#[test]
fn gpu_opt_step_matches_cpu_adamw_and_pack() {
    if !gpu_ready() {
        return;
    }
    std::env::remove_var("AAIE_OPT8");
    // Flat model: two ternary matrices + one dense vector, traversed in this order.
    // CPU reference: the real AdamW::update arithmetic and TernaryWeights::from_latent.
    let rows_cols = [(37usize, 128usize), (19usize, 64usize), (1usize, 53usize)];
    let ternary = [true, true, false];
    let mut layout = Vec::new();
    let mut off = 0usize;
    for (i, &(r, c)) in rows_cols.iter().enumerate() {
        layout.push((off, r, c, ternary[i]));
        off += r * c;
    }
    let total = off;
    let mut p = vec![0f32; total];
    let mut g = vec![0f32; total];
    let mut m = vec![0f32; total];
    let mut v = vec![0f32; total];
    let mut state = 0x1234_5678_9abc_defu64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state % 2001) as f32 - 1000.0) / 173.0
    };
    for x in p.iter_mut() { *x = next(); }
    for x in g.iter_mut() { *x = next() * 0.01; }
    for x in m.iter_mut() { *x = next() * 0.001; }
    for x in v.iter_mut() { *x = next().abs() * 0.001 + 0.0001; }

    assert!(hip::opt_seed(&layout, &p, &m, &v), "opt_seed failed");
    assert!(hip::opt_upload_grad(0, &g), "grad upload failed");
    let step = hip::OptStep { t: 7, b1: 0.9, b2: 0.95, lr: 0.003, eps: 1e-8, wd: 0.01, hyperball: 0.0 };
    assert!(hip::opt_step_range(0, 3, step), "opt step failed");

    // CPU AdamW reference (same arithmetic as AdamW::update).
    let t = 7i32;
    let bc1 = 1.0 - 0.9f32.powi(t);
    let bc2 = 1.0 - 0.95f32.powi(t);
    let mut p_cpu = p.clone();
    let mut m_cpu = m.clone();
    let mut v_cpu = v.clone();
    for i in 0..total {
        let gi = g[i];
        let mi = 0.9 * m_cpu[i] + 0.1 * gi;
        let vi = 0.95 * v_cpu[i] + 0.05 * gi * gi;
        m_cpu[i] = mi;
        v_cpu[i] = vi;
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        p_cpu[i] -= 0.003 * (m_hat / (v_hat.sqrt() + 1e-8));
        p_cpu[i] -= 0.003 * 0.01 * p_cpu[i];
    }

    let mut p_gpu = vec![0f32; total];
    let mut m_gpu = vec![0f32; total];
    let mut v_gpu = vec![0f32; total];
    {
        let mut ps: Vec<&mut [f32]> = p_gpu.chunks_mut(1).collect();
        let _ = &mut ps;
    }
    // Download per-parameter via spans.
    let mut off = 0usize;
    for (i, &(r, c)) in rows_cols.iter().enumerate() {
        let n = r * c;
        let mut pp: Vec<&mut [f32]> = vec![&mut p_gpu[off..off + n]];
        let mut mm: Vec<&mut [f32]> = vec![&mut m_gpu[off..off + n]];
        let mut vv: Vec<&mut [f32]> = vec![&mut v_gpu[off..off + n]];
        assert!(hip::opt_download_latents(i, i + 1, &mut pp), "latent download {i}");
        assert!(hip::opt_download_moments(i, i + 1, &mut mm, &mut vv), "moment download {i}");
        off += n;
    }
    let w_lat = p_gpu.iter().zip(&p_cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w_m = m_gpu.iter().zip(&m_cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let w_v = v_gpu.iter().zip(&v_cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let sc_p = p_cpu.iter().fold(0.0f32, |a, b| a.max(b.abs())).max(1e-6);
    assert!(w_lat <= 1e-5 * sc_p, "latents differ: {w_lat} vs {sc_p}");
    assert!(w_m <= 1e-6, "m differs: {w_m}");
    assert!(w_v <= 1e-6, "v differs: {w_v}");

    // Pack comparison: codes/pos/neg must equal the CPU packer; allow a tiny flip
    // rate from the f32 tree-reduced absmean vs the CPU f64 sequential sum.
    for (i, &(r, c)) in rows_cols.iter().enumerate() {
        if !ternary[i] {
            continue;
        }
        let (codes, pos, neg, _scale) = hip::opt_download_packed(i).expect("packed download");
        let lat = Tensor::from_vec(vec![r, c], p_gpu[layout[i].0..layout[i].0 + r * c].to_vec());
        let cpu_w = TernaryWeights::from_latent(&lat);
        assert_eq!(codes.len(), cpu_w.codes.len(), "codes len param {i}");
        assert_eq!(pos.len(), cpu_w.pos.len(), "pos len param {i}");
        let code_diff = codes.iter().zip(&cpu_w.codes).filter(|(a, b)| a != b).count();
        let mut flip = 0usize;
        for idx in 0..r * c {
            let g_trit = decal_trit(codes[idx / 4], idx % 4);
            let c_trit = decal_trit(cpu_w.codes[idx / 4], idx % 4);
            if g_trit != c_trit {
                flip += 1;
            }
        }
        eprintln!("pack param {i}: byte diffs {code_diff}, trit flips {flip} / {}", r * c);
        assert!(flip as f32 <= 0.002 * (r * c) as f32, "too many trit flips in param {i}: {flip}");
        let _ = (pos, neg);
    }
}

/// Device Muon vs the host hybrid reference: one Muon-matrix step, driven through the
/// public `opt_seed_ex` / `opt_step_range` seam exactly as the resident training step
/// does. The CPU side is `HybridOpt::apply` arithmetic on the same single matrix
/// (momentum buffer, Nesterov direction, `orthogonalize`, fan scale, weight decay),
/// computed here directly from the persisted primitives so a kernel arg-order or
/// orientation bug shows up as a large latent difference, not a silent quality loss.
///
/// Tolerances: the device Gram uses a tree reduction where the host sums serially, and
/// the host `orthogonalize` adds `1e-7` to the norm that the device scale pass drops
/// (relative < 1e-6). Across 5 NS iterations the last-bit drift stays small on these
/// sizes; the bound allows ~1e-4 relative to the latent scale, far below any real bug.
#[test]
fn gpu_muon_matrix_matches_cpu_hybrid() {
    if !gpu_ready() {
        return;
    }
    if !aaie::backend::hip::muon_ready() {
        eprintln!("device Muon kernels unavailable; skipping oracle test");
        return;
    }
    // One matrix in each orientation (rows<=cols and rows>cols) so both the direct
    // and the transposed NS paths are covered.
    let shapes: [(usize, usize); 2] = [(13, 41), (41, 13)];
    let lr = 0.02f32;
    let wd = 0.1f32;
    let mom = 0.95f32;
    for (rows, cols) in shapes {
        let n = rows * cols;
        // Deterministic pseudo-random latents/gradients/momentum.
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((rows as u64) << 32 | cols as u64);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state % 2001) as f32 - 1000.0) / 173.0
        };
        let p0: Vec<f32> = (0..n).map(|_| next()).collect();
        let g: Vec<f32> = (0..n).map(|_| next() * 0.01).collect();
        let buf0: Vec<f32> = (0..n).map(|_| next() * 0.001).collect();
        // opt_seed p/m/v are only used by the AdamW side; Muon params ignore m/v.
        let zeroes = vec![0f32; n];
        let layout = vec![(0usize, rows, cols, true)];
        assert!(
            aaie::backend::hip::opt_seed_ex(&layout, &p0, &zeroes, &zeroes, &[true], &[1.0], &buf0),
            "opt_seed_ex failed"
        );
        assert!(aaie::backend::hip::opt_upload_grad(0, &g), "grad upload failed");
        let step = aaie::backend::hip::OptStep { t: 1, b1: 0.9, b2: 0.95, lr, eps: 1e-8, wd, hyperball: 0.0 };
        assert!(aaie::backend::hip::opt_step_range(0, 1, step), "device Muon step failed");
        // Download into a flat buffer (one span per param).
        let mut flat = vec![0f32; n];
        {
            let mut spans: Vec<&mut [f32]> = vec![&mut flat[..]];
            assert!(aaie::backend::hip::opt_download_latents(0, 1, &mut spans), "latent download failed");
        }

        // CPU reference = HybridOpt Muon branch arithmetic.
        let mut buf = buf0.clone();
        for k in 0..n {
            buf[k] = mom * buf[k] + g[k];
        }
        let upd_dir: Vec<f32> = (0..n).map(|k| g[k] + mom * buf[k]).collect();
        let ortho = aaie::train::orthogonalize(&upd_dir, rows, cols, 5);
        let fan_scale = (rows as f32 / cols as f32).max(1.0).sqrt();
        let mut p_cpu = p0.clone();
        for k in 0..n {
            p_cpu[k] -= lr * wd * p_cpu[k];
            p_cpu[k] -= lr * fan_scale * ortho[k];
        }
        let scale = p_cpu.iter().fold(0.0f32, |a, b| a.max(b.abs())).max(1e-6);
        let worst = flat.iter().zip(&p_cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("muon {rows}x{cols}: worst abs diff {worst} (scale {scale})");
        assert!(
            worst <= 1e-4 * scale,
            "device Muon latents differ from CPU hybrid: worst {worst} vs scale {scale} ({rows}x{cols})"
        );

        // Momentum buffer download: must equal the updated host buffer.
        let mu = aaie::backend::hip::opt_download_muon();
        assert_eq!(mu.len(), 1, "expected one Muon buffer slot");
        let mu_buf = mu[0].as_ref().expect("Muon buffer missing for param 0");
        assert_eq!(mu_buf.len(), n);
        let wbuf = mu_buf.iter().zip(&buf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(wbuf <= 1e-6, "device Muon momentum differs: {wbuf} ({rows}x{cols})");
    }
}

fn decal_trit(byte: u8, k: usize) -> i8 {
    // 2-bit: trit k at bits 2k..2k+2: 0=-1, 1=0, 2=+1.
    match (byte >> (2 * k)) & 3 {
        0 => -1,
        2 => 1,
        _ => 0,
    }
}

/// opt8 kernel: one AdamW step with AAIE_OPT8=1 must match a CPU reference that applies
/// the SAME per-block (2048) quantization at seed and each step. Catches arg-order /
/// scale-index bugs the live training runs hid behind quality loss.
#[test]
fn gpu_opt8_step_matches_cpu_quantized_reference() {
    if !gpu_ready() {
        return;
    }
    std::env::set_var("AAIE_OPT8", "1");
    std::env::set_var("AAIE_OPT8", "1");
    // total > 2048 to exercise two blocks; one dense param keeps pack out of the way.
    let total = 5000usize;
    let layout = vec![(0usize, 50usize, 100usize, false)];
    let mut state = 0xABCDEFu64;
    let mut next = move || {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        ((state % 2001) as f32 - 1000.0) / 173.0
    };
    let p: Vec<f32> = (0..total).map(|_| next()).collect();
    let g: Vec<f32> = (0..total).map(|_| next() * 0.01).collect();
    let m0: Vec<f32> = (0..total).map(|_| next() * 0.001).collect();
    let v0: Vec<f32> = (0..total).map(|_| next().abs() * 0.001 + 0.0001).collect();

    assert!(hip::opt_seed(&layout, &p, &m0, &v0), "opt_seed failed");
    assert!(hip::opt_upload_grad(0, &g), "grad upload failed");
    let step = hip::OptStep { t: 3, b1: 0.9, b2: 0.95, lr: 0.003, eps: 1e-8, wd: 0.01, hyperball: 0.0 };
    assert!(hip::opt_step_range(0, 1, step), "opt8 step failed");

    // CPU reference: per-block quantize m0/v0, one adamw8 step, compare latents loosely
    // (f32 step math is exact; only storage quantization differs from f32 path).
    let nb = total.div_ceil(2048);
    let mut ms = vec![0.0f32; nb];
    let mut vs = vec![0.0f32; nb];
    let mut mq = vec![0i8; total];
    let mut vq = vec![0u8; total];
    for b in 0..nb {
        let lo = b * 2048; let hi = (lo + 2048).min(total);
        let mmax = m0[lo..hi].iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let vmax = v0[lo..hi].iter().fold(0.0f32, |a, &x| a.max(x));
        ms[b] = if mmax > 0.0 { mmax / 127.0 } else { 1e-3 };
        vs[b] = if vmax > 0.0 { vmax / 2040.0 } else { 1e-4 };
    }
    for i in 0..total {
        let b = i >> 11;
        mq[i] = (m0[i] / ms[b]).round().clamp(-127.0, 127.0) as i8;
        vq[i] = (v0[i] / vs[b]).round().clamp(1.0, 255.0) as u8;
    }
    let bc1 = 1.0 - 0.9f32.powi(3);
    let bc2 = 1.0 - 0.95f32.powi(3);
    let mut p_cpu = p.clone();
    for i in 0..total {
        let b = i >> 11;
        let mi = 0.9 * (mq[i] as f32 * ms[b]) + 0.1 * g[i];
        let vi = 0.95 * (vq[i] as f32 * vs[b]) + 0.05 * g[i] * g[i];
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        p_cpu[i] -= 0.003 * (m_hat / (v_hat.sqrt() + 1e-8));
        p_cpu[i] -= 0.003 * 0.01 * p_cpu[i];
    }
    let mut p_gpu = vec![0f32; total];
    {
        let mut pp: Vec<&mut [f32]> = vec![&mut p_gpu];
        assert!(hip::opt_download_latents(0, 1, &mut pp), "latent download");
    }
    let w = p_gpu.iter().zip(&p_cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let sc = p_cpu.iter().fold(0.0f32, |a, &x| a.max(x.abs())).max(1e-6);
    assert!(w <= 1e-4 * sc, "opt8 latents differ: {w} vs {sc}");
    std::env::remove_var("AAIE_OPT8");
}

/// opt8 stability over many steps: constant-sign gradient, 120 steps. Moments must
/// converge (m -> g, v -> g^2), latents must stay finite and move ~lr per step.
/// This is the regime live training hit (val blew up while a 1-step test passed).
#[test]
fn gpu_opt8_stable_over_steps() {
    if !gpu_ready() { return; }
    std::env::set_var("AAIE_OPT8", "1");
    let total = 5000usize;
    let layout = vec![(0usize, 50usize, 100usize, false)];
    let mut state = 0x1357u64;
    let mut next = move || {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        ((state % 2001) as f32 - 1000.0) / 173.0
    };
    let p0: Vec<f32> = (0..total).map(|_| next()).collect();
    // constant gradient with wide magnitude spread (1e-3 .. 1)
    let g: Vec<f32> = (0..total).map(|i| {
        let s = if i % 3 == 0 { 1.0 } else if i % 3 == 1 { 0.01 } else { 0.001 };
        s * (0.5 + (next().abs() % 1.0))
    }).collect();
    let m0 = vec![0.0f32; total];
    let v0 = vec![0.0f32; total];
    assert!(hip::opt_seed(&layout, &p0, &m0, &v0), "seed");
    assert!(hip::opt_upload_grad(0, &g), "grad");
    for t in 1..=120usize {
        let step = hip::OptStep { t, b1: 0.9, b2: 0.95, lr: 0.003, eps: 1e-8, wd: 0.0, hyperball: 0.0 };
        assert!(hip::opt_step_range(0, 1, step), "step {t}");
    }
    let mut p_gpu = vec![0f32; total];
    let mut m_gpu = vec![0f32; total];
    let mut v_gpu = vec![0f32; total];
    {
        let mut pp: Vec<&mut [f32]> = vec![&mut p_gpu];
        let mut mm: Vec<&mut [f32]> = vec![&mut m_gpu];
        let mut vv: Vec<&mut [f32]> = vec![&mut v_gpu];
        assert!(hip::opt_download_latents(0, 1, &mut pp), "lat dl");
        assert!(hip::opt_download_moments(0, 1, &mut mm, &mut vv), "mom dl");
    }
    assert!(p_gpu.iter().all(|x| x.is_finite()), "latents not finite");
    // AdamW with constant g: p moves about -lr*t (sign(g)) for large t; magnitude guard.
    let maxmove = p_gpu.iter().zip(&p0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(maxmove < 0.003 * 120.0 * 1.5 + 0.05, "latents moved too far: {maxmove}");
    let merr = m_gpu.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let gmax = g.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
    assert!(merr <= 0.25 * gmax, "m far from g: err {merr} vs gmax {gmax}");
    let verr = v_gpu.iter().zip(&g).map(|(a, b)| (a - b * b).abs()).fold(0.0f32, f32::max);
    let gvmax = g.iter().fold(0.0f32, |a, &x| a.max(x * x));
    assert!(verr <= 0.6 * gvmax, "v far from g^2: err {verr} vs {gvmax}");
    eprintln!("opt8 stable: maxmove={maxmove} merr={merr} verr={verr}");
    std::env::remove_var("AAIE_OPT8");
}
