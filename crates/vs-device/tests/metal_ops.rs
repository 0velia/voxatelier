//! Every operation the models use, on Metal against the CPU. No model files.
#![cfg(feature = "metal")]

use candle_core::{DType, Device, Result, Tensor, D};

fn gpu() -> Device {
    let d = vs_device::try_pick().unwrap().device;
    assert!(d.is_metal());
    d
}

fn cpu(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap()
}

/// Largest difference relative to the largest CPU value.
fn rel(got: &Tensor, want: &Tensor) -> f32 {
    let (g, w) = (cpu(got).flatten_all().unwrap(), cpu(want).flatten_all().unwrap());
    let (g, w): (Vec<f32>, Vec<f32>) = (g.to_vec1().unwrap(), w.to_vec1().unwrap());
    assert_eq!(g.len(), w.len());
    let top = w.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
    g.iter().zip(&w).fold(0f32, |m, (a, b)| if a.is_finite() { m.max((a - b).abs()) } else { f32::INFINITY }) / top
}

fn check(name: &str, dt: DType, tol: f32, xs: &[&Tensor], f: impl Fn(&[Tensor]) -> Result<Tensor>) {
    let g = gpu();
    let a: Vec<Tensor> = xs.iter().map(|x| x.to_dtype(dt).unwrap()).collect();
    let b: Vec<Tensor> = a.iter().map(|x| x.to_device(&g).unwrap()).collect();
    let want = f(&a).unwrap_or_else(|e| panic!("{name} {dt:?} on the CPU: {e}"));
    let got = f(&b).unwrap_or_else(|e| panic!("{name} {dt:?} on Metal: {e}"));
    assert_eq!(got.dims(), want.dims(), "{name}");
    let d = rel(&got, &want);
    println!("{name:28} {dt:?}: {d:.2e}");
    assert!(d < tol, "{name} {dt:?}: relative difference {d}");
}

fn rand(shape: &[usize]) -> Tensor {
    Tensor::randn(0f32, 1.0, shape, &Device::Cpu).unwrap()
}

const TYPES: [(DType, f32); 2] = [(DType::F32, 1e-4), (DType::BF16, 3e-2)];

#[test]
fn elementwise_and_reductions() {
    let (x, y) = (rand(&[2, 5, 64]), rand(&[1, 5, 1]));
    for (dt, tol) in TYPES {
        check("add/mul/sub broadcast", dt, tol, &[&x, &y], |t| t[0].broadcast_mul(&t[1])?.broadcast_add(&t[1])?.broadcast_sub(&t[1]));
        check("affine", dt, tol, &[&x], |t| (&t[0] * 0.37)? + 1.5);
        check("silu", dt, tol, &[&x], |t| candle_nn::ops::silu(&t[0]));
        check("gelu tanh", dt, tol, &[&x], |t| t[0].gelu());
        check("gelu erf", dt, tol, &[&x], |t| t[0].gelu_erf());
        check("elu", dt, tol, &[&x], |t| t[0].elu(1.0));
        check("tanh, round", dt, tol, &[&x], |t| (t[0].tanh()? * 9.0)?.round()? / 9.0);
        check("mean_keepdim", dt, tol, &[&x], |t| t[0].mean_keepdim(D::Minus1));
        check("sum over dim 0", dt, tol, &[&x], |t| t[0].sum(0));
        check("transposed silu", dt, tol, &[&x], |t| candle_nn::ops::silu(&t[0].transpose(1, 2)?));
    }
    // done in f32 in every model
    check("exp, log, sqrt, recip", DType::F32, 1e-4, &[&x], |t| ((t[0].sqr()? + 0.1)?.sqrt()?.recip()?.exp()? + 1.0)?.log());
}

#[test]
fn sine_of_large_arguments() {
    // snake activations take sin(alpha * x); fast-math sine must stay accurate
    let x = (rand(&[1, 8, 4096]) * 30.0).unwrap();
    check("sin^2 (snake)", DType::F32, 1e-4, &[&x], |t| t[0].sin()?.sqr());
    check("cos", DType::F32, 1e-4, &[&x], |t| t[0].cos());
}

#[test]
fn attention_pieces() {
    let (q, k) = (rand(&[2, 4, 33, 16]), rand(&[2, 4, 70, 16]));
    for (dt, tol) in TYPES {
        check("matmul k.t()", dt, tol, &[&q, &k], |t| t[0].matmul(&t[1].t()?));
        check("matmul, sliced query", dt, tol, &[&q, &k], |t| t[0].narrow(2, 7, 20)?.matmul(&t[1].t()?.contiguous()?));
        check("softmax", dt, tol, &[&k], |t| candle_nn::ops::softmax_last_dim(&t[0]));
        check("repeat heads", dt, tol, &[&k], |t| t[0].unsqueeze(2)?.expand((2, 4, 3, 70, 16))?.reshape((2, 12, 70, 16)));
        check("cat, narrow", dt, tol, &[&q, &k], |t| Tensor::cat(&[&t[0], &t[1]], 2)?.narrow(2, 20, 50));
        let ang = (Tensor::arange(0f32, 33.0 * 8.0, &Device::Cpu).unwrap().reshape((33, 8)).unwrap() * 0.05).unwrap();
        let (c, s) = (ang.cos().unwrap(), ang.sin().unwrap());
        check("rope", dt, tol, &[&q, &c, &s], |t| candle_nn::rotary_emb::rope(&t[0], &t[1], &t[2]));
        check("rope interleaved", dt, tol, &[&q, &c, &s], |t| candle_nn::rotary_emb::rope_i(&t[0], &t[1], &t[2]));
        let w = rand(&[16]);
        check("rms_norm", dt, tol, &[&q, &w], |t| candle_nn::Module::forward(&candle_nn::RmsNorm::new(t[1].clone(), 1e-6), &t[0]));
    }
}

/// Fast-math shaders may assume there are no infinities; causal and sliding
/// masks are made of them.
#[test]
fn infinite_masks() {
    let n = 200;
    let m: Vec<f32> = (0..n * n).map(|i| if i % n > i / n { f32::NEG_INFINITY } else { 0.0 }).collect();
    let m = Tensor::from_vec(m, (n, n), &Device::Cpu).unwrap();
    let s = (rand(&[1, 4, n, n]) * 5.0).unwrap();
    check("softmax with -inf mask", DType::F32, 1e-4, &[&s, &m], |t| candle_nn::ops::softmax_last_dim(&t[0].broadcast_add(&t[1])?));
    let g = gpu();
    let p = cpu(&candle_nn::ops::softmax_last_dim(&s.to_device(&g).unwrap().broadcast_add(&m.to_device(&g).unwrap()).unwrap()).unwrap());
    let leak = p.broadcast_mul(&m.ne(0f32).unwrap().to_dtype(DType::F32).unwrap()).unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
    assert_eq!(leak, 0.0, "attention leaks through the mask");
    let bias = Tensor::new(&[0f32, 0.0, f32::NEG_INFINITY, 0.0], &Device::Cpu).unwrap();
    let x = Tensor::new(&[[1f32, 2.0, 9.0, 0.5], [3.0, 1.0, 9.0, 0.0]], &Device::Cpu).unwrap();
    let y = x.to_device(&g).unwrap().broadcast_add(&bias.to_device(&g).unwrap()).unwrap();
    assert_eq!(y.max(D::Minus1).unwrap().to_vec1::<f32>().unwrap(), [2.0, 3.0]);
    assert_eq!(y.argmax(D::Minus1).unwrap().to_vec1::<u32>().unwrap(), [1, 0]);
}

#[test]
fn token_lookup() {
    let g = gpu();
    let emb = rand(&[40, 8]);
    let ids = Tensor::from_vec((0..12u32).collect(), (3, 4), &Device::Cpu).unwrap();
    let off = Tensor::new(&[[0u32], [10], [20]], &Device::Cpu).unwrap();
    let run = |e: &Tensor, d: &Device| {
        let i = ids.to_device(d).unwrap().broadcast_add(&off.to_device(d).unwrap()).unwrap();
        candle_nn::Module::forward(&candle_nn::Embedding::new(e.clone(), 8), &i).unwrap()
    };
    for dt in [DType::F32, DType::BF16] {
        let e = emb.to_dtype(dt).unwrap();
        assert_eq!(rel(&run(&e.to_device(&g).unwrap(), &g), &run(&e, &Device::Cpu)), 0.0);
    }
}

#[test]
fn convolutions() {
    let x = rand(&[1, 24, 211]);
    let w = rand(&[32, 24, 7]);
    let wt = rand(&[24, 12, 10]);
    let gw = rand(&[24, 6, 5]);
    for (dt, tol) in TYPES {
        for dil in [1, 3, 9] {
            check(&format!("conv1d dilation {dil}"), dt, tol, &[&x, &w], |t| t[0].conv1d(&t[1], 3 * dil, 1, dil, 1));
        }
        check("conv1d stride 2", dt, tol, &[&x, &w], |t| t[0].conv1d(&t[1], 0, 2, 1, 1));
        check("conv1d 4 groups", dt, tol, &[&x, &gw], |t| t[0].conv1d(&t[1], 2, 1, 1, 4));
        check("pad_with_zeros", dt, tol, &[&x], |t| t[0].pad_with_zeros(2, 6, 0));
        check("conv_transpose1d, no pad", dt, tol, &[&x, &wt], |t| t[0].conv_transpose1d(&t[1], 0, 0, 5, 1, 1));
        check("candle conv_transpose1d pad", dt, tol, &[&x, &wt], |t| t[0].conv_transpose1d(&t[1], 3, 1, 5, 1, 1));
        check("our conv_transpose1d", dt, tol, &[&x, &wt], |t| vs_device::conv_transpose1d(&t[0], &t[1], 3, 1, 5));
    }
}

/// Dropping a model must give its memory back at once, or switching models would
/// fill 16 GB; also while something else (a voice prompt) stays on the device.
#[test]
fn memory_is_freed_on_release() {
    let _pool = vs_device::Pool::new();
    let d = gpu();
    let m = d.as_metal_device().unwrap().metal_device().clone();
    let kept = Tensor::ones(16, DType::F32, &d).unwrap();
    let during;
    {
        let _pool = vs_device::Pool::new();
        let big: Vec<Tensor> = (0..8).map(|_| Tensor::ones((64, 1024, 1024), DType::F32, &d).unwrap()).collect();
        assert_eq!(big[0].sum_all().unwrap().to_scalar::<f32>().unwrap(), (64 * 1024 * 1024) as f32);
        during = m.current_allocated_size();
    }
    vs_device::release_memory();
    // the same without a pool of its own, as when a text encoder is freed mid-job
    let big = Tensor::ones((256, 1024, 1024), DType::F32, &d).unwrap();
    assert_eq!((&big + 1.0).unwrap().max_all().unwrap().to_scalar::<f32>().unwrap(), 2.0);
    drop(big);
    vs_device::release_memory();
    let after = m.current_allocated_size();
    println!("allocated MB: {} -> {}", during >> 20, after >> 20);
    assert!(during >= 2 << 30);
    assert!(after < 500 << 20, "still {} MB", after >> 20);
    assert_eq!(kept.sum_all().unwrap().to_scalar::<f32>().unwrap(), 16.0);
}
