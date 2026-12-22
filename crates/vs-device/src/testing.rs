//! Reproducible random weights and a comparison, for the tests that run small
//! models on Metal and the CPU.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::VarBuilder;

/// Normal values that depend only on `name` and `n`.
pub fn normal(name: &str, n: usize) -> Vec<f32> {
    let mut s = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let mut uniform = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n).map(|_| ((-2.0 * (1.0 - uniform()).ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()) as f32).collect()
}

/// Normal values of this shape on the CPU.
pub fn tensor(name: &str, shape: &[usize]) -> Tensor {
    Tensor::from_vec(normal(name, shape.iter().product()), shape, &Device::Cpu).unwrap()
}

/// A random weight of a sensible size: matrices scaled by their input width,
/// vectors near 1 (norms), snake parameters positive.
pub fn weight(name: &str, shape: &[usize]) -> Tensor {
    let t = tensor(name, shape);
    if name.ends_with("alpha") {
        t.abs().unwrap().affine(0.3, 0.8).unwrap()
    } else if name.ends_with("bias") {
        (t * 0.05).unwrap()
    } else if shape.len() < 2 {
        t.affine(0.1, 1.0).unwrap()
    } else {
        let fan_in: usize = if name.contains("embed") { 1 } else { shape[1..].iter().product() };
        (t * (fan_in as f64).powf(-0.5)).unwrap()
    }
}

struct Random(HashMap<String, Vec<usize>>);

impl SimpleBackend for Random {
    fn get(&self, s: Shape, name: &str, _: candle_nn::Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        weight(name, s.dims()).to_dtype(dtype)?.to_device(dev)
    }
    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        match self.0.get(name) {
            Some(s) => weight(name, s).to_dtype(dtype)?.to_device(dev),
            None => candle_core::bail!("no shape given for {name}"),
        }
    }
    fn contains_tensor(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
}

/// Weights for any model. `shapes` lists those the model reads without saying
/// which shape it expects.
pub fn weights(shapes: &[(String, Vec<usize>)], dtype: DType, dev: &Device) -> VarBuilder<'static> {
    VarBuilder::from_backend(Box::new(Random(shapes.iter().cloned().collect())), dtype, dev.clone())
}

/// Largest difference divided by the largest wanted value; infinite if a value is not finite.
pub fn rel_diff(got: &Tensor, want: &Tensor) -> f32 {
    assert_eq!(got.dims(), want.dims());
    let v = |t: &Tensor| t.to_device(&Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let (g, w) = (v(got), v(want));
    let top = w.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
    g.iter().zip(&w).fold(0f32, |m, (a, b)| if a.is_finite() && b.is_finite() { m.max((a - b).abs()) } else { f32::INFINITY }) / top
}

/// Run `f` on the CPU (f32), then on the GPU in f32 and bf16, and compare each result.
pub fn compare(name: &str, tol: f32, tol_bf16: f32, f: impl Fn(&Device, DType) -> Vec<Tensor>) {
    let gpu = crate::try_pick().unwrap().device;
    assert!(!gpu.is_cpu(), "no GPU");
    let want = f(&Device::Cpu, DType::F32);
    for (dt, tol) in [(DType::F32, tol), (DType::BF16, tol_bf16)] {
        let got = f(&gpu, dt);
        assert_eq!(got.len(), want.len());
        let d: Vec<f32> = got.iter().zip(&want).map(|(g, w)| rel_diff(g, w)).collect();
        println!("{name} {dt:?}: {d:?}");
        assert!(d.iter().all(|&d| d < tol), "{name} {dt:?}: {d:?}");
    }
}
