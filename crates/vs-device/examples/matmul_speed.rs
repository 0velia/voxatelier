//! How fast the GPU multiplies matrices in each data type.
use candle_core::{DType, Tensor};
fn main() -> candle_core::Result<()> {
    let d = vs_device::try_pick()?.device;
    for (what, a, b) in [("feed-forward", vec![2usize, 1500, 1536], vec![2usize, 1536, 8960]), ("attention", vec![2, 12, 1500, 128], vec![2, 12, 128, 1500])] {
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let x = Tensor::randn(0f32, 1.0, a.as_slice(), &d)?.to_dtype(dt)?;
            let y = Tensor::randn(0f32, 1.0, b.as_slice(), &d)?.to_dtype(dt)?;
            let mut t = std::time::Instant::now();
            for i in 0..12 {
                if i == 2 {
                    d.synchronize()?;
                    t = std::time::Instant::now();
                }
                let _ = x.matmul(&y)?;
            }
            d.synchronize()?;
            let ops = 2.0 * a.iter().product::<usize>() as f64 * *b.last().unwrap() as f64 * 10.0;
            println!("{what} {dt:?}: {:.2} trillion operations a second", ops / t.elapsed().as_secs_f64() / 1e12);
        }
    }
    Ok(())
}
