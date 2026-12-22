//! Where the time of one DiT step goes on this GPU: each piece on its real shape.
use candle_core::{DType, Module, Result, Tensor, D};
use std::time::Instant;

fn main() -> Result<()> {
    let _pool = vs_device::Pool::new();
    let d = vs_device::try_pick()?.device;
    let (b, s, w, h, f, l) = (2usize, 1500usize, 1536usize, 12usize, 8960usize, 512usize);
    let r = |sh: &[usize], dt: DType| Tensor::randn(0f32, 1.0, sh, &d)?.to_dtype(dt);
    let time = |name: &str, times: usize, g: &dyn Fn() -> Result<Tensor>| -> Result<()> {
        g()?;
        g()?;
        d.synchronize()?;
        let t = Instant::now();
        for _ in 0..12 {
            let _p = vs_device::Pool::new();
            let _ = g()?;
        }
        d.synchronize()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / 12.0;
        println!("{name:34} {ms:7.2} ms x{times} = {:6.0} ms a step", ms * times as f64 * 30.0);
        Ok(())
    };
    let bf = DType::BF16;
    let x = r(&[b, s, w], DType::F32)?;
    let xb = x.to_dtype(bf)?;
    let lin = candle_nn::Linear::new(r(&[w, w], bf)?, Some(r(&[w], bf)?));
    let up = candle_nn::Linear::new(r(&[f, w], bf)?, Some(r(&[f], bf)?));
    let down = candle_nn::Linear::new(r(&[w, f], bf)?, Some(r(&[w], bf)?));
    let wide = r(&[b, s, f], DType::F32)?;
    let wideb = wide.to_dtype(bf)?;
    let ctx = r(&[b, l, w], bf)?;
    time("linear 1536 (q,k,v,o,q,o)", 6, &|| lin.forward(&xb))?;
    time("linear on the prompt (k,v)", 2, &|| lin.forward(&ctx))?;
    time("feed-forward up", 1, &|| up.forward(&xb))?;
    time("feed-forward down", 1, &|| down.forward(&wideb))?;
    time("gelu, wide", 1, &|| wide.gelu())?;
    time("wide f32 -> bf16", 1, &|| wide.to_dtype(bf))?;
    time("wide bf16 -> f32", 1, &|| wideb.to_dtype(DType::F32))?;
    time("narrow f32 -> bf16", 13, &|| x.to_dtype(bf))?;
    time("narrow bf16 -> f32", 13, &|| xb.to_dtype(DType::F32))?;
    time("layer norm by hand", 3, &|| {
        let m = x.mean_keepdim(D::Minus1)?;
        let c = x.broadcast_sub(&m)?;
        let v = c.sqr()?.mean_keepdim(D::Minus1)?;
        c.broadcast_div(&(v + 1e-6)?.sqrt()?)
    })?;
    let g = r(&[b, 1, w], DType::F32)?;
    time("scale, shift, gate", 3, &|| x.broadcast_mul(&g)?.broadcast_add(&g))?;
    time("split heads", 6, &|| xb.reshape((b, s, h, 128))?.transpose(1, 2)?.contiguous())?;
    let q = r(&[b, h, s, 128], bf)?;
    let k = r(&[b, h, l, 128], bf)?;
    let sb = r(&[b, h, s, s], bf)?;
    let sf = sb.to_dtype(DType::F32)?;
    time("self: q x k", 1, &|| q.matmul(&q.t()?))?;
    time("self: scores bf16 -> f32", 1, &|| sb.to_dtype(DType::F32))?;
    time("self: scale", 1, &|| &sf * 0.1)?;
    time("self: softmax", 1, &|| candle_nn::ops::softmax_last_dim(&sf))?;
    time("self: probs f32 -> bf16", 1, &|| sf.to_dtype(bf))?;
    time("self: probs x v", 1, &|| sb.matmul(&q))?;
    time("cross: whole attention", 1, &|| {
        let p = candle_nn::ops::softmax_last_dim(&(q.matmul(&k.t()?)?.to_dtype(DType::F32)? * 0.1)?)?;
        p.to_dtype(bf)?.matmul(&k)
    })?;
    println!("-- faster candidates");
    let (one, zero) = (Tensor::ones(w, DType::F32, &d)?, Tensor::zeros(w, DType::F32, &d)?);
    time("layer norm kernel", 3, &|| candle_nn::ops::layer_norm(&x, &one, &zero, 1e-6))?;
    time("rms norm kernel", 3, &|| candle_nn::ops::rms_norm(&x, &one, 1e-6))?;
    time("rms norm by hand", 3, &|| {
        let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
        x.broadcast_div(&(ms + 1e-6)?.sqrt()?)?.broadcast_mul(&one)
    })?;
    let flat = xb.reshape((b * s, w))?;
    let flatw = wideb.reshape((b * s, f))?;
    let (wn, wu, wd) = (r(&[w, w], bf)?, r(&[f, w], bf)?, r(&[w, f], bf)?);
    time("narrow, no bias", 6, &|| flat.matmul(&wn.t()?))?;
    time("up, no bias", 1, &|| flat.matmul(&wu.t()?))?;
    time("down, no bias", 1, &|| flatw.matmul(&wd.t()?))?;
    let ones = Tensor::ones((b * s, 1), bf, &d)?;
    let (wn1, wu1) = (r(&[w, w + 1], bf)?, r(&[f, w + 1], bf)?);
    time("narrow, bias as a column", 6, &|| Tensor::cat(&[&flat, &ones], 1)?.matmul(&wn1.t()?))?;
    time("up, bias as a column", 1, &|| Tensor::cat(&[&flat, &ones], 1)?.matmul(&wu1.t()?))?;
    let xh = r(&[b, h, s, 128], DType::F32)?;
    let ang = r(&[s, 64], DType::F32)?;
    time("rope", 2, &|| candle_nn::rotary_emb::rope_i(&xh, &ang, &ang))?;
    time("split heads f32", 2, &|| x.reshape((b, s, h, 128))?.transpose(1, 2)?.contiguous())?;
    time("fused self-attention bf16", 1, &|| candle_nn::ops::sdpa(&q, &q, &q, None, false, 0.088, 1.0))?;
    time("fused self-attention f32", 1, &|| candle_nn::ops::sdpa(&xh, &xh, &xh, None, false, 0.088, 1.0))?;
    time("fused cross-attention bf16", 1, &|| candle_nn::ops::sdpa(&q, &k, &k, None, false, 0.088, 1.0))?;
    time("gelu, wide, bf16", 1, &|| wideb.gelu())?;
    time("merge heads", 2, &|| q.transpose(1, 2)?.reshape((b, s, w)))?;
    time("merge heads by column copies", 2, &|| {
        let one = |i: usize| -> Result<Tensor> {
            let y = q.get(i)?;
            Tensor::cat(&(0..h).map(|j| y.get(j)).collect::<Result<Vec<_>>>()?, 1)
        };
        Tensor::stack(&(0..b).map(one).collect::<Result<Vec<_>>>()?, 0)
    })?;
    time("gate as f32", 2, &|| x.broadcast_mul(&g))?;
    time("plain add", 3, &|| &x + &x)?;
    Ok(())
}
