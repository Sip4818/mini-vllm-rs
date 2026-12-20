use candle_core:: {Tensor, D, Result};

// RoPE has no learnable parameters, so it is implemented as a
// stateless function for simplicity.
//
// Currently, the frequencies and their sine and cosine values
// are computed on every forward pass.
//
// TODO: Refactor into a RotaryEmbedding struct with precomputed
// sine and cosine caches to avoid redundant computations during
// autoregressive generation, particularly when using KV caching.


pub fn rope(input: &Tensor, base: f64, position_offset: usize) -> Result<Tensor> {

    let head_dim = input.dim(D::Minus1)?;

    if head_dim % 2 != 0 {
        candle_core::bail!("Head dimension must be even");
    }
    
    let freq = (Tensor::arange_step(0f32, head_dim as f32, 2f32, input.device())? / head_dim as f64)?
                            .neg()?;
    let theta = (freq * base.ln())?.exp()?;

    let (b, h, s, d) = input.dims4()?;

    let paired_input = input.reshape((b, h, s, d / 2, 2))?;

    let positions = Tensor::arange_step(position_offset as f32, (position_offset + s) as f32, 1f32, input.device())?;

    let angles = positions.unsqueeze(1)?.matmul(&theta.unsqueeze(0)?)?;

    let cos = angles.cos()?.to_dtype(input.dtype())?;
    let sin = angles.sin()?.to_dtype(input.dtype())?;

    let even = paired_input.narrow(D::Minus1, 0, 1)?
                .squeeze(D::Minus1)?;
    let odd = paired_input.narrow(D::Minus1, 1, 1)?
                .squeeze(D::Minus1)?;
    
    let rotated_even = (even.broadcast_mul(&cos)? - odd.broadcast_mul(&sin)?)?;
    let rotated_odd = (even.broadcast_mul(&sin)? + odd.broadcast_mul(&cos)?)?;

    let rotated = Tensor::stack(&[&rotated_even, &rotated_odd], D::Minus1)?;

    rotated.reshape((b, h, s, d))
}