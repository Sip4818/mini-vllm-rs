use candle_core:: {Tensor, Device};

// RoPE has no learnable parameters, so it is implemented as a
// stateless function for simplicity.
//
// Currently, the frequencies and their sine and cosine values
// are computed on every forward pass.
//
// TODO: Refactor into a RotaryEmbedding struct with precomputed
// sine and cosine caches to avoid redundant computations during
// autoregressive generation, particularly when using KV caching.


pub fn rope(input: &Tensor, base: f64, position_offset: usize) {

    let head_dim = input.dim(D::Minus1)?;
    
    let freq = Tensor::arange(0f32, head_dim as f32, 2f32, &Device::Cpu)?
                            .divf(head_dim as f32)?
                            .neg()?;
    let theta = (freq * base.ln())?.exp()?;

    let (b, h, s, d) = input.dims4()?;

    let paired_input = input.reshape((b, h, s, d / 2, 2))?;

    







}