use candle_core:: {Tensor, D, Result, Device, DType};
use crate::layers::softmax:: softmax;

pub struct Attention {
    k_weights: Tensor,
    q_weights: Tensor,
    v_weights: Tensor,
    o_weights: Tensor,
    hidden_dim: usize,
    num_heads: usize,
    head_dim: usize,
    num_kv_heads: usize,
    num_groups: usize
}

impl Attention {
    pub fn new(k_weights: Tensor, q_weights: Tensor, v_weights: Tensor, o_weights: Tensor, hidden_dim: usize, num_heads: usize, num_kv_heads: usize) -> Result<Self> {

        if num_heads == 0 || hidden_dim == 0 || hidden_dim % num_heads != 0 {
            candle_core::bail!(
                "Invalid attention dimensions: hidden_dim={}, num_heads={}",
                hidden_dim,
                num_heads
            );
        }
        if q_weights.dims() != [hidden_dim, hidden_dim]
            || k_weights.dims() != [hidden_dim, num_kv_heads * hidden_dim / num_heads]
            || v_weights.dims() != [hidden_dim, num_kv_heads * hidden_dim / num_heads]
        {
            candle_core::bail!(
                "Projection weights should have dim [{}, {}]",
                hidden_dim,
                hidden_dim
            );
        }

        let head_dim = hidden_dim / num_heads;

        // TODO: Write test for the below condition
        if num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            candle_core::bail!(
                "invalid attention dimensions: num_heads={}, num_kv_heads={} ",
                num_heads,
                num_kv_heads
            );
        }


        let num_groups = num_heads / num_kv_heads;
        let kv_dim = num_kv_heads * head_dim;

        // TODO: Write test for the below condition
        if q_weights.dims() != [hidden_dim, hidden_dim]
            || k_weights.dims() != [hidden_dim, kv_dim]
            || v_weights.dims() != [hidden_dim, kv_dim]
            || o_weights.dims() != [hidden_dim, hidden_dim] {
            candle_core::bail!(
                "Invalid weight dimensions: Q={:?}, K={:?}, V={:?}, O={:?}",
                q_weights.dims(),
                k_weights.dims(),
                v_weights.dims(),
                o_weights.dims()
            );
        }


        Ok(Self {
            k_weights,
            q_weights,
            v_weights,
            o_weights,
            hidden_dim,
            num_heads,
            head_dim,
            num_kv_heads,
            num_groups

        })
    }

    pub fn causal_masking(&self, scores: Tensor) -> Result<Tensor> {
        let neg_inf = Tensor::full(f32::NEG_INFINITY, scores.shape(), &Device::Cpu)?;
        Tensor::tril2(scores.dim(D::Minus1)?, DType::I32, &Device::Cpu)?
                        .broadcast_as(scores.shape())?
                        .where_cond(&scores, &neg_inf)
    }

    pub fn forward(&self, token_embeddings: Tensor) -> Result<Tensor>{
        let batch = token_embeddings.dim(0)?;

        let seq_len = token_embeddings.dim(1)?;

        let query = token_embeddings.broadcast_matmul(&self.q_weights)?
                .reshape((batch, seq_len, self.num_heads, self.head_dim))?
                .permute((0, 2, 1, 3))?
                .contiguous()?;
        

        // GQA: Multiple query heads share a single key-value head.
        // Each KV head serves (num_heads / num_kv_heads) consecutive query heads.
        //
        // Approach 1: Repeat KV heads
        // Expand K and V to match the number of query heads.
        // Example: 8 query heads, 2 KV heads
        // [K0, K1] -> [K0, K0, K0, K0, K1, K1, K1, K1]
        // This allows us to reuse the existing MHA computation,
        // but introduces additional memory overhead due to duplication.
        //
        // Approach 2: Reshape and broadcast
        // Introduce an additional group dimension instead of explicitly
        // repeating the KV heads.
        //
        // Q:   [B, num_kv_heads, num_groups, S, Dh]
        // K^T: [B, num_kv_heads, 1, Dh, S]
        // V:   [B, num_kv_heads, 1, S, Dh]
        //
        // Broadcast across the group dimension during matrix multiplication.
        // This avoids explicit KV duplication, although the backend may
        // still materialise the broadcasted tensors.
        //
        // TODO: Implement approach 1 first for correctness and simplicity.
        // Investigate approach 2 during memory and performance optimisation.

        let key = token_embeddings.broadcast_matmul(&self.k_weights)?
                .reshape((batch, seq_len, self.num_kv_heads, self.head_dim))?
                .permute((0, 2, 1, 3))?
                .contiguous()?
                .unsqueeze(2)?
                .broadcast_as((batch, self.num_kv_heads, self.num_groups, seq_len, self.head_dim))?
                .reshape((batch, self.num_heads, seq_len, self.head_dim))?;

        let value = token_embeddings.broadcast_matmul(&self.v_weights)?
                .reshape((batch, seq_len, self.num_kv_heads, self.head_dim))?
                .permute((0, 2, 1, 3))?
                .contiguous()?
                .unsqueeze(2)?
                .broadcast_as((batch, self.num_kv_heads, self.num_groups, seq_len, self.head_dim))?
                .reshape((batch, self.num_heads, seq_len, self.head_dim))?;


        let scores = query.broadcast_matmul(&key.t()?)?;
        let masked_scores = self.causal_masking(scores)?;
        let scaled_scores = (masked_scores / (self.head_dim as f64).sqrt())?;
        
        let attention_weights = softmax(&scaled_scores)?;

        attention_weights.broadcast_matmul(&value)?
            .permute((0, 2, 1, 3))?
            .reshape((batch, seq_len, self.hidden_dim))?
            .broadcast_matmul(&self.o_weights)
        
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use candle_core:: {Tensor, Device, Result, DType};
    #[test]
    fn test_attention_new() -> Result<()> {
        let device = Device::Cpu;

        let k_weights = Tensor::new(
            &[[1.0f32, 2.0], [3.0, 4.0]], &device
        )?;

        let q_weights = Tensor::new(
            &[[5.0f32, 6.0], [7.0, 8.0]], &device
        )?;

        let v_weights = Tensor::new(
            &[[9.0f32, 10.0], [11.0, 12.0]], &device
        )?;
        
        let o_weights = Tensor::new(
            &[[9.0f32, 10.0], [11.0, 12.0]], &device
        )?;


        let hidden_dim: usize= 2;
        let num_heads: usize = 1;


        let attention = Attention::new(
            k_weights.clone(),
            q_weights.clone(),
            v_weights.clone(),
            o_weights.clone(),
            hidden_dim,
            num_heads,
            num_heads
        )?;
        


        assert_eq!(
            attention.k_weights.to_vec2::<f32>()?,
            k_weights.to_vec2::<f32>()?
        );

        assert_eq!(
            attention.q_weights.to_vec2::<f32>()?,
            q_weights.to_vec2::<f32>()?
        );

        assert_eq!(
            attention.v_weights.to_vec2::<f32>()?,
            v_weights.to_vec2::<f32>()?
        );
        
        assert_eq!(
            attention.o_weights.to_vec2::<f32>()?,
            o_weights.to_vec2::<f32>()?
        );
        
        assert_eq!(
            attention.hidden_dim,
            hidden_dim
        );

        assert_eq!(
            attention.num_heads,
            num_heads
        );

        assert_eq!(
            attention.head_dim,
            2 as usize
        );

        assert_eq!(
            attention.num_kv_heads,
            num_heads
        );

        Ok(())
    }

    fn create_attention() -> Result<Attention> {
        let weights = Tensor::eye(2, DType::F32, &Device::Cpu)?;

        Ok(Attention::new(
                    weights.clone(),
                    weights.clone(),
                    weights.clone(),
                    weights,
                    2,
                    1,
                    1
                )?
            )
    }

    fn create_multihead_attention(num_heads: usize, hidden_dim: usize) -> Result<Attention> {
        let weights = Tensor::eye(hidden_dim, DType::F32, &Device::Cpu)?;

        Ok(Attention::new(
                    weights.clone(),
                    weights.clone(),
                    weights.clone(),
                    weights,
                    hidden_dim,
                    num_heads,
                    num_heads
                )?
            )
    }

    fn create_grouped_query_attention(num_heads: usize, hidden_dim: usize, num_kv_heads: usize) -> Result<Attention> {
        let q_weights = Tensor::eye(hidden_dim, DType::F32, &Device::Cpu)?;
        let head_dim = hidden_dim / num_heads;
        let num_groups = num_heads / num_kv_heads;
        let kv_dim = head_dim * num_kv_heads;
        let kv_weights = q_weights.narrow(1, 0, kv_dim)?;

        Ok(Attention::new(
            kv_weights.clone(),
            q_weights.clone(),
            kv_weights,
            q_weights,
            hidden_dim,
            num_heads,
            num_kv_heads
            )?
        )

    }



    #[test]
    fn test_invalid_attention_dims() -> Result<()> {
        let result = create_multihead_attention(3, 5);
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn test_invalid_weight_dim() -> Result<()> {
        let weights = Tensor::eye(2, DType::F32, &Device::Cpu)?;

        let result = Attention::new(
            weights.clone(),
            weights.clone(),
            weights.clone(),
            weights,
            4,
            2,
            2
        );

        assert!(result.is_err());

        Ok(())
    }


    #[test]
    fn test_single_token() -> Result<()> {
        let attention = create_attention();

        let input = Tensor::new(
            &[[[1.0f32, 2.0]]],
            &Device::Cpu,
        )?;

        let output = attention?.forward(input)?;

        assert_eq!(output.dims(), &[1, 1, 2]);
        assert_eq!(output.to_vec3::<f32>()?, vec![vec![vec![1.0, 2.0]]]);

        Ok(())
    }

    #[test]
    fn test_multiple_tokens() -> Result<()> {
        let attention = create_attention()?;

        let input = Tensor::new(
            &[[[1.0f32, 0.0],
            [0.0, 1.0]]],
            &Device::Cpu,
        )?;

        let output = attention.forward(input)?;

        let expected = [[
            [1.0f32, 0.0],
            [0.3302385, 0.6697615],
        ]];

        let actual = output.to_vec3::<f32>()?;

        assert_eq!(output.dims(), &[1, 2, 2]);

        for (actual_row, expected_row) in actual[0].iter().zip(expected[0].iter()) {
            for (a, e) in actual_row.iter().zip(expected_row.iter()) {
                assert!((a - e).abs() < 1e-5);
            }
        }

        Ok(())
    }

    #[test]
    fn test_batched_attention() -> Result<()> {
        let attention = create_attention()?;

        let input = Tensor::new(
            &[
                [[1.0f32, 0.0],
                [0.0, 1.0],
                [1.0, 1.0]],

                [[2.0, 0.0],
                [0.0, 2.0],
                [2.0, 2.0]],
            ],
            &Device::Cpu,
        )?;

        let output = attention.forward(input)?;

        assert_eq!(output.dims(), &[2, 3, 2]);

        Ok(())
    }
    #[test]
    fn test_batch_independence() -> Result<()> {
        let attention = create_attention()?;

        let seq1 = Tensor::new(
            &[[[1.0f32, 0.0],
            [0.0, 1.0]]],
            &Device::Cpu,
        )?;

        let seq2 = Tensor::new(
            &[[[2.0f32, 3.0],
            [4.0, 5.0]]],
            &Device::Cpu,
        )?;

        let batch = Tensor::cat(&[&seq1, &seq2], 0)?;

        let out1 = attention.forward(seq1)?;
        let out2 = attention.forward(seq2)?;
        let batch_out = attention.forward(batch)?;

        let expected = Tensor::cat(&[&out1, &out2], 0)?;

        let actual = batch_out.flatten_all()?.to_vec1::<f32>()?;
        let expected = expected.flatten_all()?.to_vec1::<f32>()?;

        assert_eq!(batch_out.dims(), &[2, 2, 2]);

        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-5);
        }

        Ok(())
    }
    #[test]
    fn test_numerical_stability() -> Result<()> {
        let attention = create_attention()?;

        let input = Tensor::new(
            &[[[1000.0f32, 2000.0],
            [3000.0, 4000.0]]],
            &Device::Cpu,
        )?;

        let output = attention.forward(input)?;

        let actual = output.flatten_all()?.to_vec1::<f32>()?;

        for value in actual {
            assert!(value.is_finite());
        }

        Ok(())
    }

    #[test]
    fn test_causal_masking() -> Result<()> {
        let attention = create_attention()?;
        let scores = Tensor::new(
            &[
                [[1.0f32, 4.0, 3.0],
                [2.0, 1.0, 5.0],
                [1.0, 1.0, 6.0]],

                [[2.0, 5.0, 8.0],
                [7.0, 2.0, 9.0],
                [2.0, 2.0, 3.0]],
            ],
            &Device::Cpu,
        )?;

        let expected = Tensor::new(
            &[
                [[1.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY],
                [2.0, 1.0, f32::NEG_INFINITY],
                [1.0, 1.0, 6.0]],

                [[2.0, f32::NEG_INFINITY, f32::NEG_INFINITY],
                [7.0, 2.0, f32::NEG_INFINITY],
                [2.0, 2.0, 3.0]],
            ],
            &Device::Cpu,
        )?;
        
        let actual = attention.causal_masking(scores)?;

        let actual = actual.flatten_all()?.to_vec1::<f32>()?;
        let expected = expected.flatten_all()?.to_vec1::<f32>()?;


        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_eq!(a,e);
        }
        Ok(())
    }


    #[test]
    fn test_multihead_output() -> Result<()> {
        let attention = create_multihead_attention(2, 4)?;


      let input = Tensor::new(
            &[[[1.0f32, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 2.0]]],
            &Device::Cpu,
        )?;

        let expected = Tensor::new(
            &[[[1.0f32, 0.0, 0.0, 1.0],
            [0.3302385, 0.6697615, 0.0, 1.8044297]]],
            &Device::Cpu,
        )?;


        let output = attention.forward(input)?;

        assert_eq!(output.dims(), expected.dims());

        for (e_row, o_row) in expected.to_vec3::<f32>()?[0].iter().zip(output.to_vec3::<f32>()?[0].iter()) {
            for (e, o) in e_row.iter().zip(o_row.iter()) {
                assert!((o - e).abs() < 1e-5);
            }
        }

        Ok(())


    }

    #[test]
    fn test_multihead_batch_independence() -> Result<()> {
        let attention = create_multihead_attention(2, 2)?;

        let seq1 = Tensor::new(
            &[[[1.0f32, 0.0],
            [0.0, 1.0]]],
            &Device::Cpu,
        )?;

        let seq2 = Tensor::new(
            &[[[2.0f32, 3.0],
            [4.0, 5.0]]],
            &Device::Cpu,
        )?;

        let batch = Tensor::cat(&[&seq1, &seq2], 0)?;

        let out1 = attention.forward(seq1)?;
        let out2 = attention.forward(seq2)?;
        let batch_out = attention.forward(batch)?;

        let expected = Tensor::cat(&[&out1, &out2], 0)?;

        let actual = batch_out.flatten_all()?.to_vec1::<f32>()?;
        let expected = expected.flatten_all()?.to_vec1::<f32>()?;

        assert_eq!(batch_out.dims(), &[2, 2, 2]);

        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-5);
        }

        Ok(())
    }


    #[test]
    fn test_grouped_query_attention_output() -> Result<()> {
        let attention = create_grouped_query_attention(4, 8, 2)?;


        let input = Tensor::new(
            &[[[1.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0]]],
            &Device::Cpu,
        )?;

        let expected = Tensor::new(
            &[[[1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            [0.3302385, 0.6697615,
                0.1955703, 0.8044297,
                0.0, 1.6697615,
                0.0, 1.8044297]]],
            &Device::Cpu,
        )?;


        let output = attention.forward(input)?;

        assert_eq!(output.dims(), expected.dims());

        for (e_row, o_row) in expected.to_vec3::<f32>()?[0].iter().zip(output.to_vec3::<f32>()?[0].iter()) {
            for (e, o) in e_row.iter().zip(o_row.iter()) {
                assert!((o - e).abs() < 1e-5);
            }
        }

        Ok(())
        // TODO: GQA batch independence
        // TODO: Invalid KV head configuration
        // TODO: MQA numerical correctness


    }

    
}