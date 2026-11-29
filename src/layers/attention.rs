use candle_core:: {Tensor, D, Result};
use crate::layers::softmax:: softmax;

pub struct Attention {
    k_weights: Tensor,
    q_weights: Tensor,
    v_weights: Tensor

}

impl Attention {
    pub fn new(k_weights: Tensor, q_weights: Tensor, v_weights: Tensor) -> Self {
        Self {
            k_weights,
            q_weights,
            v_weights
        }
    }

    pub fn forward(&self, token_embeddings: Tensor) -> Result<Tensor>{
        let query = token_embeddings.broadcast_matmul(&self.q_weights)?;
        let key = token_embeddings.broadcast_matmul(&self.k_weights)?;
        let value = token_embeddings.broadcast_matmul(&self.v_weights)?;
        let dim = query.dim(D::Minus1)?;

        let scores = query.broadcast_matmul(&key.t()?)?;
        let scaled_scores = (scores / (dim as f64).sqrt())?;
        let attention_weights = softmax(&scaled_scores)?;

        attention_weights.broadcast_matmul(&value)
        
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

        let attention = Attention::new(
            k_weights.clone(),
            q_weights.clone(),
            v_weights.clone(),
        );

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

        Ok(())
        }
    

    fn create_attention() -> Result<Attention> {
        let weights = Tensor::eye(2, DType::F32, &Device::Cpu)?;

        Ok(Attention::new(
                    weights.clone(),
                    weights.clone(),
                    weights
                )
            )
    }

    #[test]
    fn test_single_token() -> Result<()> {
        let attention = create_attention();

        let input = Tensor::new(
            &[[1.0f32, 2.0]],
            &Device::Cpu,
        )?;

        let output = attention?.forward(input)?;

        assert_eq!(output.clone().dims(), &[1, 2]);
        assert_eq!(output.to_vec2::<f32>()?, vec![vec![1.0, 2.0]]);

        Ok(())

    }


}