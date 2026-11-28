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


