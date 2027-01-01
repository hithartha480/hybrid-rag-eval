# Transformer Decoder Architecture Details

Modern decoder-only large language models follow a pre-norm residual architecture built from stacked transformer blocks. Each block applies RMSNorm (Root Mean Square Layer Normalization), causal multi-head or grouped-query self-attention, a residual addition, a second RMSNorm, a gated feed-forward network (commonly SwiGLU), and a final residual addition.

RMSNorm drops the mean-centering step of standard LayerNorm and normalizes activations solely by their root-mean-square magnitude multiplied by a learned scale vector gamma. Skipping the mean subtraction reduces global reduction overhead while preserving training stability. Fusing RMSNorm with the preceding residual addition in a single Triton or CUDA kernel eliminates one extra HBM read-write pass per layer, which matters noticeably for memory-bound decode.

Positional information is injected into queries and keys using Rotary Position Embeddings (RoPE). Rather than adding fixed sinusoidal vectors to token embeddings, RoPE rotates pairs of query and key dimensions by an angle proportional to the token's sequence position. The dot product between a rotated query at position m and a rotated key at position n depends only on their relative offset (m - n), giving strong length extrapolation properties.

Grouped-Query Attention (GQA) reduces KV-cache size by sharing key and value heads across multiple query heads. For example, a model with 14 query heads and 2 KV heads shrinks its KV cache by 7x relative to standard multi-head attention while retaining most of the quality. Multi-Query Attention (MQA) is the extreme case where all query heads share a single KV head.

SwiGLU replaces the standard two-matrix ReLU MLP with three projections: gate, up, and down. The hidden state computes (SiLU(x W_gate) * (x W_up)) W_down, improving expressiveness per parameter at the cost of a slightly larger parameter count per hidden dimension.
