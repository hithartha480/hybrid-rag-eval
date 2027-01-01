# Distributed Training and GPU Parallelism

Training models larger than a single GPU's HBM requires combining data, tensor, and pipeline parallelism. Distributed Data Parallel (DDP) replicates the entire model on every GPU, partitions each mini-batch across ranks, computes backward gradients locally, and synchronizes gradients with an All-Reduce collective before the optimizer step. DDP scales nearly linearly while the model fits in one GPU, because communication overlaps with backward computation using gradient buckets.

When optimizer states, gradients, and FP32 master weights exceed single-GPU memory, Fully Sharded Data Parallel (FSDP) and ZeRO apply memory sharding across data-parallel ranks. ZeRO-1 shards optimizer states, ZeRO-2 adds gradient sharding, and ZeRO-3 (full sharding in FSDP) shards model parameters as well. Parameters are All-Gathered right before each layer's forward or backward computation and freed immediately afterward, trading extra collective communication for dramatic memory savings.

Tensor Parallelism (TP) splits individual matrix multiplications inside a single layer across GPUs connected by high-bandwidth NVLink. In Megatron-style MLP sharding, the first linear layer splits columns across ranks and the second splits rows, requiring only one All-Reduce per transformer block forward pass. Because TP synchronizes multiple times per layer, it performs poorly over slow cross-node Ethernet and is normally kept within a single multi-GPU node.

Pipeline Parallelism (PP) places contiguous groups of layers on different GPUs or nodes and splits mini-batches into micro-batches to keep devices busy. The gap where devices wait for upstream or downstream micro-batches is called the pipeline bubble; interleaving virtual pipeline stages (1F1B schedule) shrinks bubble overhead substantially.

Mixed-precision training with BF16 removes the need for dynamic loss scaling used by FP16 because BF16 retains the same 8-bit exponent range as FP32. Activation checkpointing further cuts VRAM by dropping intermediate activations during the forward pass and recomputing them during backward propagation.
