
# Engineering Schedule: mini-vllm-rs

**Duration:** Nov 29 – Dec 31, 2026

## Overview & Operating Rules

- **Time commitment:** 5–7 hours/week.
- **Target release:** December 31, 2026.
- **Mode:** Hard Mode — the owner writes 100% of the implementation. AI acts exclusively as reviewer, architect, and challenger.
- **Foundational decision:** Pure `candle-core` tensor operations. No `candle-nn` or pre-built transformers.
- **Cadence:** Weekly goals rather than rigid daily deadlines.
- **Rule:** Finish, test, and commit each component before starting the next.
- **Priority:** Correctness → Understanding → Performance.

The release date is a target, not a hard deadline. If necessary, extend the schedule rather than sacrifice understanding or correctness.

## Current Progress — Nov 29, 2026

- [x] Workspace scaffolding
- [x] Candle tensor operations
- [x] RMSNorm
- [x] Numerically stable softmax
- [x] Q/K/V projections
- [x] Scaled dot-product attention
- [x] Single-token attention
- [x] Multiple-token attention
- [x] Equal-length batched attention
- [x] Attention numerical stability tests
- [ ] Causal masking
- [ ] Multi-head attention
- [ ] Grouped-query attention
- [ ] Output projection
- [ ] RoPE
- [ ] MLP
- [ ] Weight loading
- [ ] Full transformer forward pass
- [ ] Naive KV cache
- [ ] Paged KV cache
- [ ] Continuous batching

---

## Week A: Complete Attention + RoPE

**Nov 30 – Dec 6**

**Goal:** Implement a complete decoder attention block.

### Tasks

#### 1. Causal Masking

- [ ] Understand why decoder-only models require causal masking.
- [ ] Construct a causal attention mask.
- [ ] Apply the mask before softmax.
- [ ] Support causal masking for equal-length batches.
- [ ] Test that future tokens cannot influence earlier token outputs.

#### 2. Multi-Head Attention

- [ ] Understand the relationship between hidden size, head count, and head dimension.
- [ ] Split Q, K, and V into individual attention heads.
- [ ] Compute attention independently across heads.
- [ ] Concatenate attention head outputs.
- [ ] Implement output projection (W_O).
- [ ] Test tensor shapes and numerical correctness.

#### 3. Grouped-Query Attention

- [ ] Inspect the target model's attention configuration.
- [ ] Understand the difference between MHA, MQA, and GQA.
- [ ] Support different numbers of query and key/value heads as required by the target model.
- [ ] Test query-to-KV head mapping.

#### 4. Rotary Position Embeddings (RoPE)

- [ ] Understand why positional information is necessary.
- [ ] Implement frequency calculation.
- [ ] Implement rotary transformations.
- [ ] Apply RoPE to Q and K before attention.
- [ ] Match the target model's rotation convention.
- [ ] Test position-dependent rotation and relative offsets.

### Done Criteria

- Causal attention produces correct numerical results.
- Future tokens cannot influence earlier outputs.
- Multi-head attention works correctly.
- GQA is supported if required by the target model.
- Output projection and RoPE tests pass.
- Existing equal-length batch support remains functional.

### Buffer / Cut Line

If attention takes longer than expected, commit the tested implementation and carry the remaining work into Week B.

Do not begin full model integration with an incorrect attention implementation.

Variable-length batching, padding masks, and packed sequences are not required at this stage.

---

## Week B: Weight Loading + Full Forward Pass

**Dec 7 – Dec 13**

**Goal:** Load SmolLM-135M and execute a complete single-sequence forward pass.

### Tasks

#### 1. Model Configuration and Weight Loading

- [ ] Inspect the model's configuration file.
- [ ] Understand hidden size, intermediate size, vocabulary size, layer count, attention head count, and KV head count.
- [ ] Load SafeTensors weights.
- [ ] Inspect tensor shapes and data types.
- [ ] Handle weight orientation correctly.
- [ ] Implement token embeddings.

#### 2. MLP Block

- [ ] Implement SiLU.
- [ ] Implement SwiGLU.
- [ ] Implement gate, up, and down projections.
- [ ] Write numerical correctness tests.

#### 3. Transformer Decoder

- [ ] Combine RMSNorm, attention, and MLP.
- [ ] Implement residual connections.
- [ ] Match the target model's layer architecture.
- [ ] Stack decoder layers.
- [ ] Apply final RMSNorm.
- [ ] Implement the language modelling head.

#### 4. Reference Validation

- [ ] Run the same token IDs through the Hugging Face Python reference.
- [ ] Compare intermediate outputs if necessary.
- [ ] Compare final logits within an appropriate numerical tolerance.
- [ ] Verify greedy next-token prediction.

### Done Criteria

- Forward pass returns logits of shape `[1, seq_len, vocab_size]`.
- Logits agree with the reference implementation within documented numerical tolerances.
- Greedy next-token prediction matches the reference.

**Milestone 1: Working Transformer Forward Pass**

### Buffer / Cut Line

Start with a single sequence.

Do not implement variable-length batching, advanced sampling, or performance optimisations yet.

If reference validation takes longer than expected, carry it into Week C before beginning KV cache optimisation.

---

## Week C: Naive KV Cache + Memory Foundations

**Dec 14 – Dec 20**

**Goal:** Implement autoregressive generation and understand KV cache memory management.

### Tasks

#### 1. Prefill and Decode

- [ ] Understand the difference between prefill and decode.
- [ ] Implement greedy autoregressive generation without caching.
- [ ] Understand redundant computation during generation.
- [ ] Separate prompt processing from token-by-token decoding.

#### 2. Naive KV Cache

- [ ] Store K and V tensors independently for each transformer layer.
- [ ] Append new K/V tensors using `Tensor::cat`.
- [ ] Track sequence lengths and position offsets.
- [ ] Reuse cached K/V during decoding.
- [ ] Handle causal masking correctly when query and key lengths differ.
- [ ] Compare cached generation against uncached generation.

#### 3. Cache Profiling

- [ ] Measure per-token latency.
- [ ] Measure or estimate KV cache memory consumption.
- [ ] Compare sequence lengths of 1, 64, and 256 tokens.
- [ ] Document the limitations of repeated tensor concatenation.

#### 4. BlockManager and BlockTable

- [ ] Understand logical and physical memory blocks.
- [ ] Implement a physical block free-list.
- [ ] Use a fixed block size of 16 tokens initially.
- [ ] Implement block allocation and deallocation.
- [ ] Implement per-sequence logical-to-physical block mapping.
- [ ] Test allocation, reclamation, and block translation.

### Done Criteria

- Generate at least 20 tokens using the naive KV cache.
- Cached and uncached outputs agree within numerical tolerance.
- Greedy generation matches for representative prompts.
- BlockManager passes a 1,000-operation allocation/free test without leaked blocks.
- BlockTable translation tests pass.

**Milestone 2: Working Cached Inference**

### Buffer / Cut Line

Prioritise correct cached inference over profiling.

If necessary, move BlockManager and BlockTable into Week D.

---

## Week D: Paged Attention

**Dec 21 – Dec 27**

**Goal:** Replace contiguous KV cache storage with block-based storage.

### Tasks

#### 1. Paged KV Cache

- [ ] Store K/V tensors in fixed-size physical blocks.
- [ ] Associate each sequence with a BlockTable.
- [ ] Track occupied slots within each block.
- [ ] Allocate new blocks when existing blocks become full.
- [ ] Reclaim blocks when a sequence finishes.

#### 2. Reference Paged Attention

- [ ] Retrieve K/V tensors through the BlockTable.
- [ ] Handle non-contiguous physical blocks.
- [ ] Handle partially filled blocks.
- [ ] Exclude unused cache slots from attention.
- [ ] Compute single-token decode attention.
- [ ] Compare results against naive contiguous attention.

Gathering blocks into temporary tensors is acceptable for the first implementation.

A custom fused paged-attention kernel is outside the scope of v0.1.0.

#### 3. Prefill and Decode Integration

- [ ] Partition prompt K/V tensors into blocks.
- [ ] Append new K/V entries during decoding.
- [ ] Allocate blocks when crossing block boundaries.
- [ ] Track each sequence's actual cache length.
- [ ] Test generation across multiple block boundaries.

#### 4. Copy-on-Write (Optional)

- [ ] Implement block reference counting.
- [ ] Support shared blocks.
- [ ] Clone shared blocks only when mutation is required.
- [ ] Test reference counting and block reclamation.

### Done Criteria

- Paged attention matches naive attention within documented numerical tolerances.
- Greedy generation agrees on at least five representative prompts.
- Tests cover partially filled blocks and block boundaries.
- No leaked or incorrectly reused blocks.
- Unused cache slots do not influence attention.

Bit-exact floating-point equality is not required. Investigate meaningful numerical differences and greedy-token mismatches.

**Milestone 3: Working Paged KV Cache**

### Buffer / Cut Line

Copy-on-write is optional and may be deferred.

Prioritise correctness of block allocation, cache access, and numerical parity.

---

## Week E: Continuous Batching + Release

**Dec 28 – Dec 31**

**Goal:** Schedule multiple independent requests with different sequence lengths.

### Tasks

#### 1. Sequence State Machine

- [ ] Implement unique sequence IDs.
- [ ] Track prompt and generated tokens.
- [ ] Track sequence length and BlockTable.
- [ ] Implement Waiting, Running, and Finished states.
- [ ] Test valid state transitions.

#### 2. Scheduler

- [ ] Maintain waiting and running request queues.
- [ ] Inspect available physical blocks.
- [ ] Admit requests according to available memory and token budget.
- [ ] Advance running requests.
- [ ] Detect completed requests.
- [ ] Reclaim finished sequence blocks.
- [ ] Admit new requests as capacity becomes available.

#### 3. Variable-Length Request Handling

- [ ] Support requests with different prompt lengths.
- [ ] Track independent sequence positions and cache lengths.
- [ ] Prevent attention across independent requests.
- [ ] Verify that batched or interleaved execution matches independent execution.
- [ ] Test requests arriving and finishing at different times.

Processing prefill separately for each request is acceptable initially.

Efficient packed prefill and fused variable-length attention are deferred.

#### 4. Release

- [ ] Run `cargo fmt`.
- [ ] Run `cargo clippy -- -D warnings`.
- [ ] Run the full test suite.
- [ ] Document supported features and known limitations.
- [ ] Update README with usage instructions.
- [ ] Tag and release `v0.1.0`.

### Done Criteria

- Three to ten concurrent requests of different lengths complete correctly.
- New requests can enter while existing requests are running.
- Finished requests release their memory.
- No cross-sequence attention.
- No deadlocks or leaked blocks.
- Clean build and passing tests.

**Milestone 4: Working Continuous Batching Engine**

### Buffer / Cut Line

If continuous batching is incomplete, release the working paged-cache implementation and move scheduling into v0.2.0.

Do not claim continuous batching support unless requests can actually enter and leave during execution.

---

## Deferred Features — After v0.1.0

These features are not required for the initial release.

### Attention and Performance

- Efficient packed variable-length prefill
- Padding masks for dense padded batches
- Custom fused paged-attention kernels
- FlashAttention-style optimisations
- Chunked prefill
- GPU kernel optimisation
- Quantisation

### Serving Infrastructure

- Byteforge tokenizer integration
- Async Tokio request ingress
- HTTP inference API
- Per-request token streaming
- Advanced sampling strategies

### Memory and Scheduling

- Radix-tree prefix caching
- Scheduler preemption
- CPU/GPU cache swapping
- Advanced scheduling policies
- Copy-on-write, if deferred

### Engineering and Benchmarking

- Criterion benchmarks
- Throughput and latency comparisons
- Memory fragmentation benchmarks
- Architecture diagrams
- GitHub Actions CI

---

## Testing Strategy

Every major component should have tests covering:

1. Numerical correctness.
2. Tensor shape correctness.
3. Relevant edge cases.
4. Batch or sequence independence where applicable.
5. Numerical stability.
6. Reference implementation parity where applicable.

Use dtype-appropriate absolute and relative tolerances for floating-point comparisons.

Do not rely exclusively on shape tests to establish mathematical correctness.

---

## Implementation Dependency Order

1. RMSNorm
2. Stable softmax
3. Scaled dot-product attention
4. Causal masking
5. Multi-head attention
6. Grouped-query attention (as required)
7. Output projection
8. RoPE
9. Model configuration and weight loading
10. Token embeddings
11. SwiGLU MLP
12. Transformer decoder
13. Full forward pass
14. Autoregressive generation
15. Naive KV cache
16. BlockManager and BlockTable
17. Paged KV cache
18. Paged attention
19. Continuous batching
20. Release

---

## If You Fall Behind

1. Do not increase weekly hours to compensate for missed deadlines.
2. Do not begin a new milestone before validating the current one.
3. Commit tested partial implementations.
4. Defer optional features before cutting correctness checks.
5. Move unfinished milestones into January if necessary.
6. Do not repeatedly redesign the roadmap.
7. Focus on understanding why each component exists before optimising it.

### Priority of Milestones

1. Correct transformer forward pass.
2. Correct autoregressive generation with KV cache.
3. Correct paged KV cache and attention.
4. Correct continuous batching.
5. Performance optimisation.

A smaller, correct inference engine is more valuable than a larger, incomplete implementation.
