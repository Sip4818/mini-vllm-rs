# Engineering Schedule: mini-vllm-rs (Revised Nov 29 – Dec 31, 2026)

> **Revision note (Nov 29, 2026):** The original day-by-day 6-week plan proved too dense to sustain. This revision switches to **weekly goals**, roughly halves the weekly workload (~5–7 hours/week), keeps the **Dec 31** finish line, and **cuts scope** to the three milestones that matter most: the full forward pass, paged attention + `BlockManager`, and the continuous batching scheduler. Everything else is explicitly deferred.

## Overview & Operating Rules

- **Remaining Duration:** ~4.5 Weeks (Nov 29 – Dec 31, 2026)
- **Time Commitment:** **~5–7 hours/week** (about 1 hour on weekdays or one focused weekend block)
- **Mode:** **Hard Mode** — The owner writes 100% of the code; AI acts exclusively as reviewer, architect, and challenger.
- **Foundational Decision:** Pure `candle-core` tensor operations (no `candle-nn` or pre-built transformers).
- **Cadence:** One **weekly goal** with 2–4 tasks. Each week ends with an explicit **buffer / cut line** so a slip never cascades into a death spiral.
- **Rule of thumb:** Finish and commit what passes **before** starting the next task. A committed, tested partial milestone beats an uncommitted perfect one.

### Progress snapshot (as of Nov 29, 2026)

- ✅ Workspace scaffolding (`candle-core`, `lib.rs`/`main.rs`, module layout)
- ✅ RMSNorm (`src/layers/norm.rs`) with tests
- ✅ Numerically stable softmax, 1D + 2D (`src/layers/softmax.rs`) with tests
- 🚧 Self-attention block (`src/layers/attention.rs`) — in progress, uncommitted
- ⬜ RoPE, weight loading, MLP, full forward pass, KV cache, paged memory, scheduler

### Original-plan items now complete or in flight

The original Week 1 asked for setup, RMSNorm, softmax, RoPE, weight loading, attention, MLP, and a full forward pass by Nov 25. Setup, norm, and softmax are done; attention is in progress. **RoPE through the full forward pass roll into Weeks A–B below.**

---

## Week A: Finish Attention + RoPE (Nov 30 – Dec 6)
*Goal: Close out the attention block and add rotary position embeddings.*

| Task | Deliverable |
| :--- | :--- |
| Finish `attention.rs` | Complete Q/K/V projections, scaled dot-product ($\text{softmax}(QK^T/\sqrt{d_k})V$), output projection $O$ |
| Commit what passes | Commit the attention block once a unit test proves output shape/value correctness |
| RoPE | Implement frequency calculation + interleaved complex rotation for $Q$ and $K$ |

**Done criteria:** Attention unit test passes; RoPE test proves position-dependent rotation (relative offsets behave correctly).

**Buffer / cut line:** If attention drags, ship it with a shape-only test and move RoPE into the first two days of Week B. Do **not** start MLP with attention half-finished.

---

## Week B: Weight Loading + Full Forward Pass (Dec 7 – Dec 13)
*Goal: Load SmolLM-135M and run one complete forward pass to logits.*

| Task | Deliverable |
| :--- | :--- |
| SafeTensors loading | Load `.safetensors` weights via memory map; inspect shapes and dtypes (`F32`/`BF16`) |
| MLP block | SwiGLU: $\text{silu}(W_{gate}x) \cdot W_{up}x \cdot W_{down}$ |
| Transformer loop | Stack all layers, apply final norm + LM head |

**Done criteria:** Forward pass returns logits of shape `[1, seq_len, vocab_size]`; greedy next token matches the Hugging Face / Python reference.

**Buffer / cut line:** If the reference comparison is slow to set up, accept a shape + plausibility check first and do the exact parity check early in Week C. **This is Milestone 1 — do not skip it.**

---

## Week C: Naive KV Cache + Memory Foundations (Dec 14 – Dec 20)
*Goal: Build the reference KV cache and the block-management primitives.*

| Task | Deliverable |
| :--- | :--- |
| Naive KV cache | Autoregressive generation using `Tensor::cat`; run a 20-token generation loop |
| Cache profile | Record per-token latency/memory as sequence grows 1 → 256 (a short table is enough) |
| `BlockManager` + `BlockTable` | Physical block free-list (block size 16), alloc/free; per-sequence logical→physical mapping |

**Done criteria:** 20 coherent tokens generated; allocator passes a 1,000 block alloc/free zero-leak test; block-table translation unit test passes.

**Buffer / cut line:** The cache profiling table can shrink to 1 → 64 → 256. `BlockTable` may slip one day into Week D; the allocator must not.

---

## Week D: Paged Attention (Dec 21 – Dec 27)
*Goal: Run attention directly from non-contiguous KV blocks.*

| Task | Deliverable |
| :--- | :--- |
| Paged-attention operator | Single-token decode attention gathered through a sequence's `BlockTable` |
| Prefill + decode integration | Partition prompt into 16-token blocks; append $k_t,v_t$, allocate a new block at slot 16 |
| Basic copy-on-write | Share blocks with `ref_count > 1`; clone only on mutation |

**Done criteria:** Paged attention output matches naive continuous attention; greedy generation is **bit-exact vs the naive cache** on 5 prompts across block boundaries.

**Buffer / cut line:** If time runs short, **ship without CoW** and document it as v0.2. Bit-exact parity vs the naive cache is non-negotiable — it's the whole point of the milestone.

---

## Week E: Continuous Batching + Release (Dec 28 – Dec 31)
*Goal: Schedule multiple requests per step and cut v0.1.0.*

| Task | Deliverable |
| :--- | :--- |
| `Sequence` state machine | `id`, tokens, `Waiting`/`Running`/`Finished` transitions, unit tested |
| Simplified `Scheduler::step()` | Inspect free blocks + token budget; admit waiting requests, advance running ones, reclaim on finish |
| Release | `cargo fmt`, `cargo clippy -D warnings`, full test run, tag `v0.1.0` |

**Done criteria:** 3–10 concurrent requests of differing lengths complete correctly with zero deadlocks; clean build; tag pushed.

**Buffer / cut line:** **Preemption and swapping are out of scope for v0.1.0** (see deferred list). If the scheduler slips, release with static batching and document continuous batching as the v0.2 headline.

---

## Deferred — Stretch Goals (after v0.1.0)

These were in the original Weeks 5–6. They are **not** required for the Dec 31 release:

- Byteforge tokenizer integration + async Tokio request ingress
- Per-request token streaming
- Radix-tree prefix caching
- Criterion throughput / fragmentation benchmarks
- Architecture diagrams + benchmark plots in the README
- Scheduler preemption & swapping
- GitHub Actions CI

Pick these up only after `v0.1.0` is tagged, in whatever order gives the best portfolio payoff.

---

## If You Fall Behind

1. **Protect the current week's done-criteria**, not the task list. Cut the lowest-value task first.
2. **Never stack two unfinished milestones.** A committed partial milestone is a resume bullet; an uncommitted perfect one is not.
3. **Known safe cuts:** cache profiling detail → CoW → scheduler preemption → all of the deferred list.
4. **Known unsafe cuts:** skipping the forward-pass parity check, skipping bit-exact paged-vs-naive parity, shipping a scheduler that deadlocks.
