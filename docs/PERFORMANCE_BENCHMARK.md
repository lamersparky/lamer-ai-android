# LAMER-AI Android performance benchmark

The 10× llama.cpp target is a **stretch goal**, not a measured result. The runtime reports prompt-prefill and token-decode throughput separately after each successful generation. It also reports the native CPU thread count.

## Fair comparison protocol

Use one physical Android device and record its SoC, Android build, available RAM, ABI, and power/thermal state. Compare the same model checkpoint, tokenizer, quantization, prompt text, context length, output-token limit, and greedy decoding settings. If a model is converted to LAMER-LM, verify that the converter preserves the same weights and quantization types. A Q4_K_M GGUF must not silently become a different all-Q4_K or F16 model.

Build both engines in release mode for the same ABI. Use CPU-only execution for both, or compare like-for-like accelerator backends. Give both engines the same thread budget. Do not compare a debug LAMER build to a release llama.cpp build or compare different quantizations.

Run two warm-up generations, then at least seven measured generations using the same prompt and output length. Keep the device at a comparable temperature and avoid background workloads. Record the median, minimum, and maximum for:
- Model load time and peak process memory.
- Prompt prefill tokens/second.
- Generated tokens/second.
- End-to-end latency for a fixed output length.

The speedup is:

`decode speedup = median(LAMER decode tokens/s) / median(llama.cpp decode tokens/s)`

The 10× target is demonstrated only when the ratio is at least 10.0 on the same device and equivalent model/runtime conditions, while output quality remains comparable. Also report prefill speed separately; decode speed alone does not describe prompt responsiveness.

## Current optimization set

- Read-only memory-mapped model weights to avoid a second full-model heap copy.
- ARM64 NEON F32/F16 and runtime-dispatched x86-64 AVX2/FMA F32 plus AVX2/FMA/F16C F16 matrix-vector products, with portable scalar fallbacks.
- Runtime-dispatched x86 AVX2/FMA dot products and vectorized attention value accumulation, with the existing ARM64 NEON path retained.
- Reusable Q8_K activation scratch. Q/K/V projections share one quantization of their common normalized input; feed-forward gate/up projections do the same.
- Q4_K/Q6_K packed weights are unpacked directly inside ARM64 SDOT or x86-64 AVX2 integer-dot kernels, avoiding per-row scalar dequantization buffers; scalar fallbacks remain available.
- Q8_K activation sums are cached at 16-value granularity, so Q6_K signed-offset correction reuses precomputed sums instead of summing each subgroup for every output row.
- Persistent CPU workers for large matrix-vector output rows.
- RMSNorm reduction reuses the optimized F32 dot kernel rather than a double-precision scalar accumulation.
- Layer tensor pointers bound once when a model loads.
- Per-token decoder vectors retain their capacity across decode steps, avoiding repeated allocation and release of the same scratch buffers.
- Prompt prefill skips the output-head matrix multiplication for every prefix token; only the final prompt token computes logits for the first decode step.
- Q/K/V projections are submitted as one row-parallel job; feed-forward gate/up projections are submitted as another, reducing worker-pool wakeups per layer.
- RoPE angles calculated once per position and reused across query/key vectors.
- Avoid the final decoder pass when the output-token limit has already been reached.

## Current limitations

The model format currently has F32, F16, Q4_K, and Q6_K. Q4_K_M mixed tensor coverage is still incomplete because other GGUF tensor types and tokenizer conversion are missing; there is no GGUF converter yet. The active loader is still the first dense decoder architecture, not the Gemma 4 runtime. Gemma 4 E2B's PLE path, hybrid attention, layer sharing, and architecture-specific tensor map are not integrated into the model loader.

No 10× result has been measured. Use the in-app throughput values and this protocol to collect a reproducible baseline once the same checkpoint is loadable in both engines.
