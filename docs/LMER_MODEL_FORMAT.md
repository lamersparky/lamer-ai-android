# LAMER-LM v1 model package

LAMER-LM v1 is the model container for the in-tree Android inference engine. It is a LAMER-owned format, not a renamed GGUF file. This specification describes only the .lmodel path. The Android app also has a separate embedded GGUF backend; import a real .gguf file to use that path.

## Supported network

Version 1 supports a dense decoder-only Transformer with token embeddings, pre-normalized causal self-attention, grouped-query attention, RoPE, RMSNorm, SwiGLU feed-forward layers, a final RMSNorm, and an untied output projection. Sampling is greedy.

It does not currently implement MoE, sliding-window attention, Gemma-specific query/key normalization, multimodal encoders, speculative decoding, or BPE/SentencePiece tokenization. The LAMER-LM v1 engine is therefore **not a Gemma 4 or general GGUF loader**. GGUF files are handled separately by the Android APK's embedded llama.cpp backend.

## Binary layout

All fields and tensor payloads are little-endian and are read sequentially.

1. Eight-byte magic: `LAMERLM1`.
2. `u32` format version (must be 1).
3. Ten `u32` fields, in order: vocabulary size, hidden size, intermediate size, layer count, query-head count, KV-head count, maximum context, BOS token ID (or `0xffffffff`), EOS token ID, maximum generated tokens.
4. Two `f32` fields: RMSNorm epsilon and RoPE theta.
5. Two `u32` fields: tensor count and tokenizer type (must be 0).
6. Exactly vocabulary-size token entries: each is `u32 byte_length` followed by raw UTF-8 bytes. Tokenizer type 0 uses greedy longest-token matching. A complete byte-fallback vocabulary is recommended.
7. Exactly tensor-count tensor entries:
   - `u32` name length, then UTF-8 tensor name;
   - `u32` dtype: 0 = F32, 1 = IEEE-754 F16, 2 = GGML-compatible Q4_K (256 values per 144-byte super-block), 3 = GGML-compatible Q6_K (256 values per 210-byte super-block);
   - `u32` rank (1 through 4);
   - rank dimensions as `u64`;
   - `u64` payload byte length;
   - contiguous row-major tensor data.

## Required tensors

Let V be vocabulary size, H hidden size, F intermediate size, A query heads, K KV heads, and D = H / A.

- `token_embd.weight`: [V, H]
- `output.weight`: [V, H]
- `output_norm.weight`: [H]
- For each layer i, prefix `layers.i.`:
  - `attn_norm.weight`: [H]
  - `attn_q.weight`: [A*D, H]
  - `attn_k.weight`: [K*D, H]
  - `attn_v.weight`: [K*D, H]
  - `attn_output.weight`: [H, A*D]
  - `ffn_norm.weight`: [H]
  - `ffn_gate.weight`: [F, H]
  - `ffn_up.weight`: [F, H]
  - `ffn_down.weight`: [H, F]

Optional `output.bias` is [V].

## Prompt format

Each supplied message is formatted as `<|ROLE|>\nmessage\n`; the generation prefix is `<|assistant|>\n`. Roles are system, user, or assistant.

## Prototype limits

- F32, F16, Q4_K, and Q6_K tensors. Q4_K uses 256-value / 144-byte super-blocks; Q6_K uses 256-value / 210-byte blocks. K-quant weights are consumed directly from their packed representation rather than expanded into a full F32 copy.
- Read-only `mmap` weight access. The model package is mapped into the process address space and tensor payloads are referenced by file offset; pages are faulted in by the operating system as needed rather than copied into a second full-model heap allocation.
- CPU kernels only. F32 and F16 matrix-vector products use ARM64 NEON with portable fallbacks; output rows are distributed across a persistent pool of up to four CPU workers; F16 conversion handles special IEEE-754 values; Q4_K/Q6_K activations are quantized once to Q8_K per matrix operation and accumulated with int8 dot products. ARM64 uses NEON with runtime-dispatched SDOT where available; x86-64 uses runtime-dispatched AVX2 when the CPU and OS support YMM state; other CPUs use the scalar fallback. Weights retain their source K-quant scales/minima. No GPU, NNAPI, Vulkan, or delegate acceleration yet.
- F32 KV cache limited to 512 MiB; context is capped at 32,768 and further limited by the model and cache budget.
- Greedy sampling only. Temperature, top-k, top-p, and repetition penalty are not implemented.
- No model converter is included yet. A converter must validate both architecture and tokenizer before writing this format. Renaming a .gguf file is not conversion.


## Gemma 4 E2B architecture foundation

The native tree now contains a separately tested Gemma 4 E2B text-architecture profile and scalar kernel primitives. The profile encodes the official 35-layer pattern (four 512-token sliding layers followed by one global layer), 256-dimensional local heads, 512-dimensional global heads, 25% global p-RoPE, 20 shared-KV consumer layers, 6,144/12,288 GeGLU widths, Q/K RMS normalization, residual scaling, and final 30.0 logit soft-capping.

This is an architecture foundation and test target for the in-tree LAMER-LM engine, **not a Gemma 4 checkpoint loader**. The LAMER-LM v1 loader still only loads the original dense format. The Android APK separately embeds llama.cpp for GGUF loading; compatibility with Gemma 4 E2B depends on the pinned upstream runtime revision and the exact GGUF checkpoint. A successful compile does not replace a real-device load and generation test. Vision and audio encoders are explicitly out of scope for this text-only milestone.
