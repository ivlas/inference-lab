# Inkling 2 Mini

Serves [Inkling-2-Mini](https://unsloth.ai/docs/models/inkling-2-mini) (UD-Q3_K_XL) with the official llama.cpp CUDA 13 server on `127.0.0.1:8080`.

- **Quantization:** UD-Q3_K_XL (13.63 GB), retaining 96.3% top-token agreement with the Q8 reference.
- **Context:** Full native 1M tokens.
- **Memory:** Q8_0 KV cache in system RAM, with automatic GPU weight placement to accommodate 16 GB VRAM.
- **Inference:** Flash Attention enabled, single concurrent request, text-only, 1,024-token reasoning budget.
- **Speculative decoding:** DSpark Q8_0 drafter with two draft tokens per step and full GPU offloading.
- **Sampling:** Temperature 1.0, top-p 1.0, top-k disabled, min-p disabled.

Both the model and DSpark drafter are automatically downloaded from Hugging Face and cached in a persistent Docker volume.

This experiment evaluates the performance trade-offs between full-context inference, CPU offloading and speculative decoding on a single consumer GPU.

Start it with `docker compose up -d` and measure prefill/decode throughput with `inference-lab bench`.
