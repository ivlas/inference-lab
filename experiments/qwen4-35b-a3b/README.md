# Qwen4 35B-A3B

Serves [Qwen4 35B-A3B](https://unsloth.ai/docs/models/qwen4) (UD-Q4_K_XL) with the llama.cpp CUDA server: 256K context, q4_0 KV cache, MoE experts offloaded to CPU with an 8 GiB cache, and MTP speculative decoding.

Start it with `docker compose up -d` and measure prefill/decode throughput with `inference-lab bench`.
