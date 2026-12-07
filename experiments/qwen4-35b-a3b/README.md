# Qwen4 35B-A3B

Serves Qwen4 35B-A3B with the llama.cpp CUDA server in two quantization variants:

| Configuration | Quantization | MoE cache | Lazy loading |
|---|---|---|---|
| `compose-q3.yaml` | ISTA-DASLab IQ3_XXS (GSQ-RCO) | 9 GiB | No |
| `compose-q4.yaml` | Unsloth UD-Q4_K_XL | 8 GiB | Yes |

Both configurations use 256K context, q4_0 KV cache, CPU MoE offloading, Flash Attention, and MTP speculative decoding.

Start either configuration:

- Q3: `docker compose -f compose-q3.yaml up -d`
- Q4: `docker compose -f compose-q4.yaml up -d`

Measure prefill and decode throughput with `inference-lab bench`.
