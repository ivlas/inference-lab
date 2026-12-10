# Qwen4 35B-A3B

Serves Qwen4 35B-A3B with the llama.cpp CUDA server in two quantization variants.

| Configuration | Quantization | MoE cache | Lazy loading |
|---|---|---|---|
| `compose-q3.yaml` | ISTA-DASLab IQ3_XXS (GSQ-RCO) | 9 GiB | No |
| `compose-q4.yaml` | Unsloth UD-Q4_K_XL | 8 GiB | Yes |

Both configurations use a single 256K context slot, `q4_0` KV cache, CPU MoE offloading, Flash Attention, and MTP speculative decoding with up to two draft tokens. The Q3 configuration uses a separate BF16 n-gram embedding file.

From this directory, start one configuration at a time. Both use `127.0.0.1:8080`.

- Q3: `docker compose -f compose-q3.yaml up -d`
- Q4: `docker compose -f compose-q4.yaml up -d`

## Benchmark results

Measured on one RTX 5070 Ti (16 GB VRAM) with 64 GB system RAM. Each row is one request per configuration using the same Rust codebase as prompt source, zero cached prompt tokens, and 512 generated tokens. The server was configured for 256K context and the sweep went through 120K input tokens.

| Input tokens | Q4 prefill (tok/s) | Q3 prefill (tok/s) | Q4 decode (tok/s) | Q3 decode (tok/s) | Q4 wall (s) | Q3 wall (s) | Q3 speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | 337.69 | 558.37 | 71.47 | 124.51 | 19.38 | 11.48 | 1.69× |
| 8K | 625.74 | 1892.63 | 82.24 | 145.63 | 19.33 | 7.88 | 2.45× |
| 16K | 634.07 | 1853.94 | 71.08 | 151.56 | 33.24 | 12.24 | 2.72× |
| 32K | 567.44 | 1657.35 | 71.22 | 142.94 | 65.03 | 23.40 | 2.78× |
| 64K | 554.32 | 1601.79 | 72.36 | 135.65 | 125.44 | 44.75 | 2.80× |
| 120K | 528.53 | 1550.85 | 53.13 | 107.47 | 242.27 | 84.17 | 2.88× |

At 120K, Q3 processed the prompt 2.93× as fast and decoded 2.02× as fast, cutting request time from 242.27 s to 84.17 s. These results compare the full serving configurations, including their different expert cache sizes and loading settings. Coding quality and task completion time were outside this sweep.

## Reproduce the sweep

From the repository root, supply a local code corpus as `nt-codebase.txt` and run the following against Q3. The sweep repeats the corpus if it contains fewer tokens than the requested input length.

```sh
uv run inference-lab sweep \
  --model qwen4-gsq \
  --prompt-file nt-codebase.txt \
  --sizes 4 8 16 32 64 120 \
  --runs 1 \
  --timeout 1800
```

For Q4, stop Q3, start Q4, and use `--model qwen4` with the same corpus and sweep settings.
