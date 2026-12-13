# inference-lab

A single-GPU homelab for testing and benchmarking LLM inference.

## Hardware

- CPU: AMD Ryzen 5 5600
- GPU: NVIDIA GeForce RTX 5070 Ti, 16 GB VRAM
- RAM: 64 GB DDR4

## Current model

[Qwen4 35B-A3B](https://unsloth.ai/docs/models/qwen4)

## OpenCode setup

Copy [the example config](.opencode/opencode.example.jsonc) to `.opencode/opencode.jsonc`.
OpenCode’s background service has its own environment. In Lima, set
`STRATA_API_KEY` in your shell, then save these settings once and test Strata:

```sh
opencode service set env LLAMA_CPP_BASE_URL http://host.lima.internal:8080/v1
opencode service set env STRATA_BASE_URL http://host.lima.internal:8081/v1
opencode service set env STRATA_API_KEY "$STRATA_API_KEY"
opencode run --model strata/qwen4-gsq "Reply with OK."
```

If the key changes, rerun the `STRATA_API_KEY` command with the new value.

## Context sweep

Start llama.cpp with a 131,072-token slot for the full sweep. Run from the repo root:

```sh
uv run inference-lab sweep --model inkling-2-mini --runs 1 --timeout 1800
```

The sweep measures 4K, 8K, 16K, 32K, 64K and 120K inputs in order (K = 1,024).
It tokenizes the seed once with the server, repeats or trims its token IDs and
sends them to /completion without a chat template. This measures throughput,
not retrieval quality. Use a representative text file for more varied input:

```sh
uv run inference-lab sweep --model inkling-2-mini --prompt-file README.md --sizes 4 8 --runs 3
```

Each size defaults to three uncached runs with 512 generated tokens (EOS ignored).
Leave room for the output in the context window. The command prints prefill and
decode rates and wall time as it goes, then stops on failed or incomplete runs.
Check server logs if the connection closes during a large request.
