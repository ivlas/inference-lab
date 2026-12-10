import argparse
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def benchmark(args: argparse.Namespace) -> None:
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": False,
        "cache_prompt": False,
    }
    measure(args, "/v1/chat/completions", payload)


def post(args: argparse.Namespace, endpoint: str, payload: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key := os.environ.get("STRATA_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"

    request = Request(
        args.base_url.rstrip("/") + endpoint,
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    with urlopen(request, timeout=args.timeout) as response:
        return json.load(response)


def sweep(args: argparse.Namespace) -> None:
    seed = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not seed.strip():
        raise ValueError("provide non-empty prompt text")
    tokens = post(args, "/tokenize", {"content": seed, "add_special": False}).get("tokens")
    if not tokens or not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
        raise ValueError("expected token IDs from /tokenize")
    for size in args.sizes:
        target = size * 1024
        print(f"\n{size}K input ({target} tokens)", flush=True)
        copies, remainder = divmod(target, len(tokens))
        payload = {
            "model": args.model,
            "prompt": tokens * copies + tokens[:remainder],
            "n_predict": args.max_tokens,
            "ignore_eos": True,
            "temperature": 0,
            "stream": False,
            "cache_prompt": False,
        }
        measure(args, "/completion", payload, target)


def measure(args: argparse.Namespace, endpoint: str, payload: dict, target: int | None = None) -> None:
    elapsed_times = []
    print("run  prompt_tok  cached_tok  output_tok  prefill_tok/s  decode_tok/s  wall_s", flush=True)
    for run in range(1, args.runs + 1):
        start = perf_counter()
        result = post(args, endpoint, payload)
        elapsed = perf_counter() - start
        t = result.get("timings", {})
        if target is not None:
            if result.get("truncated") or t.get("prompt_n") != target or t.get("cache_n", 0):
                raise ValueError(f"expected {target} uncached input tokens, got {t.get('prompt_n')} "
                                 f"(cached={t.get('cache_n')}, truncated={result.get('truncated')})")
            if t.get("predicted_n") != args.max_tokens:
                raise ValueError(f"expected {args.max_tokens} output tokens, got {t.get('predicted_n')}")
        try:
            print(
                f"{run:3}  {t['prompt_n']:10}  {t.get('cache_n', '-'):>10}  "
                f"{t['predicted_n']:10}  {t['prompt_per_second']:12.2f}  "
                f"{t['predicted_per_second']:12.2f}  {elapsed:6.2f}", flush=True,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("expected llama.cpp prompt and generation timings") from exc
        elapsed_times.append(elapsed)
    if args.runs > 1:
        print(f"Median wall time: {median(elapsed_times):.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure llama.cpp inference.")
    commands = parser.add_subparsers(dest="command", required=True)
    health = commands.add_parser("health", help="Time one health request")
    health.add_argument("url", nargs="?", default="http://127.0.0.1:8080/health")
    bench = argparse.ArgumentParser(add_help=False)
    bench.add_argument("--base-url", default="http://127.0.0.1:8080")
    bench.add_argument("--model", default="qwen4")
    prompts = bench.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", default="Write a Python LRU cache and explain its complexity.")
    prompts.add_argument("--prompt-file", type=Path, help="Read a UTF-8 prompt from disk")
    bench.add_argument("--max-tokens", type=positive_int, default=512)
    bench.add_argument("--runs", type=positive_int, default=3)
    bench.add_argument("--timeout", type=positive_int, default=600, help="Socket timeout in seconds")

    commands.add_parser("bench", parents=[bench], help="Measure uncached chat requests")
    sweep_parser = commands.add_parser(
        "sweep", parents=[bench], help="Measure exact input lengths with repeated raw token IDs"
    )
    sweep_parser.add_argument(
        "--sizes", nargs="+", type=positive_int, default=[4, 8, 16, 32, 64, 120],
        help="Input sizes in multiples of 1024 tokens (default: 4 8 16 32 64 120)",
    )

    argv = sys.argv[1:]
    if argv and argv[0].startswith(("http://", "https://")):
        argv.insert(0, "health")  # Preserve the original positional URL invocation.
    args = parser.parse_args(argv)
    try:
        if args.command == "health":
            start = perf_counter()
            with urlopen(args.url, timeout=30) as response:
                response.read()
                print(f"HTTP {response.status} in {(perf_counter() - start) * 1000:.1f} ms")
        elif args.command == "sweep":
            sweep(args)
        else:
            benchmark(args)
    except HTTPError as exc:
        parser.exit(1, f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}\n")
    except (OSError, URLError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
