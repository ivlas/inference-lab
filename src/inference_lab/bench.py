import argparse
import json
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
    request = Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    elapsed_times = []
    print("run  prompt_tok  cached_tok  output_tok  prefill_tok/s  decode_tok/s  wall_s", flush=True)
    for run in range(1, args.runs + 1):
        start = perf_counter()
        with urlopen(request, timeout=args.timeout) as response:
            result = json.load(response)
        elapsed = perf_counter() - start
        t = result.get("timings", {})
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
    bench = commands.add_parser("bench", help="Measure uncached chat requests")
    bench.add_argument("--base-url", default="http://127.0.0.1:8080")
    bench.add_argument("--model", default="qwen4")
    prompts = bench.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", default="Write a Python LRU cache and explain its complexity.")
    prompts.add_argument("--prompt-file", type=Path, help="Read a UTF-8 prompt from disk")
    bench.add_argument("--max-tokens", type=positive_int, default=512)
    bench.add_argument("--runs", type=positive_int, default=3)
    bench.add_argument("--timeout", type=positive_int, default=600, help="Socket timeout in seconds")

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
        else:
            benchmark(args)
    except HTTPError as exc:
        parser.exit(1, f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}\n")
    except (OSError, URLError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
