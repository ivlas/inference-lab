import argparse
from time import perf_counter
from urllib.request import urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description="Time one HTTP request.")
    parser.add_argument("url", help="Inference server health endpoint")
    args = parser.parse_args()

    start = perf_counter()
    with urlopen(args.url, timeout=30) as response:
        response.read()
        elapsed_ms = (perf_counter() - start) * 1000
        print(f"HTTP {response.status} in {elapsed_ms:.1f} ms")
