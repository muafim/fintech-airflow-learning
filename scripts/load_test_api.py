
"""Bounded load test for our synthetic fraud-scoring API."""

import argparse
import asyncio
import json
import math
import time

from collections import Counter
from datetime import datetime, timezone
from itertools import count
from pathlib import Path

import httpx


def percentile(values, fraction):
    """Nearest-rank percentile in milliseconds."""
    if not values:
        return None

    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * fraction) - 1)
    return round(ordered[index], 2)


def make_payload(index):
    return {
        "transaction_id": f"BENCH-{index:06d}",
        "amount": 1500000,
        "failed_login_24h": 4,
        "device_new": 1,
    }


async def benchmark(args):
    url = args.url.rstrip("/")
    job_ids = count()

    success_latencies = []
    failures = Counter()
    success_count = 0

    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=(
            0 if args.no_keepalive else args.concurrency
        ),
    )

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout),
        limits=limits,
        trust_env=False,
    ) as client:

        # Check model readiness before starting.
        ready = await client.get(f"{url}/ready")
        ready.raise_for_status()

        if ready.json().get("status") != "ready":
            raise RuntimeError("Model is not ready")

        print("Model ready:", ready.json())

        # Warm up the model without measuring latency.
        for i in range(3):
            response = await client.post(
                f"{url}/predict",
                json=make_payload(900000 + i),
            )
            response.raise_for_status()

        async def worker():
            nonlocal success_count

            while True:
                index = next(job_ids)

                if index >= args.requests:
                    return

                payload = make_payload(index)
                start = time.perf_counter()

                try:
                    response = await client.post(
                        f"{url}/predict",
                        json=payload,
                    )

                    elapsed_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    if response.status_code != 200:
                        failures[
                            f"HTTP_{response.status_code}"
                        ] += 1
                        continue

                    result = response.json()

                    valid = (
                        isinstance(result, dict)
                        and result.get("transaction_id")
                        == payload["transaction_id"]
                        and isinstance(
                            result.get("risk_score"),
                            (int, float),
                        )
                        and result.get("model_version")
                        == "logreg_synth_v1"
                    )

                    if not valid:
                        failures["invalid_response"] += 1
                        continue

                    success_count += 1
                    success_latencies.append(elapsed_ms)

                except httpx.TimeoutException:
                    failures["timeout"] += 1

                except httpx.RequestError as exc:
                    failures[type(exc).__name__] += 1

                except (ValueError, TypeError):
                    failures["invalid_json"] += 1

        print(
            f"Starting: requests={args.requests}, "
            f"concurrency={args.concurrency}"
        )

        started = time.perf_counter()

        await asyncio.gather(
            *[
                worker()
                for _ in range(args.concurrency)
            ]
        )

        duration = time.perf_counter() - started

    error_count = sum(failures.values())

    report = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "url": url,
        "endpoint": "/predict",
        "requests": args.requests,
        "concurrency": args.concurrency,
        "success_count": success_count,
        "error_count": error_count,
        "error_rate_pct": round(
            error_count / args.requests * 100, 2
        ),
        "duration_seconds": round(duration, 3),
        "throughput_rps": round(
            success_count / duration, 2
        ),
        "latency_ms": {
            "p50": percentile(
                success_latencies, 0.50
            ),
            "p95": percentile(
                success_latencies, 0.95
            ),
            "p99": percentile(
                success_latencies, 0.99
            ),
            "max": round(
                max(success_latencies), 2
            ) if success_latencies else None,
        },
        "failures": dict(failures),
    }

    output = Path(
        f"reports/load_test_c{args.concurrency}"
        f"_r{args.requests}.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8002",
    )

    parser.add_argument(
        "--requests",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--no-keepalive",
        action="store_true",
        help="Disable connection reuse for Service distribution testing",
    )

    args = parser.parse_args()

    if not 1 <= args.requests <= 2000:
        parser.error(
            "requests must be between 1 and 2000"
        )

    if not 1 <= args.concurrency <= 20:
        parser.error(
            "concurrency must be between 1 and 20"
        )

    if args.timeout <= 0:
        parser.error("timeout must be positive")

    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
