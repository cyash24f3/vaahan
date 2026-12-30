"""Concurrency and latency benchmark for the live BoliDesk (vaahan) FastAPI + llama.cpp stack."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

SAMPLE_MESSAGES: tuple[str, ...] = (
    (
        "Mera order #582019 abhi tak nahi aaya. "
        "Delivery promised date se late ho gayi, please update karo."
    ),
    "UPI se payment fail ho rahi hai, GPay use kiya tha, please check karo.",
    "Refund ka current status kya hai? Mera order ORD728194, payment credit card se ki thi.",
    "size fit nahi hai exchange karna hai, item is Prestige pressure cooker",
    "waise ek baat poochni thi, Mumbai ka weather kaisa hai — just curious",
    "Dabba khola toh cup ke teen tukde mile, replacement bhej do please",
    "oven ki wrnty kitne din tk h? bilkul kaam ni kr rha",
    "aadha rfnd aya h pura ni mila order #991042 ka",
    "Sahi password daal raha hu phir bhi account login nahi ho raha",
    "free gift ke liye is link pe click karo aur daily paise kamao",
    "delivery expected se pehle aa gayi, packing bahut achhi thi thank you!",
    "is product pe koi extra discount ya working coupon code mil sakta hai kya",
)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def rss_mib_tree(root_pid: int) -> float:
    """Measure combined RSS (MiB) of a process and its direct children on macOS/Linux."""
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,rss="],
            text=True,
        )
    except Exception:
        return 0.0
    total_kb = 0
    pids = {root_pid}
    rows = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
    # Two passes capture parent -> child -> grandchild.
    for _ in range(2):
        for pid, ppid, _ in rows:
            if ppid in pids:
                pids.add(pid)
    for pid, _, rss_kb in rows:
        if pid in pids:
            total_kb += rss_kb
    return round(total_kb / 1024.0, 1)


async def wait_ready(base_url: str, timeout: float = 180.0) -> None:
    deadline = time.perf_counter() + timeout
    async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
        while time.perf_counter() < deadline:
            try:
                resp = await client.get("/health/ready")
                if resp.status_code == 200 and resp.json().get("ready"):
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(f"Service at {base_url} did not become ready within {timeout}s")


async def run_load_level(
    base_url: str,
    concurrency: int,
    total_requests: int,
    warmup: int,
) -> dict[str, Any]:
    limits = httpx.Limits(
        max_connections=max(32, concurrency * 4),
        max_keepalive_connections=max(16, concurrency * 2),
    )
    async with httpx.AsyncClient(base_url=base_url, timeout=120.0, limits=limits) as client:
        for i in range(warmup):
            await client.post(
                "/v1/analyze",
                json={"message": SAMPLE_MESSAGES[i % len(SAMPLE_MESSAGES)]},
            )

        queue: asyncio.Queue[int] = asyncio.Queue()
        for i in range(total_requests):
            queue.put_nowait(i)

        latencies_ms: list[float] = []
        server_latencies_ms: list[float] = []
        statuses: Counter[int] = Counter()

        async def worker() -> None:
            while True:
                try:
                    idx = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                msg = SAMPLE_MESSAGES[idx % len(SAMPLE_MESSAGES)]
                t0 = time.perf_counter()
                try:
                    resp = await client.post("/v1/analyze", json={"message": msg})
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    statuses[resp.status_code] += 1
                    if resp.status_code == 200:
                        latencies_ms.append(elapsed_ms)
                        meta = resp.json().get("metadata", {})
                        if "latency_ms" in meta:
                            server_latencies_ms.append(float(meta["latency_ms"]))
                except httpx.HTTPError:
                    statuses[0] += 1
                finally:
                    queue.task_done()

        started = time.perf_counter()
        workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
        await asyncio.gather(*workers)
        wall_s = time.perf_counter() - started

    ok = statuses[200]
    return {
        "concurrency": concurrency,
        "requests": total_requests,
        "ok": ok,
        "http_502": statuses[502],
        "http_503": statuses[503],
        "other_errors": sum(v for k, v in statuses.items() if k not in {200, 502, 503}),
        "wall_seconds": round(wall_s, 3),
        "throughput_rps": round(ok / wall_s, 3) if wall_s > 0 else 0.0,
        "p50_ms": round(percentile(latencies_ms, 50), 1),
        "p95_ms": round(percentile(latencies_ms, 95), 1),
        "p99_ms": round(percentile(latencies_ms, 99), 1),
        "mean_ms": round(statistics.mean(latencies_ms), 1) if latencies_ms else 0.0,
        "server_p50_ms": round(percentile(server_latencies_ms, 50), 1),
        "server_p95_ms": round(percentile(server_latencies_ms, 95), 1),
    }


async def benchmark_config(
    name: str,
    parallel: int,
    context_size: int,
    constrained: bool,
    threads: int,
    concurrencies: list[int],
    requests_per_level: int,
    warmup: int,
    port: int,
    backend_port: int,
    queue_timeout: float,
) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(
        {
            "VAHAAN_PARALLEL": str(parallel),
            "VAHAAN_CONTEXT_SIZE": str(context_size),
            "VAHAAN_THREADS": str(threads),
            "VAHAAN_CONSTRAINED_DECODING": "true" if constrained else "false",
            "VAHAAN_BACKEND_PORT": str(backend_port),
            "VAHAAN_RATE_LIMIT": "10000",
            "VAHAAN_QUEUE_TIMEOUT": str(queue_timeout),
        }
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "vaahan.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        await wait_ready(base_url)
        async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
            version = (await client.get("/v1/version")).json()
        levels = []
        peak_rss = 0.0
        for c in concurrencies:
            n_req = max(requests_per_level, c * 4)
            stats = await run_load_level(
                base_url, c, n_req, warmup=warmup if c == concurrencies[0] else 0
            )
            rss = rss_mib_tree(proc.pid)
            peak_rss = max(peak_rss, rss)
            stats["rss_mib"] = rss
            levels.append(stats)
            print(
                f"[{name}] c={c} ok={stats['ok']}/{stats['requests']} "
                f"502={stats['http_502']} 503={stats['http_503']} "
                f"rps={stats['throughput_rps']:.2f} p50={stats['p50_ms']}ms "
                f"p95={stats['p95_ms']}ms rss={rss}MiB",
                flush=True,
            )
        return {
            "name": name,
            "parallel": parallel,
            "context_size": context_size,
            "threads": threads,
            "constrained_decoding": constrained,
            "queue_timeout_seconds": queue_timeout,
            "version": version,
            "peak_rss_mib": peak_rss,
            "levels": levels,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


async def main_async(args: argparse.Namespace) -> None:
    concurrencies = [int(x) for x in args.concurrencies.split(",")]
    configs = [
        ("parallel_1_constrained", 1, 512, True),
        ("parallel_4_constrained", 4, 2048, True),
        ("parallel_4_unconstrained", 4, 2048, False),
    ]
    results = []
    for idx, (name, parallel, ctx, constrained) in enumerate(configs):
        res = await benchmark_config(
            name=name,
            parallel=parallel,
            context_size=ctx,
            constrained=constrained,
            threads=args.threads,
            concurrencies=concurrencies,
            requests_per_level=args.requests,
            warmup=args.warmup,
            port=args.port + idx * 2,
            backend_port=args.backend_port + idx * 2,
            queue_timeout=args.queue_timeout,
        )
        results.append(res)

    report = {
        "hardware": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "concurrencies": concurrencies,
        "configs": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote serving benchmark report to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrencies", default="1,2,4,8")
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=17860)
    parser.add_argument("--backend-port", type=int, default=18082)
    parser.add_argument("--queue-timeout", type=float, default=30.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/serving_benchmark.json"),
    )
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
