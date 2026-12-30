"""Read-only local load mix after one registration and login per run."""
import argparse
import asyncio
import csv
import math
import random
import secrets
import time
from collections import Counter
from typing import NamedTuple

import httpx

BASE = "http://localhost:8000/api/v1/"
LIST, DETAIL, TREND, RECS = ROUTES = ("movies", "movies/{id}", "trending", "recommendations")
TIMEOUT = 10


class Sample(NamedTuple):
    endpoint: str
    status: str
    latency_ms: float
    error: bool


async def setup(client):
    response = await client.get(LIST, params={"skip": 0, "limit": 100})
    response.raise_for_status()
    ids = [int(movie["id"]) for movie in response.json()]
    if not ids:
        raise ValueError("Seed the local movie catalog before running.")

    stamp = time.time_ns()
    email = f"loadtest-{stamp}@example.com"
    credentials = {"email": email, "password": "Lt9!" + secrets.token_hex(16)}
    print(f"Registering {email}", flush=True)
    response = await client.post("auth/register", json=dict(credentials, username=f"loadtest_{stamp}"))
    response.raise_for_status()
    response = await client.post("auth/login", json=credentials)
    response.raise_for_status()
    return ids, {"Authorization": "Bearer " + response.json()["access_token"]}


async def read(client, ids, auth):
    route = random.choices(ROUTES, weights=(35, 35, 20, 10))[0]
    path = route
    if route == LIST:
        page = random.randrange(math.ceil(len(ids) / 20))
        path = f"movies?skip={page * 20}&limit=20"
    elif route == DETAIL:
        path = route.format(id=random.choice(ids))

    start = time.perf_counter()
    try:
        async with asyncio.timeout(TIMEOUT):
            response = await client.get(path, headers=auth if route == RECS else None)
        status = str(response.status_code)
        error = not response.is_success
    except (TimeoutError, httpx.TimeoutException):
        status, error = "timeout", True
    except Exception as exc:
        status, error = type(exc).__name__, True
    return Sample(route, status, (time.perf_counter() - start) * 1000, error)


async def run(args):
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=BASE, limits=limits, timeout=TIMEOUT, trust_env=False) as client:
        ids, auth = await setup(client)
        samples = []
        issued = 0
        start = time.perf_counter()

        async def worker():
            nonlocal issued
            while True:
                if args.requests is None:
                    if time.perf_counter() - start >= args.duration:
                        return
                elif issued >= args.requests:
                    return
                # No await between checking and reserving a request.
                issued += 1
                samples.append(await read(client, ids, auth))

        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        return samples, time.perf_counter() - start


def percentile(ordered, p):
    if not ordered:
        return "-"
    return f"{ordered[math.ceil(len(ordered) * p / 100) - 1]:.2f}"


def report(samples, elapsed):
    print(f"Measured {elapsed:.3f}s including drain. Latencies in ms. Errors include 429.")
    print("Endpoint           Total     Req/s   Error%    429   Other   Other%       p50       p95       p99       max   2xx-p95")
    for name in ("Overall", *ROUTES):
        rows = samples if name == "Overall" else [r for r in samples if r.endpoint == name]
        n = len(rows)
        if not n:
            print(f"{name:<18}     0")
            continue
        limited = sum(r.status == "429" for r in rows)
        errors = sum(r.error for r in rows)
        other = errors - limited
        times = sorted(r.latency_ms for r in rows)
        ok = sorted(r.latency_ms for r in rows if not r.error)
        values = [percentile(times, p) for p in (50, 95, 99, 100)] + [percentile(ok, 95)]
        print(f"{name:<18}{n:6} {n/elapsed:9.2f} {100*errors/n:8.3f} {limited:6} {other:7} "
              f"{100*other/n:8.3f}" + "".join(f"{v:>10}" for v in values))
    print("Status counts", dict(Counter(r.status for r in samples)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=20)
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--duration", type=float, default=30, help="seconds (default 30)")
    stop.add_argument("--requests", type=int, help="total across all workers")
    parser.add_argument("--csv", help="new file for measured requests")
    args = parser.parse_args()
    if (args.concurrency < 1 or not math.isfinite(args.duration) or args.duration <= 0
            or (args.requests is not None and args.requests < 1)):
        parser.error("Use positive finite values.")
    print(f"{BASE} concurrency={args.concurrency} duration={args.duration if args.requests is None else '-'} "
          f"requests={args.requests or '-'}")
    print("Expect 429s above 60 recommendations/user/60s. Register/login limits per IP are 5/10 per 60s.")
    print("Trending cache misses may call TMDB. Setup is excluded from measurements.")
    try:
        samples, elapsed = asyncio.run(run(args))
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Setup failed: {exc}") from exc
    report(samples, elapsed)
    if args.csv:
        with open(args.csv, "x", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(Sample._fields)
            writer.writerows(samples)


if __name__ == "__main__":
    main()
