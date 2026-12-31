"""Read-only local load mix with an isolated session per worker."""
import argparse
import asyncio
import csv
import math
import random
import secrets
import time
from collections import Counter
from contextlib import AsyncExitStack
from dataclasses import dataclass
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


GUARD = {"Origin": "http://localhost:5173", "X-CSRF-Guard": "1"}
REFRESH_COOKIE = "__Secure-refresh"
REFRESH_AFTER = 14 * 60  # Access tokens last 15 minutes.


@dataclass
class Session:
    client: httpx.AsyncClient
    auth: dict[str, str]
    refresh_at: float

    async def refresh_if_due(self):
        if time.monotonic() < self.refresh_at:
            return
        # httpx won't automatically send Secure cookies over local HTTP.
        # Only replay this jar's current cookie on the fixed loopback URL.
        cookie = self.client.cookies[REFRESH_COOKIE]
        headers = {**GUARD, "Cookie": f"{REFRESH_COOKIE}={cookie}"}
        response = await self.client.post("auth/refresh", headers=headers)
        response.raise_for_status()
        self.auth = bearer(response)
        self.refresh_at = time.monotonic() + REFRESH_AFTER


def bearer(response):
    return {"Authorization": "Bearer " + response.json()["access_token"]}


async def setup(stack, concurrency):
    sessions = []
    for i in range(concurrency):
        if i:
            # Registration allows 5/min/IP, login 10/min/IP.
            await asyncio.sleep(12.2)
            # Avoid a refresh burst (20/min/IP) after a long setup.
            for session in sessions:
                await session.refresh_if_due()

        client = await stack.enter_async_context(
            httpx.AsyncClient(base_url=BASE, timeout=TIMEOUT, trust_env=False)
        )
        if i == 0:
            response = await client.get(LIST, params={"skip": 0, "limit": 100})
            response.raise_for_status()
            ids = [int(movie["id"]) for movie in response.json()]
            if len(ids) < (5 if concurrency >= 3 else 1):
                raise ValueError("Seed at least five distinct movies before running.")

        stamp = time.time_ns()
        credentials = {"email": f"loadtest-{stamp}@example.com",
                       "password": "Lt9!" + secrets.token_hex(16)}
        response = await client.post("auth/register", headers=GUARD,
                                     json=dict(credentials, username=f"loadtest_{stamp}"))
        response.raise_for_status()
        response = await client.post("auth/login", headers=GUARD, json=credentials)
        response.raise_for_status()
        if REFRESH_COOKIE not in client.cookies:
            raise ValueError("Login did not set the refresh cookie.")
        session = Session(client, bearer(response), time.monotonic() + REFRESH_AFTER)
        sessions.append(session)
        count = (0, random.randint(1, min(4, len(ids))), 5)[i % 3]
        for movie_id in random.sample(ids, count):
            response = await client.post("ratings", headers=session.auth,
                                         json={"movie_id": movie_id, "rating": random.randint(1, 10)})
            response.raise_for_status()
        print(f"Ready {i + 1}/{concurrency}, ratings={count}", flush=True)
    return ids, sessions


async def read(session, ids):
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
            headers = session.auth if route == RECS else None
            response = await session.client.get(path, headers=headers)
        status = str(response.status_code)
        error = not response.is_success
    except (TimeoutError, httpx.TimeoutException):
        status, error = "timeout", True
    except Exception as exc:
        status, error = type(exc).__name__, True
    return Sample(route, status, (time.perf_counter() - start) * 1000, error)


async def run(args):
    async with AsyncExitStack() as stack:
        ids, sessions = await setup(stack, args.concurrency)
        print("Starting measurement", flush=True)
        samples = []
        issued = 0
        start = time.perf_counter()

        async def worker(session):
            nonlocal issued
            while True:
                if args.requests is None:
                    if time.perf_counter() - start >= args.duration:
                        return
                elif issued >= args.requests:
                    return
                # No await between checking and reserving a request.
                issued += 1
                await session.refresh_if_due()
                samples.append(await read(session, ids))

        await asyncio.gather(*(worker(session) for session in sessions))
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
    stop.add_argument("--duration", type=float, default=600, help="seconds (default 600)")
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
        raise SystemExit(f"Load test failed: {exc}") from exc
    report(samples, elapsed)
    if args.csv:
        with open(args.csv, "x", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(Sample._fields)
            writer.writerows(samples)


if __name__ == "__main__":
    main()
