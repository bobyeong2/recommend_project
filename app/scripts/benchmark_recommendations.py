"""Run with docker compose exec -T app python -m app.scripts.benchmark_recommendations."""

import asyncio
from contextlib import AsyncExitStack
from statistics import median
from time import perf_counter
from unittest.mock import patch

from sqlalchemy import func, select

from app.api.v1.endpoints import recommendations as endpoint
from app.core.database import AsyncSessionLocal, engine
from app.models.user_rating import UserRating


async def measure(rec, user_id):
    times = {}

    async with AsyncSessionLocal() as db, AsyncExitStack() as stack:
        candidates = endpoint.get_hybrid_candidates

        async def timed_candidates(session, rated_ids):
            start = perf_counter()
            ids, scores = await candidates(session, rated_ids)
            times["candidate+scores query"] = perf_counter() - start
            times["count"] = len(ids)
            return ids, scores

        def instrument(obj, name, sync=None):
            original = getattr(obj, name)

            def timed(*args, **kwargs):
                if sync:
                    sync()
                start = perf_counter()
                result = original(*args, **kwargs)
                if sync:
                    sync()
                times[name] = times.get(name, 0) + perf_counter() - start
                return result

            stack.enter_context(patch.object(obj, name, timed))

        stack.enter_context(patch.object(endpoint, "get_hybrid_candidates", timed_candidates))
        for name in ("predict", "recommend_hybrid", "apply_mmr_diversity"):
            instrument(rec, name)
        if not rec._skip_model:
            import torch

            sync = torch.cuda.synchronize if rec.device.type == "cuda" else None
            instrument(rec.model, "forward", sync)

        start = perf_counter()
        result = await endpoint._generate_recommendations(db, user_id, 10, True)
        times["total"] = perf_counter() - start

    if result["strategy"] != "hybrid" or not result["recommendations"]:
        raise RuntimeError("Expected non-empty hybrid results")
    times["hybrid excluding forward"] = times["recommend_hybrid"] - times.get("forward", 0)
    times["hybrid excluding predict"] = times["recommend_hybrid"] - times["predict"]
    ranking = [(r["movie_id"], r["predicted_rating"]) for r in result["recommendations"]]
    return times.pop("count"), ranking, times


async def main():
    try:
        rec = endpoint.get_recommender()
        print(f"SKIP_MODEL_LOAD={rec._skip_model}, device={getattr(rec, 'device', None)}")
        async with AsyncSessionLocal() as db:
            users = await db.scalars(
                select(UserRating.user_id)
                .group_by(UserRating.user_id)
                .having(func.count() >= 5)
                .order_by(UserRating.user_id)
            )
            user_id = next((uid for uid in users if rec.has_user_embedding(uid)), None)
        if user_id is None:
            raise RuntimeError("No eligible hybrid user with at least five ratings")

        samples = []
        for _ in range(7):
            count, ranking, times = await measure(rec, user_id)
            if not samples:
                print(f"user={user_id}, candidates={count}, top 10={ranking}")
                baseline = count, ranking
            elif baseline != (count, ranking):
                print(f"WARNING: results changed, candidates={count}, ranking={ranking}")
            samples.append(times)

        print("Milliseconds, 7 calls including first use. Nested phases overlap.")
        print(f"{'phase':30} {'min':>10} {'median':>10} {'max':>10}")
        for phase in dict.fromkeys(key for sample in samples for key in sample):
            values = [sample[phase] * 1000 for sample in samples if phase in sample]
            print(f"{phase:30} {min(values):10.2f} {median(values):10.2f} {max(values):10.2f}")
        for phase in ("forward", "apply_mmr_diversity"):
            calls = sum(phase in sample for sample in samples)
            if calls != len(samples):
                print(f"{phase} executed in {calls}/{len(samples)} calls")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
