#!/usr/bin/env python
"""How long does the provider keep the explicitly cached system prompt? Calls the API examiner after idle gaps.

Each call both reads (if the cache is alive) and refreshes it, so every gap is measured from the previous call.
Run:  .venv/bin/python bench/cache_ttl_probe.py 240 290        (idle seconds; ~$0.0002 per call)
"""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.examiner.api_client import ApiExaminer  # noqa: E402
from rime_grpo.train.data import read_jsonl  # noqa: E402


async def main(gaps):
    clips = read_jsonl(ROOT / "data" / "pools" / "10k" / "pool.jsonl")[:len(gaps) + 1]
    # prompt v3, not the v4 that training uses: a training run in parallel would otherwise keep the cache warm
    ex = ApiExaminer(prompt_version="v3", warmup_after_s=1e9)
    out = []
    for i, gap in enumerate([0] + gaps):
        if gap:
            await asyncio.sleep(gap)
        before = ex.stats.snapshot()
        c = clips[i]
        await ex.score(f"{c['language'].capitalize()} speech.", c["questions"], c["anchors"]["anchors"])
        s = ex.stats.snapshot()
        row = {"idle_s": gap, "cached_tokens": s["cached_tokens"] - before["cached_tokens"],
               "cache_write_tokens": s["cache_write_tokens"] - before["cache_write_tokens"],
               "cost_usd": round(s["cost_usd"] - before["cost_usd"], 6), "at": time.strftime("%H:%M:%S")}
        row["cache_alive"] = row["cached_tokens"] > 0
        out.append(row)
        print(json.dumps(row), flush=True)
    await ex.close()
    (ROOT / "runs" / "bench" / "cache_ttl").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "runs" / "bench" / "cache_ttl" / "probe.jsonl", "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    asyncio.run(main([int(x) for x in sys.argv[1:]] or [240, 290]))
