"""Unit tests of the trainer's non-GPU parts: config, API examiner client, gradient exchange, scorer failures, pool."""
import asyncio
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rime_grpo.examiner import api_client as AC  # noqa: E402
from rime_grpo.rewards.scorer import RewardScorer  # noqa: E402
from rime_grpo.train import config as C  # noqa: E402
from rime_grpo.train.comm import Comm  # noqa: E402
from rime_grpo.train.loop import lr_at, plan_steps, share_of_rank  # noqa: E402

QS = [{"qid": "q1", "passage": "Who?", "options": dict.fromkeys("ABCDE", "x"), "answer": "A"},
      {"qid": "q2", "passage": "What?", "options": dict.fromkeys("ABCDE", "x"), "answer": "B"}]
AN = [{"aid": "a1", "event": "first pause", "start": 1.0, "end": 2.0, "kind": "interval"}]
GOOD = json.dumps({"evidence": {"q1": "", "q2": ""}, "answers": {"q1": "A", "q2": "E"},
                   "times": {"a1": {"start": 1.0, "end": 2.0}}})


# ---- config ---------------------------------------------------------------------------------------------------------
def test_config_overrides_and_types():
    cfg = C.build("ada2x48", None, ["rollout.G=4", "train.lr=2e-5", "log.verbose=true"], {"data.limit": 64})
    assert cfg["rollout"]["G"] == 4 and isinstance(cfg["rollout"]["G"], int)
    assert cfg["train"]["lr"] == 2e-5 and isinstance(cfg["train"]["lr"], float)
    assert cfg["log"]["verbose"] is True and cfg["data"]["limit"] == 64
    assert set(C.diff(cfg)) >= {"rollout.G", "train.lr", "data.limit", "log.verbose"}


@pytest.mark.parametrize("bad", ["train.lrr=1", "rollout.G=1", "rollout.G=2.5", "reward.tau2=100", "data.sample=5k",
                                 "train.clips_per_step=7", "nokey", "train=3"])
def test_config_rejects(bad):
    with pytest.raises(C.ConfigError):
        C.build("ada2x48", None, [bad])


def test_config_experiment_file(tmp_path):
    (tmp_path / "a.yaml").write_text("rollout:\n  G: 4\ntrain:\n  beta: 0.0\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\ntrain:\n  lr: 3.0e-5\n")
    cfg = C.build("ada2x48", str(tmp_path / "b.yaml"))
    assert (cfg["rollout"]["G"], cfg["train"]["beta"], cfg["train"]["lr"]) == (4, 0.0, 3e-5)
    C.save(cfg, tmp_path / "r.yaml")
    assert C.load_resolved(tmp_path / "r.yaml") == cfg


# ---- schedule / batching ---------------------------------------------------------------------------------------------
def test_plan_and_split():
    steps = plan_steps(100, 16, 2, 0, seed=1)
    assert len(steps) == 12 and all(len(s) == 16 for s in steps)
    assert len({i for s in steps[:6] for i in s}) == 96                       # no clip twice within an epoch
    assert plan_steps(100, 16, 2, 5, seed=1) == steps[:5] and plan_steps(100, 16, 2, 0, seed=1) == steps
    clips = [{"clip_id": f"c{i}", "duration_s": 10 + i} for i in range(16)]
    a, b = share_of_rank(clips, 0, 2), share_of_rank(clips, 1, 2)
    assert len(a) == len(b) == 8 and not {c["clip_id"] for c in a} & {c["clip_id"] for c in b}
    assert abs(sum(c["duration_s"] for c in a) - sum(c["duration_s"] for c in b)) <= 8
    assert lr_at(0, 100, 1e-5, 0.03, "cosine") < lr_at(2, 100, 1e-5, 0.03, "cosine") == 1e-5
    assert lr_at(99, 100, 1e-5, 0.03, "cosine") < 1e-7 and lr_at(50, 100, 1e-5, 0.0, "constant") == 1e-5


# ---- API examiner ---------------------------------------------------------------------------------------------------
def _reply(text, cached=0, cost=0.0001):
    usage = SimpleNamespace(prompt_tokens=4000, completion_tokens=400, model_extra={"cost": cost},
                            prompt_tokens_details=SimpleNamespace(cached_tokens=cached, cache_write_tokens=0))
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _err(status, headers=None):
    import httpx
    import openai
    resp = httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", "http://x"))
    cls = openai.RateLimitError if status == 429 else openai.APIStatusError
    return cls("x", response=resp, body=None)


def _examiner(script, **kw):
    """`script(n, in_flight)` -> reply text or an exception, for the n-th HTTP attempt."""
    ex = AC.ApiExaminer(api_key="test", backoff_base_s=0.01, backoff_max_s=0.05, **kw)
    st = {"n": 0, "in_flight": 0, "max_in_flight": 0, "seen_messages": []}

    async def create(**req):
        st["n"] += 1
        st["in_flight"] += 1
        st["max_in_flight"] = max(st["max_in_flight"], st["in_flight"])
        st["seen_messages"].append(req["messages"])
        st["extra"] = req["extra_body"]
        try:
            await asyncio.sleep(0.01)
            out = script(st["n"], st["in_flight"])
            if isinstance(out, Exception):
                raise out
            return out
        finally:
            st["in_flight"] -= 1
    ex.client.chat.completions.create = create
    return ex, st


def test_api_ok_cache_marker_and_provider_pin():
    ex, st = _examiner(lambda n, f: _reply(GOOD, cached=2978))
    letters, spans = asyncio.run(ex.score("cap", QS, AN))
    assert letters == {"q1": "A", "q2": "E"} and spans["a1"] == {"start": 1.0, "end": 2.0}
    sys_msg = st["seen_messages"][0][0]["content"]
    assert isinstance(sys_msg, list) and sys_msg[0]["cache_control"] == {"type": "ephemeral"}
    assert st["extra"]["provider"] == {"order": ["alibaba"], "allow_fallbacks": False}
    assert st["extra"]["reasoning"] == {"enabled": False}
    s = ex.stats.snapshot()
    assert s["calls"] == 1 and s["cached_share"] > 0.7 and s["cost_usd"] == pytest.approx(0.0001)


def test_api_retries_429_then_succeeds_and_backs_off_concurrency():
    ex, st = _examiner(lambda n, f: _err(429, {"retry-after": "0.05"}) if n <= 2 else _reply(GOOD), concurrency=16)
    asyncio.run(ex.score("cap", QS, AN))
    s = ex.stats.snapshot()
    assert s["rate_limited"] == 2 and s["retries"] == 2 and s["calls"] == 1 and s["failures"] == 0
    assert s["concurrency_min_seen"] == 4                                     # 16 -> 8 -> 4 (the floor)


def test_api_bad_json_and_missing_answers_are_retried():
    replies = ["not json", json.dumps({"answers": {"q1": "A"}, "times": {}}), GOOD]
    ex, st = _examiner(lambda n, f: _reply(replies[n - 1]))
    asyncio.run(ex.score("cap", QS, AN))
    assert ex.stats.bad_output == 2 and ex.stats.calls == 1


def test_api_gives_up_and_raises():
    ex, st = _examiner(lambda n, f: _err(503), max_retries=2)
    with pytest.raises(AC.ExaminerError):
        asyncio.run(ex.score("cap", QS, AN))
    assert st["n"] == 3 and ex.stats.failures == 1 and ex.limiter.in_flight == 0


def test_api_auth_error_is_not_retried():
    ex, st = _examiner(lambda n, f: _err(401))
    with pytest.raises(AC.ExaminerError):
        asyncio.run(ex.score("cap", QS, AN))
    assert st["n"] == 1


def test_api_concurrency_cap_and_warmup_goes_first():
    ex, st = _examiner(lambda n, f: _reply(GOOD), concurrency=5)
    first_alone = {}

    def script(n, in_flight):
        if n == 1:
            first_alone["in_flight"] = in_flight
        return _reply(GOOD)
    ex, st = _examiner(script, concurrency=5)

    async def many():
        return await asyncio.gather(*(ex.score(f"cap {i}", QS, AN) for i in range(40)))
    out = asyncio.run(many())
    assert len(out) == 40 and st["max_in_flight"] <= 5 and ex.limiter.in_flight == 0
    assert first_alone["in_flight"] == 1 and ex.stats.warmups == 1           # one call wrote the cache alone
    assert st["max_in_flight"] == 5                                           # the rest ran in parallel


def test_api_rpm_cap_spaces_calls():
    ex, st = _examiner(lambda n, f: _reply(GOOD), concurrency=8, rpm=600, cache=False)   # 10 per second
    ex.limiter.tokens = 1.0

    async def many():
        t0 = time.perf_counter()
        await asyncio.gather(*(ex.score(f"c{i}", QS, AN) for i in range(6)))
        return time.perf_counter() - t0
    assert asyncio.run(many()) >= 0.4                                         # 5 more tokens at 10/s


# ---- scorer failure policy ------------------------------------------------------------------------------------------
def test_scorer_marks_failed_captions():
    class Ex:
        last_error = "boom"

        async def score(self, caption, questions, anchors, per_question=False):
            if "bad" in caption:
                raise AC.ExaminerError("down")
            return ({} if "empty" in caption else {"q1": "A", "q2": "B"}), {"a1": {"start": 1.0, "end": 2.0}}
    sc = RewardScorer({"c": QS}, {"c": {"anchors": AN, "duration_s": 10.0}}, Ex())
    ok, bad, empty = asyncio.run(sc.score_async(["c", "c", "c"], ["fine", "bad one", "empty reply"]))
    assert not ok.failed and ok.esr == 1.0 and ok.ectr == 1.0
    assert bad.failed and "down" in bad.error and empty.failed


# ---- gradient exchange ----------------------------------------------------------------------------------------------
def _rank(rank, world, addr, key, q):
    c = Comm(rank, world, addr, key, timeout_s=30)
    out = []
    for step in range(3):
        objs, tot = c.reduce({"rank": rank, "n": rank + 1 + step}, np.full(1000, rank + 1.0, dtype=np.float32) * (step + 1))
        o2, none = c.reduce({"checksum": 7.0})
        out.append(([o["rank"] for o in objs], sum(o["n"] for o in objs), float(tot[0]), float(tot.sum()), none is None,
                    len(o2)))
    c.close()
    q.put((rank, out))


def test_comm_reduce_three_ranks(tmp_path):
    ctx = mp.get_context("spawn")
    q, addr, key = ctx.Queue(), str(tmp_path / "s.sock"), os.urandom(8)
    ps = [ctx.Process(target=_rank, args=(r, 3, addr, key, q)) for r in range(3)]
    [p.start() for p in ps]
    res = dict(q.get(timeout=60) for _ in ps)
    [p.join(10) for p in ps]
    assert res[0] == res[1] == res[2]
    for step, (ranks, n, first, total, none, k) in enumerate(res[0]):
        assert ranks == [0, 1, 2] and n == 6 + 3 * step and first == 6.0 * (step + 1) and total == 6000.0 * (step + 1)
        assert none and k == 3


def test_comm_single_process():
    c = Comm(0, 1, "unused", b"k")
    objs, tot = c.reduce({"a": 1}, np.ones(4, dtype=np.float32))
    assert objs == [{"a": 1}] and tot.sum() == 4


# ---- data selection (needs the pools built by `./train --prepare-only`; skipped otherwise) -----------------------------
@pytest.mark.parametrize("sample,used", [("10k", 9415), ("20k", 21045)])
def test_selection_rule(sample, used):
    from rime_grpo.train import data as D
    if not (D.POOLS / sample / "pool.jsonl").is_file() or not (D.POOLS / "20k" / "pool.jsonl").is_file():
        pytest.skip("pools not built")
    cfg = C.build("ada2x48", None, [f"data.sample={sample}", "data.limit=200"])
    train, evalc, rep = D.select(cfg)
    assert rep["used"] == used and len(train) == 200 and len(evalc) == 64
    assert all(c["questions"] and len(c["questions"]) == 15 for c in train + evalc)      # no clip without QA
    assert not {c["clip_id"] for c in train} & {c["clip_id"] for c in evalc}             # eval is held out
    assert not {c["clip_id"] for c in train + evalc} & D.dev_clip_ids()                  # no round-1 dev clip
    assert sum(v for k, v in rep["skipped"].items() if k.startswith("no_qa")) == {"10k": 273, "20k": 494}[sample]
    again, _, _ = D.select(cfg)
    assert [c["clip_id"] for c in again] == [c["clip_id"] for c in train]                # deterministic
    full, ev_full, _ = D.select(C.build("ada2x48", None, [f"data.sample={sample}"]))
    assert len(full) == (used if sample == "10k" else used - 64)                         # 10k keeps all its clips
    with_anchor, _, _ = D.select(C.build("ada2x48", None, [f"data.sample={sample}", "data.require_anchors=true"]))
    assert all(c["anchors"]["anchors"] for c in with_anchor) and len(with_anchor) < len(full)
