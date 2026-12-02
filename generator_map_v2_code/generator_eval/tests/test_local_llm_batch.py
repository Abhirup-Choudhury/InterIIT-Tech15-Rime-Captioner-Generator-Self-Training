"""The judge batcher: many threads call generate(); one thread answers them in batches, every caller gets its own reply."""
import threading

from core import local_llm, settings


def test_batcher_answers_every_caller_with_its_own_reply(monkeypatch):
    sizes = []

    def fake_group(m, reqs):
        sizes.append(len(reqs))
        for r in reqs:
            r.result = (f"reply:{r.user}", 5, 3)

    monkeypatch.setattr(local_llm, "_load", lambda: {})
    monkeypatch.setattr(local_llm, "_run_group", fake_group)
    monkeypatch.setattr(local_llm, "decode_wav", lambda b: None)
    monkeypatch.setattr(settings, "LOCAL_LLM_BATCH", 4)
    monkeypatch.setattr(settings, "LOCAL_LLM_BATCH_WAIT", 0.2)
    out = {}

    def work(i):
        out[i] = local_llm.generate("sys", f"u{i}", None, 100)[0]

    ts = [threading.Thread(target=work, args=(i,)) for i in range(10)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert out == {i: f"reply:u{i}" for i in range(10)}
    assert max(sizes) <= 4 and sum(sizes) == 10 and max(sizes) > 1
