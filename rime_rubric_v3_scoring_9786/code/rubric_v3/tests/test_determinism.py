"""Two runs give identical numbers; timestamps never change hashes."""
import json

from configs import paths
from tests._harness import run, temp_out

DEMO_PREDS = paths.REPO_ROOT / "examples" / "demo_preds"


def _once(ts):
    temp_out()
    from scripts import build_gt
    from scoring import runner
    h = build_gt.main(["--timestamp", ts])
    res = runner.run(preds_dir=DEMO_PREDS)
    return h, json.dumps(res, sort_keys=True, default=str)


def test_two_runs_identical():
    h1, r1 = _once("2026-01-01T00:00:00Z")
    h2, r2 = _once("2027-06-30T12:34:56Z")
    assert h1["overlay_hash"] == h2["overlay_hash"]
    assert h1["config_hash"] == h2["config_hash"]
    assert r1 == r2


def test_cached_rescore_identical():
    temp_out()
    from scripts import build_gt
    from scoring import runner
    build_gt.main(["--timestamp", "2026-01-01T00:00:00Z"])
    a = json.dumps(runner.run(preds_dir=DEMO_PREDS), sort_keys=True, default=str)
    b = json.dumps(runner.run(preds_dir=DEMO_PREDS), sort_keys=True, default=str)   # judge cache hit
    assert a == b


if __name__ == "__main__":
    run(globals())
