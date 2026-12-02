"""End-to-end on the synthetic demo set: controls, 'not run', rubric refusal, no per-model code."""
import re
from pathlib import Path

from configs import paths
from configs import rubric_config as RC
from tests._harness import run, temp_out

DEMO_PREDS = paths.REPO_ROOT / "examples" / "demo_preds"


def _build_and_run():
    temp_out()
    from scripts import build_gt
    from scoring import runner
    build_gt.main(["--timestamp", "2026-01-01T00:00:00Z"])
    return runner.run(preds_dir=DEMO_PREDS)


def test_controls_and_not_run():
    res = _build_and_run()
    m = res["models"]
    assert round(m["control:empty"]["policies"]["default"]["score"], 2) == 0.0
    assert round(m["control:generic"]["policies"]["default"]["score"], 2) == 0.0
    assert m["control:golden"]["policies"]["default"]["score"] >= RC.CONTROLS["golden"]["min_ok"]
    assert m["demo_failed"]["status"].startswith("not run")
    assert m["demo_textonly"]["status"].startswith("not run")      # no converter here -> not run, never 0
    assert m["demo_good"]["policies"]["default"]["score"] > m["demo_mid"]["policies"]["default"]["score"]
    for pol in ("strict", "default", "lenient", "default_strict"):
        assert pol in m["demo_good"]["policies"]
    st = res["stamps"]
    assert st["config_hash"] == RC.config_hash() and st["overlay_hash"]


def test_rubric_mismatch_refused():
    _build_and_run()
    from scoring import runner
    old = RC.SPAN_PAD_S
    try:
        RC.SPAN_PAD_S = 0.3
        try:
            runner.run(preds_dir=DEMO_PREDS)
            raise AssertionError("scorer accepted a rubric built with another config")
        except runner.RubricMismatch:
            pass
    finally:
        RC.SPAN_PAD_S = old


def test_report_renders():
    res = _build_and_run()
    from scoring import report
    md = report.render(res)
    for must in ("config_hash", "overlay_hash", "Controls", "Per-type", "Diagnostics", "Ranking stability",
                 "Truth diagnostics", "Open items"):
        assert must in md, must


def test_no_per_model_code_path():
    """Acceptance check: the scorer never branches on a model name."""
    names = ["qwen", "gemini", "gpt", "whisper", "omni", "flamingo", "demo_good", "demo_mid"]
    for p in (paths.REPO_ROOT / "scoring").glob("*.py"):
        text = Path(p).read_text(encoding="utf-8").lower()
        code = "\n".join(l for l in text.splitlines() if not l.strip().startswith("#"))
        code = re.sub(r'""".*?"""', "", code, flags=re.S)
        for n in names:
            if p.name == "judge.py" and n == "qwen":
                continue  # judge model path/docs only, not a per-captioner branch
            assert n not in code, f"{p.name} mentions {n}"


if __name__ == "__main__":
    run(globals())
