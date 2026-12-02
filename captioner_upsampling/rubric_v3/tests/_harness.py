"""Tiny test harness: every test module runs as `python -m tests.<name>` (no pytest needed)
and is also pytest-compatible (plain test_* functions with asserts)."""
import sys
import tempfile
import traceback
from pathlib import Path

from configs import paths


def run(module_globals):
    tests = [(n, f) for n, f in sorted(module_globals.items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok   {name}")
        except Exception:
            failed += 1
            print(f"  FAIL {name}")
            traceback.print_exc()
    print(f"{module_globals.get('__name__')}: {len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


def temp_out():
    """Point every generated artifact at a fresh temp dir (keeps the repo clean)."""
    d = Path(tempfile.mkdtemp(prefix="bench_"))
    paths.OUT_ROOT = d
    paths.RUBRIC_FILE = d / "rubrics_v3.jsonl"
    paths.OVERLAY_FILE = d / "truth_overrides.jsonl"
    paths.PLANTED_FILE = d / "planted_v3.jsonl"
    paths.CACHE_DIR = d / "cache"
    paths.CLAIMS_DIR = d / "claims"
    paths.RESULTS_DIR = d / "results"
    paths.CALIBRATION_FILE = d / "verifier_calibration.json"
    return d


def fact(atom, values=None, numbers=None, start=None, end=None, polarity="present", level=None,
         count=None, note="", c=1.0, fid=None):
    from scoring import typemap
    from scoring.truth import _c
    values = values or []
    t, fam = typemap.type_and_family(atom, values[0] if values else None, polarity, note)
    from configs import rubric_config as RC
    kind = "ordinary"
    if typemap.is_other_family(fam):
        kind = "other"
    elif polarity == "absent":
        kind = "item_absence" if (fam in RC.ITEM_ABSENCE or atom in RC.ITEM_ABSENCE) else "feature_absence"
    return {"fact_id": fid or f"t#{atom}{values}{start}{count}", "clip_id": "t", "atom": atom, "values": values,
            "numbers": numbers or [], "start": start, "end": end, "polarity": polarity, "level": level,
            "count": count, "note": note, "type": t, "family": fam, "kind": kind, "origin": "test",
            "rule_id": "test", "c": _c(c, c, c), "unverified": False, "evidence": ""}


def clip(facts, duration=10.0):
    for i, f in enumerate(facts):
        f["fact_id"] = f"t#{i:03d}"
    return {"clip_id": "t", "duration": duration, "facts": facts, "log": {}}


def claim(atom, **kw):
    c = {"atom": atom, "evidence": kw.pop("evidence", "e")}
    c.update(kw)
    return c
