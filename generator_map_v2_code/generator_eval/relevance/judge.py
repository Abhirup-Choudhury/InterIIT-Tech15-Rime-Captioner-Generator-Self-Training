"""The audio LLM judge (SPEC 13): one call per judged sample, for its judge-routed checks and the four fixed
natural-speech questions. Static prompt; the user part carries the audio, the text and the checks, never measurements."""
import functools
import hashlib
import json
from pathlib import Path

import numpy as np

from core import llm, settings
from core.schema import CheckResult
from relevance.checks import target_of
from vendors import describe_clip

ANSWER = {"yes": True, "no": False, "cannot_tell": None}
CHECK_FIELDS = ("item_type", "atomic_id", "label", "value", "unit", "start", "end")
FIXED_NAMES = ("no_artefacts", "one_voice", "natural_timing", "events_real")
FIXED_ATOMICS = [{"check_id": f"fixed.{n}", "atomic_id": n, "item_type": "fixed", "label": n} for n in FIXED_NAMES]


@functools.cache
def prompt() -> str:
    return settings.JUDGE_PROMPT.read_text(encoding="utf-8")


def prompt_version() -> str:
    return hashlib.sha256(prompt().encode()).hexdigest()[:12]


def user_message(text: str, checks: list[dict]) -> str:
    """The intended text and the checks as {id, item_type, atomic_id, label, value, unit, start, end}."""
    rows = [{"id": a["check_id"], **{k: a[k] for k in CHECK_FIELDS if a.get(k) is not None}} for a in checks]
    return json.dumps({"text": text, "checks": rows}, ensure_ascii=False)


def _result(a: dict, met: bool | None, note: str | None, route: str = "judge") -> CheckResult:
    return CheckResult(check_id=a["check_id"], atomic_id=a["atomic_id"], item_type=a["item_type"], route=route,
                       met=met, target=target_of(a), note=note)


def parse_answers(reply: dict | None) -> dict[str, dict]:
    """check id -> {"answer", "why"} from a judge reply. The four fixed answers are read from the "checks" list and,
    when absent there, from top-level "fixed.<name>" keys (a plain string or an {"answer"} object): the local 7B judge
    writes them there, and ignoring them made every fixed check 'undecided' (found 11 Nov 2026)."""
    reply = reply or {}
    answers = {str(c["id"]): c for c in reply.get("checks") or [] if isinstance(c, dict) and "id" in c}
    for key, v in reply.items():
        if isinstance(key, str) and key.startswith("fixed.") and key not in answers:
            if isinstance(v, dict):
                answers[key] = {"answer": v.get("answer", ""), "why": v.get("why")}
            elif isinstance(v, str):
                answers[key] = {"answer": v, "why": None}
    return answers


def judge_sample(y16k: np.ndarray, text: str, checks: list[dict], cache: llm.LocalCache, budget: llm.Budget,
                 raw_log: Path, repeat: int = 0) -> tuple[list[CheckResult], bool]:
    """(results for the judge-routed atomics in `checks`, then the four fixed.<name> answers; whether the reply came
    from the cache). yes -> met, no -> not met, cannot_tell -> None. `repeat` > 0 asks again instead of using the
    cache (pilot)."""
    user = user_message(text, checks)
    audio = describe_clip.wav_b64(y16k)
    key = llm.cache_key(llm.model_of("judge"), prompt_version(), hashlib.sha256(audio.encode()).hexdigest(),
                        [user, repeat])
    cached = cache.get(key) is not None
    reply = llm.cached_call("judge", prompt(), user, audio, key, cache, budget, raw_log)
    answers = parse_answers(reply)
    out = []
    for a in [*checks, *FIXED_ATOMICS]:
        c = answers.get(a["check_id"])
        if reply is None:
            out.append(_result(a, None, "judge call failed"))
        elif c is None:
            out.append(_result(a, None, "judge gave no answer"))
        else:
            ans = str(c.get("answer", "")).strip().lower()
            out.append(_result(a, ANSWER.get(ans), c.get("why") if ans in ANSWER else f"unreadable answer {ans!r}"))
    return out, cached


def broken_results(checks: list[dict]) -> list[CheckResult]:
    """A broken sample (SPEC 8) is not sent to the judge: its judge checks are not met, route none."""
    return [_result(a, False, "broken sample: not judged", route="none") for a in checks]
