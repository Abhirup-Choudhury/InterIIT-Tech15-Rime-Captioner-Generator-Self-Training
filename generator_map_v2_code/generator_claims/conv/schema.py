"""One output format for every converter: the claims JSON the scorer and the DSP renderer read (gold claims_json).

A converter produces the converter prompt's raw format, {"claims": [{"id", "label", "value", "unit", "start", "end"}]},
and this module turns it into claims_json with generator_eval's own validator (describe_clip.to_structured + dump):
ids outside the registry are rejected, units are normalised, a value whose number appears nowhere in the description is
reported. Every problem is kept and counted; nothing is silently dropped here.

The number-grounding rule (`grounded`): a claim whose value, start or end has a number that appears nowhere in the
description (written-out numbers such as "four" count) is an invention. The renderer would act on a number the
description never stated, so such claims are removed before rendering, and every removal is counted."""
import re

from . import paths  # noqa: F401  (sys.path)

LANGUAGE_NAME = {"hi": "hindi", "ta": "tamil", "hindi": "hindi", "tamil": "tamil"}
NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "single": 1, "half": 0.5,
             "octave": 12}


def dsp_ids() -> dict:
    """atomic_id -> DSP group, for the claims the renderer can act on (generator_dsp's own table)."""
    from dsp.targets import GROUPS
    return {a: g for g, ids in GROUPS.items() for a in ids}


def structure(description: str, raw: dict | None, text: str, language: str) -> tuple[dict, list[str]]:
    """raw converter output -> (claims_json, problems), exactly as generator_eval's converter does it (gender unknown:
    a generator does not get the speaker's metadata, only the description)."""
    from vendors import describe_clip as dc
    d, problems = dc.to_structured(description, raw, text, language=LANGUAGE_NAME.get(language, language), gender=None)
    return dc.dump(d), problems


def flatten(claims_json: dict) -> list[dict]:
    from relevance.claims import flatten as fl
    return fl(claims_json)


def desc_numbers(description: str) -> set[float]:
    nums = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", description)}
    low = description.lower()
    nums |= {float(n) for w, n in NUM_WORDS.items() if re.search(rf"\b{w}\b", low)}
    return nums


def claim_numbers(a: dict) -> list[float]:
    out = []
    v = a.get("value")
    if v is not None:
        out += [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(v))]
    for k in ("start", "end"):
        if a.get(k) is not None:
            out.append(float(a[k]))
    return out


def grounded(atomics: list[dict], description: str) -> tuple[list[dict], list[dict]]:
    """(kept, removed): an atomic is removed when one of its numbers (value, start, end) is not in the description."""
    nums = desc_numbers(description)
    kept, removed = [], []
    for a in atomics:
        bad = [x for x in claim_numbers(a) if not any(abs(x - n) < 1e-6 for n in nums)]
        (removed if bad else kept).append(a)
    return kept, removed


def problem_kind(p: str) -> str:
    """A short class for a validator problem string (for counting)."""
    if "not in the registry" in p:
        return "id not in registry"
    if "appears nowhere in the description" in p:
        return "value not in description"
    if "written by code" in p:
        return "code claim dropped"
    if "value without unit" in p:
        return "value without unit"
    if "source_span" in p:
        return "source span removed"
    if "more than 3 words" in p:
        return "label over 3 words"
    if "no event or other_sounds" in p:
        return "no event claim"
    if "dropped" in p:
        return "dropped by schema"
    if p.startswith("conversion failed") or p.startswith("reply"):
        return "conversion failed"
    return "other"
