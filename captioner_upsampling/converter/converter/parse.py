"""Model reply text -> (validated claims, rejected claims, error).

extract_json is calib/convert.py:extract_json; _close_json and parse are the reference converter/common/runner.py. All three
are copied unchanged: the dataset run parsed every reply with exactly this code.
"""
import json
import re

from .schema import validate_claims


def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    i = text.find("{")
    if i < 0:
        raise ValueError("no JSON object in output")
    obj, _ = json.JSONDecoder().raw_decode(text[i:])
    return obj


def _close_json(text):
    """The reply with only its closing brackets missing (it stopped normally, finish_reason stop): try adding "}" or
    "]}" and accept the result only if it then parses as one object with a claims list. Nothing is ever guessed
    inside the JSON. Never triggers on Qwen replies (all 1,000 pilot replies parse without it)."""
    t = text.rstrip()
    for tail in ("}", "]}"):
        try:
            obj = extract_json(t + tail)
        except Exception:                       # noqa: BLE001
            continue
        if isinstance(obj, dict) and isinstance(obj.get("claims"), list):
            return obj
    return None


def parse(text, group):
    """-> (claims, invalid, error)"""
    try:
        obj = extract_json(text)
    except Exception as e:                      # noqa: BLE001
        obj = _close_json(text)                 # DeepSeek V4 Flash sometimes ends with "]" and drops the final "}"
        if obj is None:
            return [], [], f"json: {e}"
    if isinstance(obj, dict) and isinstance(obj.get("claims"), list):     # null = not given (DeepSeek writes
        obj = dict(obj, claims=[{k: v for k, v in c.items() if v is not None} if isinstance(c, dict) else c
                                for c in obj["claims"]])                    # "number": null on onset)
    return validate_claims(obj, group)
