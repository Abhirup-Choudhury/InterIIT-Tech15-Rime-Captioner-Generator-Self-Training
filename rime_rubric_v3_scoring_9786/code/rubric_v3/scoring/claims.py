"""Claim objects (schema v3.x flat claims).

- `validate_claims(obj, group)` -> (good, bad, error), claim by claim. If the team's
  `converter_api.common.schema` is importable, its validator is used (it is the
  pydantic source of truth); otherwise the built-in mirror below applies the same rules.
- Cleaned claims omit defaults and nulls. `full(claim)` restores every field with its
  default, so scoring code can always read polarity/hedged/level/... safely.
"""
import math

from scoring import registry

DEFAULTS = {"value": None, "number": None, "start": None, "end": None, "polarity": "present",
            "level": None, "hedged": False, "count": None, "note": "", "evidence": ""}


def full(claim):
    c = dict(DEFAULTS)
    for k, v in claim.items():
        if v is not None:
            c[k] = v
    if c["note"] is None:
        c["note"] = ""
    return c


def clean(claim):
    """Drop defaults and nulls (the converter_api cleaned form)."""
    out = {}
    for k in registry.claim_fields():
        if k not in claim:
            continue
        v = claim[k]
        if v is None:
            continue
        if k == "polarity" and v == "present":
            continue
        if k == "hedged" and v is False:
            continue
        if k == "note" and v == "":
            continue
        out[k] = v
    return out


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_claim(claim, group=None):
    """Return an error string, or None when the claim is valid."""
    if not isinstance(claim, dict):
        return "claim is not an object"
    fields = set(registry.claim_fields())
    extra = set(claim) - fields
    if extra:
        return f"extra keys {sorted(extra)}"
    name = claim.get("atom")
    a = registry.atom(name) if isinstance(name, str) else None
    if a is None:
        return f"unknown atom {name!r}"
    if group is not None and a["group"] not in (group, "*"):
        return f"atom {name} not in group {group}"
    vals, unit = a["values"], a.get("unit")
    value = claim.get("value")
    if name == "unmapped":
        if value != "other":
            return "unmapped needs value 'other'"
    elif value is not None:
        if value not in vals and value != "other":
            return f"unknown value {value!r} for {name}"
    elif vals and not unit:
        return f"value required for {name}"
    num = claim.get("number")
    if num is not None:
        if not unit:
            return f"number not allowed on {name}"
        if not _is_num(num):
            return "number must be a float"
    for k in ("start", "end"):
        v = claim.get(k)
        if v is not None and not _is_num(v):
            return f"{k} must be seconds"
    if claim.get("start") is not None and claim.get("end") is not None and claim["end"] < claim["start"]:
        return "end before start"
    if claim.get("polarity", "present") not in registry.load()["polarity_values"]:
        return "bad polarity"
    lvl = claim.get("level")
    if lvl is not None and lvl not in registry.load()["level_values"]:
        return "bad level"
    if not isinstance(claim.get("hedged", False), bool):
        return "hedged must be bool"
    cnt = claim.get("count")
    if cnt is not None and (not isinstance(cnt, int) or isinstance(cnt, bool) or cnt < 1):
        return "count must be int >= 1"
    note = claim.get("note")
    if note is not None and not isinstance(note, str):
        return "note must be text"
    ev = claim.get("evidence")
    if not isinstance(ev, str) or len(ev.strip()) < 1:
        return "evidence required"
    return None


def _builtin_validate(obj, group):
    good, bad = [], []
    if not isinstance(obj, dict) or not isinstance(obj.get("claims"), list):
        return [], [], "output is not {schema_version, claims:[...]}"
    for c in obj["claims"]:
        err = check_claim(c, group)
        if err:
            bad.append({"claim": c, "error": err})
        else:
            good.append(clean(c))
    return good, bad, None


def _external_validator():
    try:
        from converter_api.common import schema as ext  # type: ignore
        return getattr(ext, "validate_claims", None)
    except Exception:
        return None


def validate_claims(obj, group=None):
    ext = _external_validator()
    if ext is not None and group is not None:
        return ext(obj, group)
    return _builtin_validate(obj, group)


def json_schema(group):
    """The schema the API is forced to write (all keys required, null allowed,
    key order evidence-first). Prefer converter_api.common.schema.json_schema."""
    try:
        from converter_api.common import schema as ext  # type: ignore
        return ext.json_schema(group)
    except Exception:
        pass
    names = registry.group_atoms(group) + ["unmapped"]
    item = {"type": "object", "additionalProperties": False,
            "required": registry.claim_fields(),
            "properties": {
                "evidence": {"type": "string", "minLength": 1},
                "atom": {"type": "string", "enum": names},
                "value": {"type": ["string", "null"]},
                "number": {"type": ["number", "null"]},
                "start": {"type": ["number", "null"]},
                "end": {"type": ["number", "null"]},
                "polarity": {"type": "string", "enum": ["present", "absent"]},
                "level": {"type": ["string", "null"], "enum": ["slight", "clear", None]},
                "hedged": {"type": "boolean"},
                "count": {"type": ["integer", "null"], "minimum": 1},
                "note": {"type": ["string", "null"]},
            }}
    return {"type": "object", "additionalProperties": False, "required": ["schema_version", "claims"],
            "properties": {"schema_version": {"type": "string"}, "claims": {"type": "array", "items": item}}}
