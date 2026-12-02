"""Pydantic models of the claims schema (3.2), built from schema/atoms_v3.json (the single source of truth).
Copied unchanged from the reference converter/common/schema.py except the location of atoms_v3.json.

One claim model per atom (atom is a Literal, so the union is discriminated on it); one output model per converter
group (the group's atoms + `unmapped`). Same rules as calib/convert.py:check_claim and schema/build_schema.py:
  - value must be one of the atom's values or "other" (unmapped: only "other"); required unless the atom has a unit
  - number only on atoms with a unit; start/end/number numeric or null
  - polarity present|absent, level slight|clear|null, hedged bool, count int >= 1, no unknown keys
"""
import json
from functools import lru_cache
from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, create_model

from . import ATOMS_FILE

REG = json.load(open(ATOMS_FILE, encoding="utf-8"))
ATOMS = REG["atoms"]
SCHEMA_VERSION = REG["schema_version"]
GROUPS = sorted({a["group"] for a in ATOMS.values()} - {"all"})


class ClaimBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: Optional[float] = None
    end: Optional[float] = None
    polarity: Literal["present", "absent"] = "present"
    level: Optional[Literal["slight", "clear"]] = None
    hedged: bool = False
    count: Optional[Annotated[int, Field(ge=1)]] = None
    note: Optional[str] = None
    # required: the prompt asks for it and every grounding/coverage check reads it; an optional field is
    # skipped by JSON-schema-constrained decoding
    evidence: Annotated[str, Field(min_length=1)]


def _class_name(atom):
    return "Claim_" + "".join(p.title() for p in atom.split("_"))


@lru_cache(maxsize=None)
def claim_model(atom):
    a = ATOMS[atom]
    fields = {"atom": (Literal[atom], ...)}
    if "values" in a:
        allowed = tuple(a["values"]) + (() if atom == "unmapped" else ("other",))
        fields["value"] = (Literal[allowed], ...) if "unit" not in a else (Optional[Literal[allowed]], None)
    if "unit" in a:
        fields["number"] = (Optional[float], None)
    return create_model(_class_name(atom), __base__=ClaimBase, **fields)


def group_atoms(group):
    return [n for n, a in ATOMS.items() if a["group"] in (group, "all")]


@lru_cache(maxsize=None)
def claim_union(group):
    models = tuple(claim_model(n) for n in group_atoms(group))
    return Annotated[Union[models], Field(discriminator="atom")]


@lru_cache(maxsize=None)
def output_model(group):
    """{"schema_version": "3.1", "claims": [...]} for one converter call."""
    return create_model(f"Output_{group}", __config__=ConfigDict(extra="forbid"),
                        schema_version=(Literal[SCHEMA_VERSION], SCHEMA_VERSION),
                        claims=(List[claim_union(group)], ...))


@lru_cache(maxsize=None)
def _adapter(group):
    return TypeAdapter(claim_union(group))


# Version of the schema sent to the API as response_format. It is stamped on every call: changing it changes what the
# model is forced to write, so runs with another API schema are redone (see runner._compact).
API_SCHEMA_VERSION = "api-3"      # api-3: schema 3.2 (emphasis, relaxed). api-4 (no titles) rejected
KEY_ORDER = ["evidence", "atom", "value", "number", "start", "end", "polarity", "level", "hedged", "count", "note"]


def json_schema(group):
    """response_format schema for one call. Every key is REQUIRED (null allowed where optional): with optional keys,
    constrained decoding leaves them out (api-1 dropped start/end on 99% of pauses and breath groups, and polarity
    on 96% of "nothing else happens"). evidence comes first so the model quotes before it classifies.
    Local validation (validate_claims) stays lenient: missing keys and nulls mean the default."""
    js = output_model(group).model_json_schema()
    for name, d in js.get("$defs", {}).items():
        if not name.startswith("Claim_"):
            continue
        props = d["properties"]
        d["properties"] = {k: props[k] for k in KEY_ORDER if k in props}
        for k, v in d["properties"].items():
            v.pop("default", None)
            if k == "polarity":
                v.pop("anyOf", None)
                v["enum"] = ["present", "absent"]
        d["required"] = list(d["properties"])
    js["required"] = ["schema_version", "claims"]
    return js        # api-4 (_no_titles) was tested and rejected: -0.2 score, no coverage gain


def _no_titles(o):
    """api-4: drop pydantic's auto-generated "title" fields: 27% fewer schema characters, same constraints."""
    if isinstance(o, dict):
        return {k: _no_titles(v) for k, v in o.items() if k != "title"}
    if isinstance(o, list):
        return [_no_titles(x) for x in o]
    return o


def _err(e: ValidationError):
    return "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:3])


def validate_claims(obj, group):
    """Validate a parsed model reply claim by claim, so one bad claim does not drop the whole call.

    Returns (good, bad, error): good = cleaned claim dicts (defaults and None left out), bad = [{"claim", "why"}],
    error = None, or a string when there is no claims list at all.
    """
    claims = obj.get("claims") if isinstance(obj, dict) else obj
    if not isinstance(claims, list):
        return [], [], "no claims list"
    ad = _adapter(group)
    good, bad = [], []
    for c in claims:
        if isinstance(c, dict) and c.get("atom") in ATOMS and ATOMS[c["atom"]]["group"] not in (group, "all"):
            bad.append({"claim": c, "why": f"atom {c['atom']} belongs to {ATOMS[c['atom']]['group']}"})
            continue
        try:
            m = ad.validate_python(c)
        except ValidationError as e:
            bad.append({"claim": c, "why": _err(e)})
            continue
        d = m.model_dump(exclude_none=True)
        if d.get("polarity") == "present":
            d.pop("polarity")
        if d.get("hedged") is False:
            d.pop("hedged")
        if d.get("evidence") == "":
            d.pop("evidence")
        good.append({"atom": d.pop("atom"), **d})
    return good, bad, None
