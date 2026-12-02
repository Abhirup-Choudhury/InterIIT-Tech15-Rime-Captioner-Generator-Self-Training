"""Shared constants and helpers for the atomic-id pipeline (private GT dataset format)."""
import json, math, re
from pathlib import Path

ITEM_TYPES = ["speaker", "source", "morphology", "pitch", "timing", "event", "channel", "space",
              "other_sounds", "coupling", "addressee", "subtext", "change"]
AXIS = {"speaker": "sound", "source": "sound", "morphology": "sound", "pitch": "sound", "timing": "sound", "event": "sound",
        "channel": "ecology", "space": "ecology", "other_sounds": "ecology", "coupling": "ecology",
        "addressee": "intent", "subtext": "intent", "change": "intent"}
AXIS_WEIGHT = {"sound": 1.0, "ecology": 1.5, "intent": 2.5}      # our assumption: harder items weigh more
WEIGHT = {it: AXIS_WEIGHT[AXIS[it]] for it in ITEM_TYPES}
UNIT_FIX = {"pitch_fall": "st", "rate_change": "syll_per_s"}      # GT stores these with a wrong unit
TIME_TOL = 0.25                                                    # PS: timed items count within +-250 ms
HEDGE = re.compile(r"\b(maybe|possibly|perhaps|might|probably|presumably|unclear|unsure|either|uncertain|seems? to)\b|\bor\b", re.I)
SHORT_ID = lambda cid: cid[-8:]


def to_float(x):
    if x is None or isinstance(x, bool): return None
    if isinstance(x, (int, float)): return None if (isinstance(x, float) and math.isnan(x)) else float(x)
    m = re.findall(r"-?\d+(?:\.\d+)?", str(x).replace(",", ""))
    return float(m[0]) if m else None


def flatten(claims):
    """claims = list of {item_type, atomics:[...]} -> flat list of atoms (dicts). Tolerant of messy model output."""
    out = []
    for c in claims or []:
        if not isinstance(c, dict): continue
        it = str(c.get("item_type") or "").lower().strip()
        for a in c.get("atomics") or []:
            if not isinstance(a, dict) or not a.get("atomic_id"): continue
            aid = str(a["atomic_id"]).strip()
            s, e = to_float(a.get("start")), to_float(a.get("end"))
            out.append({"item": it, "id": aid, "label": str(a.get("label") or "").strip(),
                        "value": to_float(a.get("value")), "unit": UNIT_FIX.get(aid, (a.get("unit") or None)),
                        "start": s, "end": e if e is not None else s, "src": a.get("source_span")})
    return out


def unflatten(atoms):
    by = {it: [] for it in ITEM_TYPES}
    for a in atoms:
        d = {"atomic_id": a["id"]}
        if a.get("label"): d["label"] = a["label"]
        if a.get("value") is not None:
            v = a["value"]; d["value"] = str(int(v)) if float(v).is_integer() else str(round(v, 2))
        if a.get("unit"): d["unit"] = a["unit"]
        if a.get("start") is not None: d["start"] = round(a["start"], 2)
        if a.get("end") is not None and a.get("start") is not None: d["end"] = round(a["end"], 2)
        by.setdefault(a["item"], []).append(d)
    return [{"item_type": it, "atomics": by.get(it, [])} for it in ITEM_TYPES]


def load_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def dump_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
