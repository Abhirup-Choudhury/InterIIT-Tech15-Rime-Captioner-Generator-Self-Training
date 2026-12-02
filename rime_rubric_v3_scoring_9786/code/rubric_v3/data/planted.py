"""Planted false items (numerator-only penalties), regenerated against v3 atoms.
Deterministic: choices come from SHA-256 of clip_id|kind|k (no random library)."""
import hashlib

from configs import rubric_config as RC
from scoring import typemap


def _h(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest(), 16)


def plant_clip(truth_clip):
    cid, dur = truth_clip["clip_id"], float(truth_clip["duration"])
    facts = truth_clip["facts"]
    out = []
    for k, kind in enumerate(RC.PLANTED["kinds"]):
        if len(out) >= RC.PLANTED["per_clip"]:
            break
        atom = kind["atom"]
        present = {v for f in facts if f["atom"] == atom and f["polarity"] == "present" for v in f["values"]}
        if atom == "background" and present:
            continue  # only plant a background sound when truth has none
        choices = [v for v in kind["values"] if v not in present]
        if not choices:
            continue
        val = choices[_h(cid, atom, k) % len(choices)]
        item = {"clip_id": cid, "atom": atom, "value": val, "start": None, "end": None}
        if kind.get("timed"):
            span = kind["span_s"]
            if dur < span + 1.0:
                continue
            busy = [(f["start"], f["end"] if f["end"] is not None else f["start"]) for f in facts
                    if f["atom"] == atom and f["start"] is not None]
            ok = False
            for tries in range(16):
                st = 0.5 + (_h(cid, atom, k, tries) % 10000) / 10000.0 * max(0.0, dur - span - 1.0)
                if all(st + span < b0 - 1.0 or st > b1 + 1.0 for b0, b1 in busy):
                    ok = True
                    break
            if not ok:
                continue
            item["start"], item["end"] = round(st, 2), round(st + span, 2)
        item["type"] = typemap.type_and_family(atom, val)[0]
        out.append(item)
    return out
