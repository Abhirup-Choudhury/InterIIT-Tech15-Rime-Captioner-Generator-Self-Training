"""Atom/value -> parent item type and family (rubric v3.0.0 map, data in rubric_config)."""
from configs import rubric_config as RC


def unmapped_type(note):
    """Type named in an unmapped claim's note, else None (ignored and counted)."""
    low = (note or "").lower()
    # longest keyword first so "other sounds" wins over "sounds"
    for kw in sorted(RC.UNMAPPED_TYPE_KEYWORDS, key=len, reverse=True):
        if kw in low:
            return RC.UNMAPPED_TYPE_KEYWORDS[kw]
    return None


def type_and_family(atom, value, polarity="present", note=""):
    """Return (type, family) or (None, None) when the item has no place."""
    for o in RC.VALUE_TYPE_OVERRIDES:
        if o["atom"] == atom and o["value"] == value and (o["polarity"] in (None, polarity)):
            return o["type"], o["family"]
    if atom == "unmapped":
        t = unmapped_type(note)
        return (t, f"{t}:other") if t else (None, None)
    t = RC.ATOM_TYPE.get(atom)
    if t is None:
        # split atom whose value has no override (e.g. articulation=other)
        for o in RC.VALUE_TYPE_OVERRIDES:
            if o["atom"] == atom:
                t = o["type"]
                break
    if t is None:
        return None, None
    if value == "other":
        return t, f"{t}:other"
    return t, atom


def is_other_family(family):
    return bool(family) and family.endswith(":other")
