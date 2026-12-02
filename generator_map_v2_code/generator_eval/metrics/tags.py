"""Tags (SPEC 10.4): what the description asked for, from the ground-truth row or from the claims."""
from relevance.checks import has, is_negative, khz, parse_value, room_label_class, room_of

FAMILIES = ("lang", "gender", "age", "scenario", "channel", "background", "room", "clipped")
AGE_BUCKETS = ((18, 30, "18-30"), (30, 45, "30-45"), (45, 60, "45-60"), (60, 200, "60+"))  # [lo, hi)
SCENARIO = {"Read": "read", "Extempore": "spontaneous", "Conversation": "conversation"}
ROOM_TAG = {"dry": "dry", "short": "short tail", "reverberant": "reverberant"}


def _channel(text: str) -> str:
    for prefix in ("wideband", "narrowband", "band-limited", "muffled"):
        if text.startswith(prefix):
            return prefix
    return "unknown"


def _background(text: str) -> str:
    for prefix, tag in (("a low hum or rumble", "hum"), ("a broadband hiss", "hiss"),
                        ("digital silence", "digital silence"), ("mixed background noise", "mixed")):
        if text.startswith(prefix):
            return tag
    return "unknown"


def tags_from_row(row: dict) -> dict[str, str]:
    """Tags of a database clip, from its metadata and the stored measurements."""
    gender = row.get("gender")
    return {
        "lang": row["language"],
        "gender": {"Female": "female", "Male": "male"}.get(gender, "other" if gender else "unknown"),
        "age": row.get("age_group") or "unknown",
        "scenario": SCENARIO.get(row.get("scenario"), "unknown"),
        "channel": _channel(row.get("channel") or ""),
        "background": _background(row.get("background") or ""),
        "room": ROOM_TAG[room_of(row["room"])] if row.get("room") else "unmeasured",
        "clipped": "yes" if row.get("clipped") else "no",
    }


def age_bucket(value) -> str:
    rng = parse_value(value)
    if rng is None:
        return "unknown"
    age = (rng[0] + rng[1]) / 2
    return next((tag for lo, hi, tag in AGE_BUCKETS if lo <= age < hi), "unknown")


def _first(atomics: list[dict], ids: tuple, read) -> str | None:
    """The first non-None reading of an atomic with one of these ids, in `ids` order."""
    for atomic_id in ids:
        for a in atomics:
            if a["atomic_id"] == atomic_id and (v := read(a, (a.get("label") or "").lower())) is not None:
                return v
    return None


def _gender(a, l):
    return "female" if has(l, "woman", "female", "girl") else "male" if has(l, "man", "male", "boy") else None


def _scenario(a, l):
    return ("read" if has(l, "read") else "conversation" if has(l, "conversation", "dialog", "chat") else
            "spontaneous" if has(l, "spontan", "extempore", "narrat", "monologue") else None)


def _channel_claim(a, l):
    if is_negative(l):
        return "wideband" if a["atomic_id"] == "bandwidth_limitation" else None
    if a["atomic_id"] == "muffling":
        return "muffled"
    if a["atomic_id"] == "phone_channel":
        return "narrowband"
    if a["atomic_id"] == "bandwidth_cutoff":
        rng = khz(a)
        return None if rng is None else "narrowband" if rng[1] < 4.5 else "band-limited"
    return ("wideband" if has(l, "wideband", "full band") else "narrowband" if has(l, "narrowband", "telephone")
            else "band-limited" if has(l, "band-limit", "limited") else None)


def _background_claim(a, l):
    if is_negative(l):
        return None
    src = (a.get("event_label") or "").lower() + " " + l
    return ("digital silence" if has(src, "digital silence") else "hum" if has(src, "hum", "rumble") else
            "hiss" if has(src, "hiss") else "mixed" if has(src, "mixed") else None)


def _room_claim(a, l):
    c = room_label_class(l)
    return ROOM_TAG[c] if c else None


def tags_from_claims(atomics: list[dict], language: str) -> dict[str, str]:
    """Tags of an item without a database row, from its flattened claims."""
    return {
        "lang": language,
        "gender": _first(atomics, ("speaker_gender",), _gender) or "unknown",
        "age": _first(atomics, ("speaker_age_range",), lambda a, l: age_bucket(a.get("value"))) or "unknown",
        "scenario": _first(atomics, ("speech_mode",), _scenario) or "unknown",
        "channel": _first(atomics, ("muffling", "phone_channel", "bandwidth_limitation", "bandwidth_cutoff"),
                          _channel_claim) or "unknown",
        "background": _first(atomics, ("steady_background_sound", "hiss", "noise_floor"), _background_claim)
                      or "unknown",
        "room": _first(atomics, ("reverberation_presence", "dry_versus_echoey", "reverberation_strength", "room_size",
                                 "reverberation_decay"), _room_claim) or "unmeasured",
        "clipped": "yes" if any(a["atomic_id"] == "clipping" and not is_negative((a.get("label") or "").lower())
                                for a in atomics) else "no",
    }
