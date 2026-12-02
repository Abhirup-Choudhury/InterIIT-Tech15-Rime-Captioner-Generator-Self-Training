"""Matching one candidate claim against one truth fact (rubric v3.0.0, section 7.1).

Every comparison returns a *label*; the credit comes from the label through the
credit table (default or strict variant), so the strict variant needs no extra code:
  stated +1 | near +0.5 | unplaced +0.5 | missed 0 | hedged 0 | mistimed 0 | mismatch 0 | contradicted -1
"""
from configs import rubric_config as RC
from scoring import registry

RANK = {"contradicted": 0, "mismatch": 1, "mistimed": 1, "hedged": 1, "missed": 1,
        "near": 2, "unplaced": 2, "stated": 3}


def credit(label, strict=False):
    table = RC.STRICT_VARIANT_CREDITS if strict else RC.CREDITS
    return table.get(label, 0.0)


def worst(*labels):
    labels = [l for l in labels if l]
    return min(labels, key=lambda l: RANK[l]) if labels else None


# ------------------------------------------------------------------ numbers
def tolerance(atom, true_value):
    spec = RC.TOLERANCES.get(atom)
    if spec is None:
        return 0.0
    if spec["kind"] == "abs":
        return float(spec["abs"])
    return max(spec["rel"] * abs(true_value), spec.get("min", 0.0))


def number_label(atom, claimed, true_values):
    spec = RC.TOLERANCES.get(atom, {})
    best = "contradicted"
    for t in true_values:
        if t is None:
            continue
        if spec.get("check_sign") and abs(t) >= RC.SALIENCE["final_move_st"] and claimed * t < 0:
            continue  # wrong direction
        d, tl = abs(claimed - t), tolerance(atom, t)
        if d <= tl:
            return "stated"
        if d <= RC.NUMBER_NEAR_FACTOR * tl:
            best = "near"
    return best


def values_agree(atom, a, b):
    return abs(a - b) <= tolerance(atom, (a + b) / 2.0)


# ------------------------------------------------------------------ enums
def _near_pair(atom, a, b):
    for p in RC.NEAR_PAIRS.get(atom, []):
        if {a, b} == set(p):
            return True
    return False


def enum_label(atom, claimed, true_values):
    if claimed in true_values:
        return "stated"
    order = RC.ORDINALS.get(atom)
    if order and claimed in order:
        dists = [abs(order.index(claimed) - order.index(t)) for t in true_values if t in order]
        if dists and min(dists) == 1:
            return "near"
    if any(_near_pair(atom, claimed, t) for t in true_values):
        return "near"
    if atom in RC.ZERO_ON_MISMATCH_ATOMS:
        return "mismatch"
    return "contradicted"


def level_label(atom, claim_level, fact_level):
    if atom not in RC.LEVEL_ATOMS or not claim_level or not fact_level or claim_level == fact_level:
        return None
    o = RC.LEVEL_ORDINAL
    return "near" if abs(o.index(claim_level) - o.index(fact_level)) == 1 else "contradicted"


def count_label(claimed, true):
    r = RC.COUNT_RULE
    d = abs(claimed - true)
    if d <= max(r["rel"] * true, r["abs_min"]):
        return "stated"
    if d <= r["near_off_by"]:
        return "near"
    return "contradicted"


# ------------------------------------------------------------------ time
def is_placed(claim, duration=None):
    s, e = claim.get("start"), claim.get("end")
    if s is None:
        return False
    if duration is not None and e is not None and s <= RC.SPAN_PAD_S and e >= duration - RC.SPAN_PAD_S:
        return False  # whole-clip span = not placed
    return True


def time_status(claim, fact, duration=None):
    """'ok' | 'unplaced' | 'mistimed' | None (not comparable)."""
    fact_timed = fact.get("start") is not None
    placed = is_placed(claim, duration)
    if not fact_timed:
        return None if placed else "ok"
    if not placed:
        return "unplaced"
    pad = RC.SPAN_PAD_S
    cs = claim["start"]
    ce = claim["end"] if claim.get("end") is not None else cs
    fe = fact["end"] if fact.get("end") is not None else fact["start"]
    if cs >= fact["start"] - pad and ce <= fe + pad:
        return "ok"
    return "mistimed"


# ------------------------------------------------------------------ claim vs fact
def _claim_value_matches_fact(claim, fact):
    """True when the claim talks about the same value as the fact (or the atom has no values)."""
    if not fact.get("values"):
        return True
    return claim.get("value") in fact["values"]


def content_label(claim, fact, other_true_values=()):
    """Label for content only (no time), or None when the claim is not about this fact."""
    atom = fact["atom"]
    c_pol, f_pol = claim.get("polarity", "present"), fact.get("polarity", "present")
    if f_pol == "absent":
        if not _claim_value_matches_fact(claim, fact):
            return None
        return "stated" if c_pol == "absent" else "contradicted"
    if c_pol == "absent":
        return "contradicted" if _claim_value_matches_fact(claim, fact) else None

    labels = []
    true_nums = [n for n in fact.get("numbers") or [] if n is not None]
    cval = claim.get("value")
    if cval is not None and fact.get("values") and cval not in fact["values"] \
            and cval in other_true_values:
        return None  # claim states another true fact of this family: not evidence against this one
    if true_nums and claim.get("number") is not None:
        labels.append(number_label(atom, float(claim["number"]), true_nums))
    elif fact.get("values") and cval is not None:
        lab = enum_label(atom, cval, fact["values"])
        if lab == "stated" and true_nums and atom not in RC.WORD_FULL_CREDIT_ATOMS:
            # word-only / direction-only claim: at most near (credits from config)
            cap = RC.DIRECTION_ONLY_CREDIT if atom == "phrase_ending" else RC.WORD_ONLY_CREDIT
            lab = "near" if cap >= RC.CREDITS["near"] else "mismatch"
        labels.append(lab)
    elif true_nums or not fact.get("values"):
        # mention-only claim on a numeric/valueless atom (e.g. "a pause here")
        labels.append("near" if true_nums else "stated")
    else:
        return None
    labels.append(level_label(atom, claim.get("level"), fact.get("level")))
    if claim.get("count") is not None and fact.get("count") is not None:
        labels.append(count_label(claim["count"], fact["count"]))
    return worst(*labels)


def match_label(claim, fact, duration=None, other_true_values=()):
    """Full label for claim vs fact, or None when not comparable."""
    ts = time_status(claim, fact, duration)
    if ts is None:
        return None
    lab = content_label(claim, fact, other_true_values)
    if lab is None:
        return None
    if ts == "mistimed":
        if RANK[lab] < RANK["near"]:
            return None  # wrong content at a wrong time: not about this fact
        lab = "mistimed"
    elif ts == "unplaced" and RANK[lab] >= RANK["near"]:
        lab = "unplaced"
    if claim.get("hedged") and lab != "missed":
        return "hedged"
    return lab


def is_ordinal(atom):
    return atom in RC.ORDINALS


def known_value(atom, value):
    return value == "other" or value in registry.values(atom)
