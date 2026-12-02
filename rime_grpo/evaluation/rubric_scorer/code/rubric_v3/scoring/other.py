"""`other` facts (prompt section 7.2): quality gate on truth notes and the judged
match score s in [0, 1] for each truth `other` fact."""
from configs import rubric_config as RC
from scoring import normalize as N


def gate_other_fact(note, teacher_text):
    """(ok, reason). Note needs >= N content words, grounded in the teacher text,
    and must not be a template label."""
    g = RC.OTHER["gate"]
    low = (note or "").strip().lower()
    if low in RC.TEMPLATE_LABELS:
        return False, "template"
    cw = N.content_words(note)
    if len(cw) < g["min_content_words"]:
        return False, "too_short"
    if g["require_grounded"]:
        tw = set(N.words(teacher_text))
        share = sum(1 for w in cw if w in tw) / len(cw)
        if share < g["min_grounded_share"]:
            return False, "not_grounded"
    return True, "ok"


def candidate_text(claim):
    return " ".join(x for x in (claim.get("note") or "", claim.get("evidence") or "") if x)


def score_other_fact(fact, cand_claims, judge, description, duration, strict=False):
    """Best judged match over candidate claims of the same type.
    Returns (s, claim_index or None, relation)."""
    from scoring import matchers as M
    best = (0.0, None, "not_stated")
    for i, cl in cand_claims:
        ts = M.time_status(cl, fact, duration)
        if ts is None:
            continue
        rel = judge.relation(fact.get("note", ""), candidate_text(cl), description)
        s = RC.OTHER["relation_scores"].get(rel, 0.0)
        if cl.get("hedged"):
            s, rel = 0.0, "hedged"
        if ts == "unplaced":
            s *= RC.OTHER["unplaced_factor"]
        elif ts == "mistimed":
            s *= RC.OTHER["mistimed_factor"]
        if strict and s < RC.OTHER["strict_requires_s"]:
            s = 0.0
        if s > best[0]:
            best = (s, i, rel)
    return best
