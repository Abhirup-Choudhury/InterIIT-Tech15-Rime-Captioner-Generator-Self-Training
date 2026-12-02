"""Clip scoring for rubric v3.0.0 (prompt sections 7.1-7.5).

For clip i: for each type t present, families F_t (>= 1 fact), u_t = w_t / |F_t|.
  family f: h_f = sum(c_j h_j) / sum(c_j); u_f = u_t * mean(c_j); hmax_f = 1 (0.5 for <type>:other)
  numerator = sum(u_f h_f) + penalties ; denominator = sum(u_f hmax_f)
  clip_score = max(0, numerator / denominator)   (raw value kept too)
Penalties: planted, second speaker, pause in speech, sound in silence, false `other`
(each typed; a type's net credit is floored at FALSE_OTHER.type_floor x its weight).
"""
from collections import defaultdict

from configs import rubric_config as RC
from scoring import claims as CL
from scoring import matchers as M
from scoring import router as RT
from scoring import typemap
from scoring.other import score_other_fact
from scoring.truth import facts_for_policy


def _cand_index(cand):
    out, ignored = [], 0
    for i, c in enumerate(cand):
        c = CL.full(c)
        t, fam = typemap.type_and_family(c["atom"], c.get("value"), c.get("polarity", "present"), c.get("note", ""))
        if t is None:
            ignored += 1
            continue
        c["_type"], c["_family"], c["_i"] = t, fam, i
        out.append(c)
    return out, ignored


def _speaks_about(fact, cands):
    for c in cands:
        if c["atom"] != fact["atom"]:
            continue
        if not fact["values"] or c.get("value") in fact["values"]:
            return True
    return False


def _contrary(spec, cands, supported=()):
    for c in cands:
        if c.get("polarity") == "absent" or c.get("hedged") or c["_i"] in supported:
            continue  # a claim that matches a true fact is not contrary evidence
        for rule in spec["contrary"]:
            if c["atom"] != rule["atom"]:
                continue
            if rule.get("type") and c["_type"] != rule["type"]:
                continue
            if rule["values"] is None or c.get("value") in rule["values"]:
                return True
    return False


def _score_item_absence(fact, cands, supported=()):
    spec = RC.ITEM_ABSENCE.get(fact["family"]) or RC.ITEM_ABSENCE.get(fact["atom"])
    if _contrary(spec, cands, supported):
        return "contradicted", None
    for c in cands:
        if c["_family"] == fact["family"] and c.get("polarity") == "absent" and c["atom"] == fact["atom"]:
            return ("hedged" if c.get("hedged") else "stated"), c["_i"]
    return "missed", None


def _greedy(facts, cands, duration):
    """One-to-one greedy assignment by label rank. Returns {fact_id: (label, claim_i)}."""
    true_vals = {v for f in facts if f["polarity"] == "present" for v in f["values"]}
    pairs = []
    for fi, f in enumerate(facts):
        for c in cands:
            lab = M.match_label(c, f, duration, true_vals)
            if lab is not None:
                pairs.append((-M.RANK[lab], fi, c["_i"], lab))
    pairs.sort()
    cap = {c["_i"]: (c.get("count") or 1) for c in cands}
    out = {}
    for _, fi, ci, lab in pairs:
        fid = facts[fi]["fact_id"]
        if fid in out or cap.get(ci, 0) <= 0:
            continue
        out[fid] = (lab, ci)
        cap[ci] = 0 if facts[fi].get("count") is not None else cap[ci] - 1
    return out


def golden_claims(truth_clip, policy="default"):
    """control:golden - the truth facts written back as claims (stored-claims ceiling)."""
    out = []
    for f in facts_for_policy(truth_clip["facts"], policy):
        if f["cw"] <= 0:
            continue
        c = {"atom": f["atom"], "evidence": "golden"}
        if f["values"]:
            c["value"] = f["values"][0]
        if f["numbers"]:
            c["number"] = f["numbers"][0]
        for k in ("start", "end", "level", "count"):
            if f.get(k) is not None:
                c[k] = f[k]
        if f["polarity"] == "absent":
            c["polarity"] = "absent"
        if f.get("note"):
            c["note"] = f["note"]
        out.append(c)
    return out


def score_clip(truth_clip, cand_claims, judge, policy="default", strict=False, ctx=None,
               planted=None, calibration=None, tagger=None, description=""):
    ctx = dict(ctx or {})
    duration = float(truth_clip["duration"])
    facts = [f for f in facts_for_policy(truth_clip["facts"], policy) if f["cw"] > 0]
    ctx["facts"] = facts
    cands, ignored = _cand_index(cand_claims)

    facts = [f for f in facts if f["kind"] != "feature_absence" or _speaks_about(f, cands)]
    fam_facts = defaultdict(list)
    for f in facts:
        fam_facts[(f["type"], f["family"])].append(f)
    types = defaultdict(list)
    for (t, fam) in sorted(fam_facts):
        types[t].append(fam)

    fact_res, other_support = {}, {}
    fams = []
    # pass 1: every family except item-level absence facts -> which claims are supported
    pass1 = {}
    for t in sorted(types):
        for fam in types[t]:
            if typemap.is_other_family(fam):
                continue
            ff = [f for f in fam_facts[(t, fam)] if f["kind"] != "item_absence"]
            pool = [c for c in cands if c["_family"] == fam and c.get("value") != "other"]
            pass1[(t, fam)] = _greedy(ff, pool, duration)
    supported = {ci for a in pass1.values() for (lab, ci) in a.values() if M.credit(lab) > 0}
    for t in sorted(types):
        for fam in types[t]:
            if typemap.is_other_family(fam):
                pool = [(c["_i"], c) for c in cands if c["_family"] == fam]
                for f in fam_facts[(t, fam)]:
                    s, ci, rel = score_other_fact(f, pool, judge, description, duration, strict)
                    fact_res[f["fact_id"]] = {"label": rel, "s": s, "credit": RC.OTHER["cap"] * s, "claim": ci}
                    if ci is not None:
                        other_support[ci] = max(other_support.get(ci, 0.0), s)
    supported |= {ci for ci, s in other_support.items() if s >= RC.OTHER["supported_min_s"]}
    for t in sorted(types):
        u_t = RC.TYPE_WEIGHTS[t] / len(types[t])
        for fam in types[t]:
            ff = fam_facts[(t, fam)]
            is_other = typemap.is_other_family(fam)
            hj = []
            if is_other:
                for f in ff:
                    hj.append((f["cw"], fact_res[f["fact_id"]]["credit"]))
            else:
                assign = pass1[(t, fam)]
                for f in ff:
                    if f["kind"] == "item_absence":
                        lab, ci = _score_item_absence(f, cands, supported)
                    else:
                        lab, ci = assign.get(f["fact_id"], ("missed", None))
                    h = M.credit(lab, strict)
                    hj.append((f["cw"], h))
                    fact_res[f["fact_id"]] = {"label": lab, "credit": h, "claim": ci}
            sc = sum(c for c, _ in hj)
            if sc <= 0:
                continue
            h_f = sum(c * h for c, h in hj) / sc
            u_f = u_t * (sc / len(hj))
            hmax = RC.OTHER["cap"] if is_other else 1.0
            fams.append({"type": t, "family": fam, "u": u_f, "h": h_f, "hmax": hmax, "n": len(hj)})

    unit = defaultdict(float)
    for t in types:
        unit[t] = RC.TYPE_WEIGHTS[t] / len(types[t])

    def u_of(t):
        return unit[t] if unit.get(t) else float(RC.TYPE_WEIGHTS[t])

    penalties = []
    # planted false items
    for p in planted or []:
        for c in cands:
            if c["atom"] == p["atom"] and c.get("value") == p["value"] and c.get("polarity") == "present" \
                    and not c.get("hedged") and fact_res_claim_free(c, fact_res):
                fake = {"start": p["start"], "end": p["end"]}
                if p["start"] is None or M.time_status(c, fake, duration) in ("ok", "unplaced"):
                    penalties.append({"type": p["type"], "reason": "planted",
                                      "amount": -RC.EXISTING_PENALTIES["planted"]["magnitude"] * u_of(p["type"])})
                    break
    # existing penalties
    penalties += _existing_penalties([c for c in cands if c["_i"] not in supported], facts, ctx, duration, u_of)
    # false other (7.3)
    fo_stats = {"confirmed_false": 0, "unverified": 0, "inconclusive": 0, "supported": 0, "checked_true": 0}
    fo_log = []
    for c in cands:
        if not (c.get("value") == "other" or c["atom"] == "unmapped"):
            continue
        if other_support.get(c["_i"], 0.0) >= RC.OTHER["supported_min_s"]:
            fo_stats["supported"] += 1
            continue
        res = RT.assess(c, ctx, calibration or {}, tagger)
        fo_log.append({"claim": c["_i"], **res})
        st = res["status"]
        if st == "confirmed_false":
            fo_stats["confirmed_false"] += 1
            penalties.append({"type": c["_type"], "reason": "false_other",
                              "amount": -RC.FALSE_OTHER["penalty_per_unit"] * u_of(c["_type"]) * res["p_false"]})
        elif st == "unverified":
            fo_stats["unverified"] += 1
        elif st == "checked_true":
            fo_stats["checked_true"] += 1
        else:
            fo_stats["inconclusive"] += 1

    # per-type totals with floor
    type_credit = defaultdict(float)
    type_max = defaultdict(float)
    for f in fams:
        type_credit[f["type"]] += f["u"] * f["h"]
        type_max[f["type"]] += f["u"] * f["hmax"]
    type_pen = defaultdict(float)
    for p in penalties:
        type_pen[p["type"]] += p["amount"]
    numerator = 0.0
    per_type = {}
    for t in sorted(set(type_credit) | set(type_pen)):
        net = max(RC.FALSE_OTHER["type_floor"] * RC.TYPE_WEIGHTS[t], type_credit[t] + type_pen[t])
        numerator += net
        if type_max[t] > 0:
            per_type[t] = net / type_max[t]
    denominator = sum(type_max.values())
    raw = numerator / denominator if denominator > 0 else None
    n_c = len(cand_claims)
    timed = [r for r in fact_res.values() if r["label"] in ("stated", "near", "unplaced", "mistimed")]
    return {
        "clip_id": truth_clip["clip_id"], "score": None if raw is None else max(0.0, raw), "raw": raw,
        "numerator": numerator, "denominator": denominator, "per_type": per_type,
        "families": fams, "facts": fact_res, "penalties": penalties, "false_other": fo_stats,
        "false_other_log": fo_log,
        "diag": {"n_claims": n_c, "ignored_unmapped": ignored,
                 "n_other_claims": sum(1 for c in cands if c.get("value") == "other" or c["atom"] == "unmapped"),
                 "n_hedged": sum(1 for c in cands if c.get("hedged")),
                 "n_unplaced": sum(1 for r in timed if r["label"] == "unplaced"),
                 "n_matched": len(timed)},
    }


def fact_res_claim_free(c, fact_res):
    """A claim that matched a true fact positively is not an invented (planted) statement."""
    return not any(r.get("claim") == c["_i"] and r["credit"] > 0 for r in fact_res.values())


def _existing_penalties(cands, facts, ctx, duration, u_of):
    out = []
    P = RC.EXISTING_PENALTIES
    # second speaker claimed
    if RC.SECOND_SPEAKER["assume_single_speaker"]:
        genders = {c.get("value") for c in cands if c["atom"] == "gender" and c.get("polarity") == "present"
                   and not c.get("hedged")}
        kw = any(k in ((c.get("note") or "") + " " + (c.get("evidence") or "")).lower()
                 for c in cands if not c.get("hedged") for k in RC.SECOND_SPEAKER["keywords"])
        if len(genders) >= 2 or kw:
            out.append({"type": P["second_speaker"]["type"], "reason": "second_speaker",
                        "amount": -P["second_speaker"]["magnitude"] * u_of(P["second_speaker"]["type"])})
    # pause placed inside continuous speech
    segs = ctx.get("speech_segments") or []
    true_pauses = [f for f in facts if f["atom"] == "pause" and f["start"] is not None]
    pad = RC.SPAN_PAD_S
    for c in cands:
        if c["atom"] != "pause" or c.get("polarity") == "absent" or c.get("hedged") or not M.is_placed(c, duration):
            continue
        cs, ce = c["start"], c["end"] if c.get("end") is not None else c["start"]
        near_true = any(cs <= f["end"] + pad and ce >= f["start"] - pad for f in true_pauses)
        inside = any(s + pad <= cs and ce <= e - pad for s, e in segs)
        if inside and not near_true:
            out.append({"type": P["pause_in_speech"]["type"], "reason": "pause_in_speech",
                        "amount": -P["pause_in_speech"]["magnitude"] * u_of(P["pause_in_speech"]["type"])})
    # sound placed in silence
    sil = ctx.get("silent_regions") or []
    for c in cands:
        if c["atom"] != "event" or c.get("polarity") == "absent" or c.get("hedged") or not M.is_placed(c, duration):
            continue
        if c.get("value") in RC.SOUND_IN_SILENCE_EXEMPT_EVENTS:
            continue
        cs, ce = c["start"], c["end"] if c.get("end") is not None else c["start"]
        if any(s <= cs and ce <= e for s, e in sil):
            out.append({"type": P["sound_in_silence"]["type"], "reason": "sound_in_silence",
                        "amount": -P["sound_in_silence"]["magnitude"] * u_of(P["sound_in_silence"]["type"])})
    return out
