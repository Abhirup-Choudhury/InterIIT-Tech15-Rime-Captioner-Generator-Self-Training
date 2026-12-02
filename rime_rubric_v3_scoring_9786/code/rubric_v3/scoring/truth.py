"""Truth side of rubric v3.0.0 (prompt section 5): build the rubric facts of a clip and
resolve conflicts between sources automatically.

Sources: A stored DSP, B team second DSP pass, C our pass (diagnostics/dsp_measure),
T teacher claims (converted with the same converter), M dataset metadata.
Every rule use is logged as one overlay row (truth_overrides.jsonl); nothing in the
source rows is edited.

A fact is a dict:
  fact_id, clip_id, atom, values[list], numbers[list], start, end, polarity, level,
  count, note, type, family, kind (ordinary|feature_absence|item_absence|other),
  origin (metadata|code|teacher), rule_id, c{strict,default,lenient},
  lenient{values,numbers} (only when lenient differs), unverified(bool), evidence
"""
import statistics
from itertools import combinations

from configs import rubric_config as RC
from scoring import claims as CL
from scoring import matchers as M
from scoring import registry, typemap
from scoring.other import gate_other_fact

POL = ("strict", "default", "lenient")


def _c(strict, default, lenient):
    return {"strict": strict, "default": default, "lenient": lenient}


# ------------------------------------------------------------------ classes
def noise_classes(db):
    """Class set of a noise value: two classes when within NOISE_BOUNDARY_DB of a boundary."""
    th = RC.NOISE_CLASS_THRESHOLDS
    out = []
    for i, t in enumerate(th):
        if db >= t["min"]:
            out.append(t["class"])
            if i > 0 and th[i - 1]["min"] - db <= RC.NOISE_BOUNDARY_DB:
                out.append(th[i - 1]["class"])
            if t["min"] != float("-inf") and db - t["min"] <= RC.NOISE_BOUNDARY_DB and i + 1 < len(th):
                out.append(th[i + 1]["class"])
            break
    order = RC.ORDINALS["noise"]
    return sorted(set(out), key=order.index)


def reverb_class(ms):
    t = RC.REVERB_CLASS_THRESHOLDS_MS
    if ms < t["none_below"]:
        return "none"
    if ms < t["short_below"]:
        return "short"
    return "audible"


def bandwidth_class(khz):
    return "narrowband" if khz < RC.NARROWBAND_MAX_KHZ else "wideband"


def rate_class(r):
    t = RC.RATE_CLASS_THRESHOLDS
    if r < t["slow_below"]:
        return "slow"
    if r > t["fast_above"]:
        return "fast"
    return "average"


def age_bucket(age_range):
    """Age range -> bucket. Straddling: larger share of the range, ties take the lower bucket."""
    if age_range is None:
        return None
    if isinstance(age_range, (int, float)):
        lo = hi = float(age_range)
    else:
        lo, hi = float(age_range[0]), float(age_range[1])
    best, best_share = None, -1.0
    for b in RC.AGE_BUCKETS:
        if lo == hi:
            share = 1.0 if b["lo"] <= lo < b["hi"] else 0.0
        else:
            share = max(0.0, min(hi, b["hi"]) - max(lo, b["lo"])) / (hi - lo)
        if share > best_share + 1e-12:
            best, best_share = b["name"], share
    return best if best_share > 0 else None


# ------------------------------------------------------------------ DSP resolution (5.2)
def resolve_scalar(atom, vals):
    """vals: {src: float}. Returns dict(rule_id, numbers, c, lenient_numbers, group)."""
    vals = {k: float(v) for k, v in vals.items() if v is not None}
    if not vals:
        return None
    srcs = sorted(vals)
    if len(srcs) == 1:
        return {"rule_id": "R3_single", "numbers": [vals[srcs[0]]], "c": _c(1.0, 1.0, 1.0),
                "group": srcs, "lenient_numbers": None}
    best = None
    for size in range(len(srcs), RC.TRUTH["agreement_min_group"] - 1, -1):
        cands = []
        for grp in combinations(srcs, size):
            if all(M.values_agree(atom, vals[a], vals[b]) for a, b in combinations(grp, 2)):
                spread = max(vals[g] for g in grp) - min(vals[g] for g in grp)
                cands.append((spread, grp))
        if cands:
            best = sorted(cands)[0][1]
            break
    allv = [vals[s] for s in srcs]
    if best is not None:
        med = statistics.median(vals[g] for g in best)
        conflict = len(best) < len(srcs)
        if conflict:
            return {"rule_id": "R1_majority", "numbers": [med], "group": list(best),
                    "c": _c(0.0, 1.0, RC.TRUTH["lenient_set_c"]), "lenient_numbers": allv}
        return {"rule_id": "R1_all_agree", "numbers": [med], "group": list(best),
                "c": _c(1.0, 1.0, 1.0), "lenient_numbers": None}
    sc = RC.TRUTH["set_valued_c"]
    return {"rule_id": "R2_set_valued", "numbers": allv, "group": srcs,
            "c": _c(0.0, sc, RC.TRUTH["lenient_set_c"]), "lenient_numbers": allv}


def resolve_classes(class_sets):
    """class_sets: {src: [classes]} (noise with boundary sets, reverb single class).
    Agreement = classes intersect. Largest agreeing group (>=2) wins."""
    srcs = sorted(class_sets)
    if not srcs:
        return None
    if len(srcs) == 1:
        return {"rule_id": "R3_single", "values": class_sets[srcs[0]], "c": _c(1.0, 1.0, 1.0),
                "group": srcs, "lenient_values": None}
    union = sorted({c for s in srcs for c in class_sets[s]})
    for size in range(len(srcs), RC.TRUTH["agreement_min_group"] - 1, -1):
        for grp in combinations(srcs, size):
            inter = set.intersection(*[set(class_sets[g]) for g in grp])
            if inter:
                conflict = size < len(srcs)
                return {"rule_id": "R6_class_majority" if conflict else "R6_class_agree",
                        "values": sorted(inter), "group": list(grp),
                        "c": _c(0.0 if conflict else 1.0, 1.0, RC.TRUTH["lenient_set_c"] if conflict else 1.0),
                        "lenient_values": union if conflict else None}
    sc = RC.TRUTH["set_valued_c"]
    return {"rule_id": "R2_set_valued", "values": union, "group": srcs,
            "c": _c(0.0, sc, RC.TRUTH["lenient_set_c"]), "lenient_values": union}


# ------------------------------------------------------------------ builder
class Builder:
    def __init__(self, clip, timestamp):
        self.clip = clip
        self.cid = clip["clip_id"]
        self.ts = timestamp
        self.facts = []
        self.overlay = []
        self.log = {"skipped_hedged": 0, "other_dropped_gate": 0, "unmapped_ignored": 0,
                    "teacher_alternatives": 0, "unverified": 0}
        self.meas = {k: v for k, v in (clip.get("measurements") or {}).items() if v}

    # -- output helpers
    def add(self, atom, values=None, numbers=None, start=None, end=None, polarity="present",
            level=None, count=None, note="", origin="code", rule_id="R3_single", c=None,
            lenient=None, unverified=False, evidence=""):
        values = [v for v in (values or []) if v is not None]
        rep_val = values[0] if values else None
        t, fam = typemap.type_and_family(atom, rep_val, polarity, note)
        if t is None:
            self.log["unmapped_ignored"] += 1
            return None
        kind = "ordinary"
        if typemap.is_other_family(fam):
            kind = "other"
        elif polarity == "absent":
            kind = "item_absence" if (fam in RC.ITEM_ABSENCE or atom in RC.ITEM_ABSENCE) else "feature_absence"
        f = {"fact_id": f"{self.cid}#{len(self.facts):03d}", "clip_id": self.cid, "atom": atom,
             "values": values, "numbers": [round(float(n), 4) for n in (numbers or []) if n is not None],
             "start": start, "end": end, "polarity": polarity, "level": level, "count": count,
             "note": note or "", "type": t, "family": fam, "kind": kind, "origin": origin,
             "rule_id": rule_id, "c": c or _c(1.0, 1.0, 1.0), "unverified": unverified,
             "evidence": evidence}
        if lenient:
            f["lenient"] = lenient
        self.facts.append(f)
        return f

    def row(self, atom, sources, rule_id, resolved, c):
        self.overlay.append({"clip_id": self.cid, "atom": atom, "sources": sources, "rule_id": rule_id,
                             "resolved": resolved, "c": c, "timestamp": self.ts})

    # -- metadata (5.1, rule 5)
    def metadata(self, f0_hint):
        md = self.clip.get("metadata") or {}
        lang = self.clip.get("language") or md.get("language")
        if lang:
            self.add("language", [lang], origin="metadata", rule_id="M_metadata")
        g = md.get("gender")
        if g:
            conf = RC.METADATA_DSP_CONFLICT["gender"]
            clash = f0_hint is not None and ((g == "male" and f0_hint > conf["male_max_f0"]) or
                                             (g == "female" and f0_hint < conf["female_min_f0"]))
            if clash:
                self.row("gender", {"M": g, "dsp_f0": f0_hint}, "R5_meta_dsp_conflict", None, _c(0, 0, 0))
            else:
                self.add("gender", [g], origin="metadata", rule_id="M_metadata")
        b = age_bucket(md.get("age_range", md.get("age")))
        if b:
            self.add("age_group", [b], origin="metadata", rule_id="M_metadata")
            self.row("age_group", {"M": md.get("age_range", md.get("age"))}, "M_age_bucket", b, _c(1, 1, 1))
        sc = md.get("scenario")
        if sc in RC.SPEECH_MODE_FROM_SCENARIO:
            self.add("speech_mode", [RC.SPEECH_MODE_FROM_SCENARIO[sc]], origin="metadata", rule_id="M_metadata")

    # -- DSP scalars
    def _scalar(self, key):
        return {s: m[key] for s, m in self.meas.items() if m.get(key) is not None}

    def scalars(self):
        f0 = None
        for atom, key in (("median_f0", "median_f0"), ("pitch_range", "pitch_range")):
            r = resolve_scalar(atom, self._scalar(key))
            if r:
                self.row(atom, self._scalar(key), r["rule_id"], r["numbers"], r["c"])
                self.add(atom, None, r["numbers"], rule_id=r["rule_id"], c=r["c"],
                         lenient={"numbers": r["lenient_numbers"]} if r["lenient_numbers"] else None)
                if atom == "median_f0":
                    f0 = statistics.median(r["numbers"])
        r = resolve_scalar("speaking_rate", self._scalar("speaking_rate"))
        if r:
            vals = sorted({rate_class(n) for n in r["numbers"]}, key=RC.ORDINALS["speaking_rate"].index)
            self.row("speaking_rate", self._scalar("speaking_rate"), r["rule_id"], r["numbers"], r["c"])
            self.add("speaking_rate", vals, r["numbers"], rule_id=r["rule_id"], c=r["c"],
                     lenient={"numbers": r["lenient_numbers"],
                              "values": sorted({rate_class(n) for n in r["lenient_numbers"]})} if r["lenient_numbers"] else None)
        r = resolve_scalar("bandwidth", self._scalar("bandwidth_khz"))
        if r:
            vals = sorted({bandwidth_class(n) for n in r["numbers"]})
            self.row("bandwidth", self._scalar("bandwidth_khz"), r["rule_id"], r["numbers"], r["c"])
            self.add("bandwidth", vals, r["numbers"], rule_id=r["rule_id"], c=r["c"],
                     lenient={"numbers": r["lenient_numbers"],
                              "values": sorted({bandwidth_class(n) for n in r["lenient_numbers"]})} if r["lenient_numbers"] else None)
        nz = self._scalar("noise_db")
        if nz:
            r = resolve_classes({s: noise_classes(v) for s, v in nz.items()})
            nums = [nz[s] for s in r["group"]]
            self.row("noise", nz, r["rule_id"], r["values"], r["c"])
            self.add("noise", r["values"], nums, rule_id=r["rule_id"], c=r["c"],
                     lenient={"values": r["lenient_values"], "numbers": list(nz.values())} if r["lenient_values"] else None)
        rv = self._scalar("reverb_ms")
        if rv:
            r = resolve_classes({s: [reverb_class(v)] for s, v in rv.items()})
            if r["rule_id"] == "R6_class_majority":   # reverb: rule 2 whenever sources differ
                sc = RC.TRUTH["set_valued_c"]
                r = dict(r, rule_id="R2_set_valued", values=r["lenient_values"], c=_c(0.0, sc, RC.TRUTH["lenient_set_c"]))
            nums = list(rv.values())
            self.row("reverb", rv, r["rule_id"], r["values"], r["c"])
            self.add("reverb", r["values"], nums, rule_id=r["rule_id"], c=r["c"],
                     lenient={"values": r["lenient_values"]} if r.get("lenient_values") else None)
        lr = resolve_scalar("loudness", self._scalar("loudness_range_db"))
        if lr and max(lr["numbers"]) < RC.SALIENCE["loudness_stable_db"]:
            self.row("loudness", self._scalar("loudness_range_db"), lr["rule_id"], "stable", lr["c"])
            self.add("loudness", ["stable"], None, rule_id=lr["rule_id"], c=lr["c"])
        return f0

    # -- DSP lists (pauses, breath groups, phrases, onsets)
    def _list(self, key):
        order = [s for s in RC.TRUTH["dsp_source_order"] if s in self.meas and self.meas[s].get(key) is not None]
        return order

    def _corroboration(self, key, item, primary, others, atom):
        """c for one list item: corroborated by another source -> 1, other sources silent -> set c."""
        if not others:
            return "R3_single", _c(1.0, 1.0, 1.0)
        for s in others:
            for o in self.meas[s].get(key) or []:
                if abs(o.get("start", 0) - item.get("start", 0)) <= RC.SPAN_PAD_S and \
                        abs(o.get("end", 0) - item.get("end", 0)) <= RC.SPAN_PAD_S:
                    return "R1_list_corroborated", _c(1.0, 1.0, 1.0)
        sc = RC.TRUTH["set_valued_c"]
        return "R2_list_uncorroborated", _c(0.0, sc, RC.TRUTH["lenient_set_c"])

    def lists(self):
        S = RC.SALIENCE
        dur = float(self.clip["duration"])
        srcs = self._list("pauses")
        if srcs:
            prim, others = srcs[0], srcs[1:]
            pauses = [p for p in self.meas[prim]["pauses"]
                      if (p["end"] - p["start"]) * 1000.0 >= S["pause_min_ms"]]
            if not pauses:
                self.add("pause", None, None, polarity="absent", rule_id="R3_single")
            for p in pauses:
                rid, c = self._corroboration("pauses", p, prim, others, "pause")
                self.row("pause", {prim: [p["start"], p["end"]]}, rid, (p["end"] - p["start"]) * 1000.0, c)
                self.add("pause", None, [(p["end"] - p["start"]) * 1000.0], p["start"], p["end"], rule_id=rid, c=c)
        srcs = self._list("breath_groups")
        if srcs:
            prim, others = srcs[0], srcs[1:]
            groups = self.meas[prim]["breath_groups"]
            for g in groups:
                rid, c = self._corroboration("breath_groups", g, prim, others, "breath_group")
                self.add("breath_group", None, None, g["start"], g["end"], rule_id=rid, c=c)
            if len(groups) >= S["min_breath_groups_for_count"]:
                self.add("breath_group", None, None, count=len(groups), rule_id="R3_single")
        srcs = self._list("phrases")
        if srcs:
            prim, others = srcs[0], srcs[1:]
            ph = self.meas[prim]["phrases"]
            overall = None
            r = resolve_scalar("speaking_rate", self._scalar("speaking_rate"))
            if r:
                overall = statistics.median(r["numbers"])
            for p in ph:
                rid, c = self._corroboration("phrases", p, prim, others, "phrase")
                mv = p.get("final_move_st")
                if mv is not None:
                    val = "level" if abs(mv) < S["final_move_st"] else ("rise" if mv > 0 else "fall")
                    self.add("phrase_ending", [val], [mv], p["start"], p["end"], rule_id=rid, c=c)
                if overall is not None and p.get("rate") is not None and abs(p["rate"] - overall) >= S["rate_change"]:
                    self.add("speaking_rate", [rate_class(p["rate"])], [p["rate"]], p["start"], p["end"], rule_id=rid, c=c)
            if len(ph) >= S["min_phrases_for_phrase_pitch"]:
                withf0 = [p for p in ph if p.get("f0_max") is not None]
                if withf0:
                    hi = max(withf0, key=lambda p: p["f0_max"])
                    lo = min(withf0, key=lambda p: p.get("f0_min", p["f0_max"]))
                    self.add("phrase_pitch", ["highest"], [hi["f0_max"]], hi["start"], hi["end"])
                    self.add("phrase_pitch", ["lowest"], [lo.get("f0_min", lo["f0_max"])], lo["start"], lo["end"])
                levels = [p for p in ph if p.get("level_db") is not None]
                if levels:
                    loud = max(p["level_db"] for p in levels)
                    for p in levels:
                        if loud - p["level_db"] >= S["quiet_phrase_db"]:
                            self.add("loudness", ["quieter"], [p["level_db"] - loud], p["start"], p["end"])
        srcs = self._list("onsets")
        if srcs:
            ons = self.meas[srcs[0]]["onsets"]
            soft = [o for o in ons if o.get("type") == "soft"]
            if soft and len(soft) >= len(ons) / 2.0:
                self.add("onset", ["soft"], None)
            for o in ons:
                if o.get("type") == "abrupt":
                    self.add("onset", ["abrupt"], None, o["time"], o["time"])
        _ = dur

    # -- teacher (heard atoms, rule 7)
    def teacher(self):
        t = self.clip.get("teacher") or {}
        runs = [[CL.full(c) for c in run] for run in (t.get("runs") or [])]
        second = [CL.full(c) for c in (t.get("second_model") or [])] if t.get("second_model") else None
        if not runs:
            return
        code_atoms_with_truth = {f["atom"] for f in self.facts if f["origin"] == "code"}
        clusters = []
        for ri, run in enumerate(runs):
            for cl in run:
                a = cl["atom"]
                fb = registry.filled_by(a)
                if fb == "metadata":
                    continue  # metadata wins; speech_mode never from the teacher
                if fb == "code" and a in code_atoms_with_truth:
                    self.log["teacher_alternatives"] += 1
                    self.row(a, {"T": cl.get("number", cl.get("value"))}, "R4_dsp_beats_teacher", None, None)
                    continue
                if cl.get("hedged") and RC.TRUTH["SKIP_HEDGED"]:
                    self.log["skipped_hedged"] += 1
                    self.row(a, {"T": cl.get("value")}, "SKIP_HEDGED", None, _c(0, 0, 0))
                    continue
                key = (a, cl.get("value"), cl.get("polarity"), (cl.get("note") or "").strip().lower() if cl.get("value") == "other" else "")
                hit = None
                for k in clusters:
                    if k["key"] != key:
                        continue
                    s0, s1 = k["claim"].get("start"), cl.get("start")
                    if (s0 is None) == (s1 is None) and (s0 is None or abs(s0 - s1) <= RC.TEACHER_MATCH_TIME_TOL_S):
                        hit = k
                        break
                if hit is None:
                    clusters.append({"key": key, "claim": cl, "runs": {ri}})
                else:
                    hit["runs"].add(ri)
        n = len(runs)
        for k in clusters:
            votes, voters = len(k["runs"]), n
            if second is not None:
                voters += 1
                if any(s["atom"] == k["key"][0] and s.get("value") == k["key"][1] and s.get("polarity") == k["key"][2]
                       for s in second):
                    votes += 1
            unverified = voters == 1
            if unverified:
                c = _c(1.0, 1.0, 1.0)
                rid = "R7_single_run_unverified"
                self.log["unverified"] += 1
            else:
                share = votes / voters
                tier = next(t["c"] for t in RC.CONSISTENCY_TIERS if share >= t["min_share"])
                c = _c(1.0 if share >= 1.0 else 0.0, tier, 1.0)
                rid = "R7_teacher_consistency"
            cl = k["claim"]
            if cl["value"] == "other" or cl["atom"] == "unmapped":
                ok, why = gate_other_fact(cl.get("note", ""), t.get("description", ""))
                if not ok:
                    self.log["other_dropped_gate"] += 1
                    self.row(cl["atom"], {"T": cl.get("note")}, "OTHER_GATE_" + why, None, _c(0, 0, 0))
                    continue
            self.row(cl["atom"], {"T": cl.get("value"), "runs": votes, "of": voters}, rid, cl.get("value"), c)
            self.add(cl["atom"], [cl["value"]] if cl.get("value") else None,
                     [cl["number"]] if cl.get("number") is not None else None,
                     cl.get("start"), cl.get("end"), cl.get("polarity", "present"), cl.get("level"),
                     cl.get("count"), cl.get("note", ""), origin="teacher", rule_id=rid, c=c,
                     unverified=unverified, evidence=cl.get("evidence", ""))

    def build(self):
        f0 = self.scalars()
        self.lists()
        self.metadata(f0)
        self.teacher()
        return self.facts


def build_clip(clip, timestamp=""):
    b = Builder(clip, timestamp)
    facts = b.build()
    return {"clip_id": clip["clip_id"], "duration": clip["duration"], "facts": facts,
            "log": b.log}, b.overlay


def facts_for_policy(facts, policy):
    """Facts as seen under one resolution policy: c and (lenient) value sets applied."""
    out = []
    for f in facts:
        g = dict(f)
        g["cw"] = f["c"][policy]
        if policy == "lenient" and f.get("lenient"):
            for k in ("values", "numbers"):
                if f["lenient"].get(k):
                    g[k] = f["lenient"][k]
        out.append(g)
    return out
