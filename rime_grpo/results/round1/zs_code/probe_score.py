"""Scores the MOSS probe (probe.py) against the known changes (truth.jsonl): can MOSS hear what the round-0
descriptions missed when it is asked directly?

    python probe_score.py --truth dev_tx/truth.jsonl --answers probe/answers.jsonl --out probe
                          [--items04 <04>/score/items.jsonl]

Per ability (an event category, music, other voices, room echo):
  hit          "yes" on the changed clip (the sound is there)
  false alarm  "yes" on the original of the same clip (the sound is not there)
  verdict      hears   hit >= 0.70, false alarm <= 0.15 and hit - false alarm >= 0.50
               partly  hit - false alarm >= 0.25
               no      otherwise
The thresholds and parsers were fixed before the Kaggle run (tested on synthetic answers only).
Events also get: "yes" to a wrong category on a changed clip (decoy), the category named in the open answer (changed
vs original), and the time placed inside the event span widened by 0.25 s (Rime's rule). With --items04 (the round-0
verdicts of notebook 04), the "hears but denied" table counts the event clips MOSS hears when asked while its round-0
description denied the event ("Nothing else happens."): a prompt problem, not a hearing problem.

Outputs in --out: summary.md, summary.json, scored.jsonl (every answer with its parse and whether it is right).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_tx as S                       # noqa: E402  (the frozen round-0 scorer: same vocabulary)

HIT_MIN, FA_MAX, GAP_HEARS, GAP_PARTLY = 0.70, 0.15, 0.50, 0.25
TOL_S = S.TOL_S
VOCAL, SOUND = S.VOCAL_CATS, S.SOUND_CATS
CATS = VOCAL + SOUND

# the open answer is about non-speech sounds, so bare nouns count there (in a description they may be content)
OPEN_EXTRA = {
    "breathing": r"\bbreath(?:e|es|ing|s)?\b(?![\s-]*groups?)",
    "dog": r"\bdogs?\b",
    "door_wood_knock": r"\bdoors?\b",
    "keyboard_typing": r"\bkeyboards?\b",
    "clock_alarm": r"\bclock\b|\bring(?:s|ing)?\b",
    "car_horn": r"\bcar\b|\bvehicle\b",
}
OPEN_RX = {c: re.compile(S.EVENT_RE[c] + ("|" + OPEN_EXTRA[c] if c in OPEN_EXTRA else ""), re.I) for c in CATS}
NONE_RX = re.compile(r"^\W*(?:none|nothing|no (?:other )?(?:sounds?|noises?)|there (?:is|are) no)\b", re.I)
YES_RX = re.compile(r"^\W*(yes|yeah|yep|no|nope)\b", re.I)
ECHO_WORDS = {
    "none": ("none", "no", "dry", "nothing", "zero", "absent"),
    "slight": ("slight", "slightly", "mild", "little", "some", "light", "subtle", "moderate", "faint", "low", "small",
               "minimal", "minor", "short"),
    "strong": ("strong", "heavy", "lot", "much", "high", "significant", "large", "considerable", "very", "intense",
               "lots", "substantial", "long"),
}
MMSS = re.compile(r"\b(\d{1,2}):(\d{2}(?:\.\d+)?)\b")
RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?\s*(?:–|—|-|to|and|until|till)\s*(\d+(?:\.\d+)?)", re.I)
NUM = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.]|\s*(?:ms|milli|%|hz|khz|db|percent))", re.I)


# ------------------------------------------------------------------------------------------------- parsers
def parse_yes(ans: str) -> str:
    """'yes' / 'no' from the first word; anything else is 'unclear'."""
    m = YES_RX.match(ans or "")
    if not m:
        return "unclear"
    return "yes" if m.group(1).lower() in ("yes", "yeah", "yep") else "no"


def parse_echo(ans: str) -> str:
    """'none' / 'slight' / 'strong' from the first matching word of the first five; else 'unclear'."""
    for w in re.findall(r"[a-z]+", (ans or "").lower())[:5]:
        for k, ws in ECHO_WORDS.items():
            if w in ws:
                return k
    return "unclear"


def parse_gender(ans: str) -> str:
    s = (ans or "").lower()
    f = re.search(r"\b(?:woman|female|girl|lady)\b", s)
    m = re.search(r"\b(?:man|male|boy|gentleman)\b", s)
    if f and not m:
        return "female"
    if m and not f:
        return "male"
    if f and m:
        return "female" if f.start() < m.start() else "male"
    return "unclear"


def spans(text: str) -> list[tuple[float, float]]:
    """Times in an answer about WHEN something happens: ranges ('3.4 to 4.1 seconds', '00:03-00:05') and points
    ('at 3.4 s'); every number there is a time (ms / Hz / dB / % excluded)."""
    t = MMSS.sub(lambda m: f"{int(m.group(1)) * 60 + float(m.group(2)):g} s", text or "")
    out, used = [], []
    for m in RANGE.finditer(t):
        a, b = float(m.group(1)), float(m.group(2))
        if b >= a:
            out.append((a, b)); used.append((m.start(), m.end()))
    for m in NUM.finditer(t):
        if not any(u0 <= m.start() < u1 for u0, u1 in used):
            v = float(m.group(1))
            out.append((v, v))
    return out


def timed(sp: list[tuple[float, float]], s: float, e: float) -> tuple[bool, bool]:
    """(inside: some span inside the event span +- 0.25 s (Rime), overlap: some span overlaps it)."""
    inside = any(S.inside(x, s, e, TOL_S) for x in sp)
    overlap = any(x[0] <= e + TOL_S and x[1] >= s - TOL_S for x in sp)
    return inside, overlap


def parse_open(ans: str) -> dict:
    """Categories named (positive mentions), background types named, 'none', and the times next to each category."""
    sents = S.sentences(S.unquote(ans or ""))
    named, times = set(), {}
    for c, rx in OPEN_RX.items():
        for m in S.mentions(sents, rx):
            if m["pol"] == "pos":
                named.add(c)
                times.setdefault(c, []).extend(spans(m["sent"]))
    bg = {k for k in ("music", "babble") for m in S.mentions(sents, S.BG_TYPE_RX[k]) if m["pol"] == "pos"}
    return {"named": sorted(named), "bg": sorted(bg), "none": bool(NONE_RX.match(ans or "")) and not named and not bg,
            "times": times}


# ------------------------------------------------------------------------------------------------- scoring
def rate(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def verdict(hit, fa) -> str:
    if hit is None or fa is None:
        return "n/a"
    if hit >= HIT_MIN and fa <= FA_MAX and hit - fa >= GAP_HEARS:
        return "hears"
    if hit - fa >= GAP_PARTLY:
        return "partly"
    return "no"


def score(truth: dict, answers: list[dict], items04: list[dict] | None = None) -> tuple[dict, list[dict]]:
    A = {(r["clip_id"], r["version"], r["qid"]): r for r in answers}
    ids = [c for c in truth if any(k[0] == c for k in A)]
    T = {c: truth[c] for c in ids}
    scored = []
    for r in answers:
        t = truth[r["clip_id"]]
        q, ans = r["qid"], r["answer"]
        x = dict(r, group=t["group"], subtype=t["subtype"], language=t["language"])
        if q in ("event_yes", "event_decoy", "music", "voices"):
            x["parsed"] = parse_yes(ans)
        elif q == "room_echo":
            x["parsed"] = parse_echo(ans)
        elif q == "gender":
            x["parsed"] = parse_gender(ans)
            x["right"] = x["parsed"] == t["gender"].lower()
        elif q == "open_sounds":
            x["parsed"] = parse_open(ans)
        elif q == "event_time":
            ev = t["events"][0]
            sp = spans(ans)
            x["parsed"] = sp
            x["inside"], x["overlap"] = timed(sp, ev["start_s"], ev["end_s"])
        scored.append(x)
    X = {(x["clip_id"], x["version"], x["qid"]): x for x in scored}
    get = lambda c, v, q: X.get((c, v, q))
    out = {"clips": len(ids), "answers": len(answers),
           "thresholds": {"hit_min": HIT_MIN, "fa_max": FA_MAX, "gap_hears": GAP_HEARS, "gap_partly": GAP_PARTLY,
                          "time_tolerance_s": TOL_S}}

    # ---- events
    ev_ids = [c for c in ids if T[c]["group"] in ("vocal_event", "sound_event")]
    cat = {c: T[c]["events"][0]["category"] for c in ev_ids}

    def ev_row(cs, decoy_asked):
        yes_a = [get(c, "after", "event_yes")["parsed"] == "yes" for c in cs if get(c, "after", "event_yes")]
        yes_b = [get(c, "before", "event_yes")["parsed"] == "yes" for c in cs if get(c, "before", "event_yes")]
        unclear = sum(get(c, v, "event_yes")["parsed"] == "unclear" for c in cs for v in ("after", "before")
                      if get(c, v, "event_yes"))
        dec = [x["parsed"] == "yes" for x in scored if x["qid"] == "event_decoy" and x["category"] in decoy_asked]
        op_a = [get(c, "after", "open_sounds") for c in cs if get(c, "after", "open_sounds")]
        op_b = [get(c, "before", "open_sounds") for c in cs if get(c, "before", "open_sounds")]
        named_a = [cat[x["clip_id"]] in x["parsed"]["named"] for x in op_a]
        named_b = [cat[x["clip_id"]] in x["parsed"]["named"] for x in op_b]
        other_a = [bool(set(x["parsed"]["named"]) - {cat[x["clip_id"]]}) for x in op_a]
        op_time = []
        for x in op_a:
            c = x["clip_id"]
            if cat[c] in x["parsed"]["named"]:
                ev = T[c]["events"][0]
                op_time.append(timed(x["parsed"]["times"].get(cat[c], []), ev["start_s"], ev["end_s"])[0])
        tq = [get(c, "after", "event_time") for c in cs if get(c, "after", "event_time")]
        hit, fa = rate(yes_a), rate(yes_b)
        return {"clips": len(cs), "hit": hit, "false_alarm": fa, "decoy_yes": rate(dec), "unclear": unclear,
                "open_named_after": rate(named_a), "open_named_before": rate(named_b), "open_other_after": rate(other_a),
                "open_timed_of_named": rate(op_time),
                "time_inside": rate(x["inside"] for x in tq), "time_overlap": rate(x["overlap"] for x in tq),
                "time_unparsed": sum(not x["parsed"] for x in tq),
                "verdict_yes_no": verdict(hit, fa), "verdict_open": verdict(rate(named_a), rate(named_b))}

    out["events"] = {c: ev_row([i for i in ev_ids if cat[i] == c], {c}) for c in CATS if any(cat[i] == c for i in ev_ids)}
    out["events_kind"] = {k: ev_row([i for i in ev_ids if cat[i] in cs], set(cs))
                          for k, cs in (("vocal", VOCAL), ("sound", SOUND), ("all", CATS))
                          if any(cat[i] in cs for i in ev_ids)}

    # ---- hears but denied (round-0 verdicts of notebook 04)
    if items04 is not None:
        v04 = {x["clip_id"]: x["verdict"] for x in items04
               if x.get("view") == "final" and x["item"] in ("vocal_event", "sound_event")}
        rows = []
        for c in ev_ids:
            if c not in v04:
                continue
            ya = get(c, "after", "event_yes")
            yb = get(c, "before", "event_yes")
            oa = get(c, "after", "open_sounds")
            rows.append({"r0": v04[c], "yes": bool(ya and ya["parsed"] == "yes"),
                         "yes_not_before": bool(ya and ya["parsed"] == "yes" and not (yb and yb["parsed"] == "yes")),
                         "open": bool(oa and cat[c] in oa["parsed"]["named"])})
        hb = {"event_clips": len(rows),
              "round0": dict(collections.Counter(r["r0"] for r in rows)),
              "probe_yes": sum(r["yes"] for r in rows),
              "probe_yes_and_round0_denied": sum(r["yes"] and r["r0"] == "contradicted" for r in rows),
              "probe_yes_not_on_original_and_round0_denied": sum(r["yes_not_before"] and r["r0"] == "contradicted"
                                                                 for r in rows),
              "open_named_and_round0_denied": sum(r["open"] and r["r0"] == "contradicted" for r in rows)}
        out["hears_but_denied"] = hb

    # ---- background type (noise clips)
    nz = [c for c in ids if T[c]["group"] == "noise"]
    bg = {}
    for q, want in (("music", "music"), ("voices", "babble")):
        row = {}
        for sub in ("music", "babble", "noise"):
            xs = [get(c, "after", q) for c in nz if T[c]["noise"]["type"] == sub and get(c, "after", q)]
            row[f"yes_on_{sub}"] = rate(x["parsed"] == "yes" for x in xs)
        xb = [get(c, "before", q) for c in nz if get(c, "before", q)]
        row["yes_on_originals"] = rate(x["parsed"] == "yes" for x in xb)
        oa = [get(c, "after", "open_sounds") for c in nz if T[c]["noise"]["type"] == want and get(c, "after", "open_sounds")]
        ob = [get(c, "before", "open_sounds") for c in nz if get(c, "before", "open_sounds")]
        row["open_named_after"] = rate(want in x["parsed"]["bg"] for x in oa)
        row["open_named_before"] = rate(want in x["parsed"]["bg"] for x in ob)
        row["unclear"] = sum(x["parsed"] == "unclear" for x in scored if x["qid"] == q)
        row["verdict_yes_no"] = verdict(row[f"yes_on_{want}"], row["yes_on_originals"])
        row["verdict_open"] = verdict(row["open_named_after"], row["open_named_before"])
        bg[q] = row
    out["background"] = bg

    # ---- room echo
    rm = [c for c in ids if T[c]["group"] == "room"]
    tab = {}
    for name, xs in (("moderate (changed)", [get(c, "after", "room_echo") for c in rm if T[c]["room"]["band"] == "moderate"]),
                     ("strong (changed)", [get(c, "after", "room_echo") for c in rm if T[c]["room"]["band"] == "strong"]),
                     ("originals", [get(c, "before", "room_echo") for c in rm])):
        xs = [x for x in xs if x]
        cnt = collections.Counter(x["parsed"] for x in xs)
        tab[name] = {"n": len(xs), **{k: cnt.get(k, 0) for k in ("none", "slight", "strong", "unclear")}}
    ra = [get(c, "after", "room_echo") for c in rm if get(c, "after", "room_echo")]
    rb = [get(c, "before", "room_echo") for c in rm if get(c, "before", "room_echo")]
    hit = rate(x["parsed"] in ("slight", "strong") for x in ra)
    fa = rate(x["parsed"] in ("slight", "strong") for x in rb)
    want = {"moderate": "slight", "strong": "strong"}
    strength = rate(x["parsed"] == want[T[x["clip_id"]]["room"]["band"]] for x in ra)
    out["room"] = {"table": tab, "echo_on_changed": hit, "echo_on_originals": fa, "strength_right": strength,
                   "verdict": verdict(hit, fa)}

    # ---- gender
    gx = [x for x in scored if x["qid"] == "gender"]
    gr = {"clips": len(gx), "accuracy": rate(x["right"] for x in gx),
          "unclear": sum(x["parsed"] == "unclear" for x in gx),
          "by_true_gender": {g: rate(x["right"] for x in gx if T[x["clip_id"]]["gender"].lower() == g)
                             for g in ("female", "male")},
          "by_group": {g: rate(x["right"] for x in gx if x["group"] == g)
                       for g in dict.fromkeys(T[c]["group"] for c in ids)}}
    if items04 is not None:
        g04 = {x["clip_id"]: x["verdict"] for x in items04 if x.get("view") == "final" and x["item"] == "gender"}
        both = [x for x in gx if x["clip_id"] in g04]
        wrong04 = [x for x in both if g04[x["clip_id"]] != "stated"]
        gr["round0_description_accuracy"] = rate(g04[x["clip_id"]] == "stated" for x in both)
        gr["round0_wrong_clips"] = len(wrong04)
        gr["direct_right_where_round0_wrong"] = sum(x["right"] for x in wrong04)
        gr["direct_wrong_where_round0_right"] = sum(not x["right"] for x in both if g04[x["clip_id"]] == "stated")
    out["gender"] = gr
    return out, scored


# ------------------------------------------------------------------------------------------------- report
def fmt(x):
    return "–" if x is None else f"{x:.2f}" if isinstance(x, float) else str(x)


def table(rows, cols, head=None):
    head = head or cols
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def to_md(s: dict) -> str:
    th = s["thresholds"]
    md = [f"# MOSS probe: does MOSS hear the change when asked directly?\n",
          f"{s['clips']} clips, {s['answers']} answers (one question per call, greedy). **hit** = 'yes' on the changed "
          f"clip, **false alarm** = 'yes' on its original. Verdict: **hears** if hit ≥ {th['hit_min']}, false alarm ≤ "
          f"{th['fa_max']} and hit − false alarm ≥ {th['gap_hears']}; **partly** if hit − false alarm ≥ "
          f"{th['gap_partly']}; else **no**. Times: inside the event span ± {th['time_tolerance_s']} s (Rime's rule).\n"]
    if s.get("events_kind"):
        md.append("## Events: yes/no question, open question, time\n")
        cols = ["clips", "hit", "false_alarm", "decoy_yes", "open_named_after", "open_named_before", "open_other_after",
                "open_timed_of_named", "time_inside", "time_overlap", "verdict_yes_no", "verdict_open"]
        head = ["set", "clips", "hit", "false alarm", "decoy yes", "open: named (changed)", "open: named (original)",
                "open: other category", "open: timed (of named)", "time inside ±0.25 s", "time overlap",
                "verdict (yes/no)", "verdict (open)"]
        rows = [dict(r, set=k) for k, r in s["events_kind"].items()] + [dict(r, set=k) for k, r in s["events"].items()]
        md.append(table(rows, ["set"] + cols, head) + "\n")
        md.append("decoy yes = 'yes' when asked about this category on a clip that has another event inserted.\n")
    if "hears_but_denied" in s:
        hb = s["hears_but_denied"]
        md.append("## Hears but denied: probe vs the round-0 description (notebook 04)\n")
        md.append(f"- event clips: {hb['event_clips']}; round-0 verdicts: {hb['round0']}")
        md.append(f"- MOSS says 'yes' to the inserted category: {hb['probe_yes']}")
        md.append(f"- ... and the round-0 description denied an event: **{hb['probe_yes_and_round0_denied']}**"
                  f" (of those, 'no' on the original: {hb['probe_yes_not_on_original_and_round0_denied']})")
        md.append(f"- MOSS names the category in the open answer and the round-0 description denied an event: "
                  f"**{hb['open_named_and_round0_denied']}**\n")
    if s.get("background"):
        md.append("## Background type (noise clips)\n")
        cols = ["yes_on_music", "yes_on_babble", "yes_on_noise", "yes_on_originals", "open_named_after",
                "open_named_before", "unclear", "verdict_yes_no", "verdict_open"]
        head = ["question", "yes: music clips", "yes: babble clips", "yes: noise clips", "yes: originals",
                "open: named (changed)", "open: named (original)", "unclear", "verdict (yes/no)", "verdict (open)"]
        md.append(table([dict(r, q=k) for k, r in s["background"].items()], ["q"] + cols, head) + "\n")
    if s.get("room", {}).get("table"):
        r = s["room"]
        md.append("## Room echo (room clips)\n")
        md.append(table([dict(v, set=k) for k, v in r["table"].items()], ["set", "n", "none", "slight", "strong", "unclear"]))
        md.append(f"\necho (slight or strong) on changed clips {fmt(r['echo_on_changed'])}, on originals "
                  f"{fmt(r['echo_on_originals'])}; strength right (moderate → slight, strong → strong) "
                  f"{fmt(r['strength_right'])}; verdict **{r['verdict']}**\n")
    g = s["gender"]
    md.append("## Gender: direct question vs the round-0 description\n")
    md.append(f"- direct question: accuracy {fmt(g['accuracy'])} on {g['clips']} clips (unclear {g['unclear']}); "
              f"female {fmt(g['by_true_gender']['female'])}, male {fmt(g['by_true_gender']['male'])}")
    if "round0_description_accuracy" in g:
        md.append(f"- round-0 description: accuracy {fmt(g['round0_description_accuracy'])}; on its "
                  f"{g['round0_wrong_clips']} wrong clips the direct question is right on "
                  f"{g['direct_right_where_round0_wrong']}; it is wrong on {g['direct_wrong_where_round0_right']} clips "
                  f"the description got right")
    md.append("- by group: " + ", ".join(f"{k} {fmt(v)}" for k, v in g["by_group"].items()) + "\n")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items04", help="notebook 04 score/items.jsonl (round-0 verdicts), for 'hears but denied'")
    a = ap.parse_args()
    truth = {t["clip_id"]: t for t in S.load_jsonl(a.truth)}
    answers = S.load_jsonl(a.answers)
    unknown = {r["clip_id"] for r in answers} - set(truth)
    assert not unknown, f"{len(unknown)} answered clips are not in {a.truth}"
    items04 = S.load_jsonl(a.items04) if a.items04 else None
    summ, scored = score(truth, answers, items04)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), indent=1)
    (out / "summary.md").write_text(to_md(summ), encoding="utf-8")
    with open(out / "scored.jsonl", "w", encoding="utf-8") as fh:
        for x in scored:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    k = summ.get("events_kind", {}).get("all", {})
    print(f"probe scored: {summ['clips']} clips, {summ['answers']} answers; events hit {fmt(k.get('hit'))} / false "
          f"alarm {fmt(k.get('false_alarm'))} -> {k.get('verdict_yes_no', 'n/a')}; gender {fmt(summ['gender']['accuracy'])}"
          f" -> {out}", flush=True)


if __name__ == "__main__":
    main()
