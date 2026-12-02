"""Weak points of the captioner after the round-0 + probe pipeline: every point still lost on the transform dev set,
by cause, and the training priority list for round 1.

    python weak_points.py --truth dev_tx/truth.jsonl --answers ask/answers.jsonl --items score_final/items.jsonl
                          --captions final/captions_final.jsonl [--dsp zs_data_tx/dsp] --out weak

The truth is read here only (after the pipeline ran). Per clip, the frozen scorer's verdicts (final view) give the loss:
a true item not stated costs 1/n_true of the clip, a contradicted one 2/n_true (the credit and the penalty), a false
item 1/n_true; "points at stake" = that loss summed over clips, x10 / clips (Rime points of the mean; an upper bound
where a clip's score is floored at 0). Each lost item gets a cause from MOSS's own answers (add_probe.load_answers:
the questions a pipeline asks, on the changed clip):
  moss  MOSS does not hear it: the event not named in its open answer, music / voices "no", the wrong gender or
        language, a time outside the span, a false event        -> round-1 training data
  code  MOSS said it but the description lost it                -> a pipeline fix
  dsp   a DSP sentence (noise level, room, phone, pitch) is missing or wrong -> a DSP fix (MOSS cannot tell dry from
        reverberant in notebook 05, so room is a DSP fix first)
Outputs in --out: weak_points.md, weak_points.json.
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
import add_probe as AP         # noqa: E402
import probe_score as PS       # noqa: E402
import score_tx as S           # noqa: E402

FALSE_ITEMS = ("invented_event", "wrong_event")


def loss_of(verdict: str, item: str, n_true: int) -> float:
    if item in FALSE_ITEMS:
        return 1.0 / n_true if verdict == "asserted" else 0.0
    return {"stated": 0.0, "contradicted": 2.0}.get(verdict, 1.0) / n_true


def room_line(text: str) -> str:
    m = re.search(r"Room: ([^.]*)", text or "")
    if not m:
        return "none"
    return "dry" if re.search(r"\bdry\b", m.group(1)) else "reverb"


def cause(x: dict, t: dict, f: dict, text: str) -> tuple[str, str]:
    """(kind, key) of one lost item: kind moss / code / dsp; key = what to train or fix."""
    item, g = x["item"], t["group"]
    if item == "language":
        return "moss", "language ID"
    if item == "gender":
        if f["gender"] == t["gender"].lower():
            return "code", "gender heard, description kept the wrong one"
        return "moss", "gender" if f["gender"] else "gender (no clear answer)"
    if item in ("vocal_event", "sound_event", "vocal_event_time", "sound_event_time"):
        c = t["events"][0]["category"]
        named = c in [e[0] for e in f["events"]]
        if item.endswith("_time"):
            return ("moss", f"time: {c}") if named else ("moss", f"event: {c}")
        return ("code", f"event heard, lost: {c}") if named else ("moss", f"event: {c}")
    if item in FALSE_ITEMS:
        return "moss", "false event: " + (x.get("note") or "?")
    if item == "noise_type":
        sub = t["noise"]["type"]
        if sub in ("music", "babble"):
            heard = f["music"] if sub == "music" else f["voices"]
            return ("code", f"background heard, lost: {sub}") if heard else ("moss", f"background: {sub}")
        return "dsp", "noise floor line"
    if item == "noise_level":
        return "dsp", "noise level"
    if item in ("reverb", "reverb_strength"):
        rl = room_line(text)
        return "dsp", {"none": "room: no room line (SNR gate)", "dry": "room: DSP says dry"}.get(rl, "room: strength band")
    if item == "phone":
        return "dsp", "phone channel"
    if item == "pitch":
        return "dsp", "pitch"
    return "dsp", item


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--items", required=True, help="score_tx items.jsonl of the final descriptions")
    ap.add_argument("--captions", required=True, help="the final descriptions (captions_final / captions_A)")
    ap.add_argument("--dsp", help="zs_prepare dsp/ folder (median pitch for the gender errors)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    truth = {t["clip_id"]: t for t in S.load_jsonl(a.truth)}
    caps = {r["clip_id"]: r for r in S.load_jsonl(a.captions)}
    A = AP.load_answers(a.answers)
    items = [x for x in S.load_jsonl(a.items) if x.get("view", "final") == "final"]
    by_clip = collections.defaultdict(list)
    for x in items:
        by_clip[x["clip_id"]].append(x)
    ids = [c for c in caps if c in by_clip]
    F = {c: AP.facts_of(c, A) for c in ids}
    N = len(ids)

    lost = []                                   # one row per lost item
    for c in ids:
        xs = by_clip[c]
        n_true = len({x["item"] for x in xs if x["item"] not in FALSE_ITEMS})
        for x in xs:
            l = loss_of(x["verdict"], x["item"], n_true)
            if l > 0:
                kind, key = cause(x, truth[c], F[c], caps[c]["description"])
                lost.append({"clip_id": c, "group": truth[c]["group"], "item": x["item"], "verdict": x["verdict"],
                             "kind": kind, "key": key, "points": 10 * l / N})
    pts = lambda rows: round(sum(r["points"] for r in rows), 3)
    total = pts(lost)

    # ---- tables
    by_kind = {k: pts([r for r in lost if r["kind"] == k]) for k in ("moss", "code", "dsp")}
    keys = collections.defaultdict(list)
    for r in lost:
        keys[(r["kind"], r["key"])].append(r)
    by_key = sorted(({"kind": k, "key": kk, "items": len(v), "clips": len({r["clip_id"] for r in v}), "points": pts(v)}
                     for (k, kk), v in keys.items()), key=lambda d: -d["points"])
    ev = []
    for cat in S.VOCAL_CATS + S.SOUND_CATS:
        cs = [c for c in ids if truth[c]["events"] and truth[c]["events"][0]["category"] == cat]
        if not cs:
            continue
        v = {c: {x["item"]: x["verdict"] for x in by_clip[c]} for c in cs}
        grp = truth[cs[0]]["group"]
        ev.append({"category": cat, "clips": len(cs),
                   "named_by_moss": sum(cat in [e[0] for e in F[c]["events"]] for c in cs),
                   "stated": sum(v[c][grp] == "stated" for c in cs),
                   "timed_inside": sum(v[c][grp + "_time"] == "stated" for c in cs),
                   "still_denied": sum(v[c][grp] == "contradicted" for c in cs),
                   "points": pts([r for r in lost if r["clip_id"] in cs and r["item"].startswith(grp)])})
    bg = {}
    for q in ("music", "voices"):
        asked = [c for c in ids if (c, q) in A]
        non_noise = [c for c in asked if truth[c]["group"] != "noise"]
        row = {f"yes_on_{s}": PS.rate(F[c][q] for c in asked if truth[c]["group"] == "noise" and truth[c]["noise"]["type"] == s)
               for s in ("music", "babble", "noise")}
        row.update(asked=len(asked), non_noise_clips_asked=len(non_noise),
                   false_alarm_non_noise=PS.rate(F[c][q] for c in non_noise))
        bg[q] = row
    room = {}
    for band in ("moderate", "strong"):
        cs = [c for c in ids if truth[c]["group"] == "room" and truth[c]["room"]["band"] == band]
        rl = collections.Counter(room_line(caps[c]["description"]) for c in cs)
        v = {c: {x["item"]: x["verdict"] for x in by_clip[c]} for c in cs}
        room[band] = {"clips": len(cs), "room_line": dict(rl), "reverb_stated": sum(v[c]["reverb"] == "stated" for c in cs),
                      "strength_stated": sum(v[c]["reverb_strength"] == "stated" for c in cs)}

    def pitch(c):
        if not a.dsp:
            return None
        p = Path(a.dsp) / f"{c}.json"
        return json.load(open(p, encoding="utf-8"))["fresh"].get("median_pitch_hz") if p.is_file() else None

    gerr = [{"clip_id": c, "group": truth[c]["group"], "true": truth[c]["gender"].lower(),
             "description": next(x["note"] for x in by_clip[c] if x["item"] == "gender"), "direct_answer": F[c]["gender"],
             "median_pitch_hz": pitch(c)}
            for c in ids if any(x["item"] == "gender" and x["verdict"] != "stated" for x in by_clip[c])]
    lerr = [{"clip_id": c, "group": truth[c]["group"], "true": truth[c]["language"],
             "said": next(x["note"] for x in by_clip[c] if x["item"] == "language")}
            for c in ids if any(x["item"] == "language" and x["verdict"] != "stated" for x in by_clip[c])]
    over300 = sum(len(caps[c]["description"].split()) > 300 for c in ids)

    moss_keys = [d for d in by_key if d["kind"] == "moss"]
    m_total = sum(d["points"] for d in moss_keys) or 1.0
    priority = [dict(d, share=round(d["points"] / m_total, 3)) for d in moss_keys]
    out_json = {"clips": N, "points_lost": total, "by_kind": by_kind, "by_key": by_key, "events": ev, "background": bg,
                "room": room, "gender_errors": gerr, "language_errors": lerr, "descriptions_over_300_words": over300,
                "training_priority": priority,
                "note": "points = Rime points (x10) of the mean clip score lost; an upper bound where a clip is floored at 0"}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(out_json, open(out / "weak_points.json", "w", encoding="utf-8"), indent=1)

    f2 = lambda x: "–" if x is None else f"{x:.2f}"
    md = ["# Weak points after the round-0 + probe pipeline\n",
          f"{N} clips; points still lost (x10, upper bound): **{total:.2f}** — MOSS does not hear it **{by_kind['moss']:.2f}**, "
          f"lost by the code {by_kind['code']:.2f}, DSP {by_kind['dsp']:.2f}.\n",
          "## Training priority (MOSS does not hear it → round-1 data, weight = share)\n",
          "| # | what | clips | points | share |", "|---|---|---|---|---|"]
    md += [f"| {i} | {d['key']} | {d['clips']} | {d['points']:.2f} | {100 * d['share']:.0f}% |" for i, d in enumerate(priority, 1)]
    md += ["\n## Fixes outside training\n", "| kind | what | clips | points |", "|---|---|---|---|"]
    md += [f"| {d['kind']} | {d['key']} | {d['clips']} | {d['points']:.2f} |" for d in by_key if d["kind"] != "moss"]
    md += ["\n## Events per category\n", "| category | clips | named by MOSS | stated | timed ±0.25 s | still denied | points |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| {e['category']} | {e['clips']} | {e['named_by_moss']} | {e['stated']} | {e['timed_inside']} | {e['still_denied']} | "
           f"{e['points']:.2f} |" for e in ev]
    md += ["\n## Background questions\n", "| question | asked | yes: music clips | yes: babble clips | yes: noise clips | "
           "non-noise clips asked | false alarm on them |", "|---|---|---|---|---|---|---|"]
    md += [f"| {q} | {r['asked']} | {f2(r['yes_on_music'])} | {f2(r['yes_on_babble'])} | {f2(r['yes_on_noise'])} | "
           f"{r['non_noise_clips_asked']} | {f2(r['false_alarm_non_noise'])} |" for q, r in bg.items()]
    md += ["\n## Room\n", "| band | clips | room line in the description | reverb stated | strength stated |", "|---|---|---|---|---|"]
    md += [f"| {b} | {r['clips']} | {r['room_line']} | {r['reverb_stated']} | {r['strength_stated']} |" for b, r in room.items()]
    md += [f"\n## Gender errors ({len(gerr)})\n", "| clip | group | true | description | direct answer | median pitch Hz |",
           "|---|---|---|---|---|---|"]
    md += [f"| {g['clip_id']} | {g['group']} | {g['true']} | {g['description']} | {g['direct_answer']} | {g['median_pitch_hz']} |"
           for g in gerr]
    md += [f"\n## Language errors ({len(lerr)})\n"] + [f"- {x['clip_id']} ({x['group']}): {x['true']} → {x['said']}" for x in lerr]
    md += [f"\nDescriptions over Rime's 300-word cut: {over300}/{N} (a pipeline fix: the tail after word 300 is never read)."]
    (out / "weak_points.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"weak points: {total:.2f} points still lost (MOSS {by_kind['moss']:.2f}, code {by_kind['code']:.2f}, "
          f"DSP {by_kind['dsp']:.2f}); top training needs: " +
          ", ".join(f"{d['key']} {100 * d['share']:.0f}%" for d in priority[:5]) + f" -> {out}", flush=True)


if __name__ == "__main__":
    main()
