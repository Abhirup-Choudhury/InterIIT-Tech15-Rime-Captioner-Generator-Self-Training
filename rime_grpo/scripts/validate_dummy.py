#!/usr/bin/env python
"""Validate data/dummy/{samples,question_bank,anchors}.jsonl. Exits non-zero on any error.

Run:  .venv/bin/python -I scripts/validate_dummy.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DUMMY = ROOT / "data" / "dummy"


def load(name):
    return [json.loads(line) for line in open(DUMMY / name, encoding="utf-8") if line.strip()]


def main():
    errors, warnings = [], []
    samples = {s["clip_id"]: s for s in load("samples.jsonl")}
    bank = {b["clip_id"]: b for b in load("question_bank.jsonl")}
    anchors = {a["clip_id"]: a for a in load("anchors.jsonl")}

    for name, d in (("question_bank", bank), ("anchors", anchors)):
        if set(d) != set(samples):
            errors.append(f"{name}: clip ids differ from samples.jsonl: {sorted(set(d) ^ set(samples))}")

    letters, kinds, dims = Counter(), Counter(), Counter()
    k_per_clip, m_per_clip = [], []
    for c, s in samples.items():
        if not (ROOT / s["wav"]).exists():
            errors.append(f"{c}: wav missing: {s['wav']}")
        qs = bank.get(c, {}).get("questions", [])
        k_per_clip.append(len(qs))
        if not 8 <= len(qs) <= 14:
            errors.append(f"{c}: {len(qs)} questions (want 8-14)")
        if len({x["qid"] for x in qs}) != len(qs):
            errors.append(f"{c}: duplicate qid")
        for x in qs:
            tag = f"{c}/{x['qid']}"
            if x["passage"].count("[BLANK]") != 1:
                errors.append(f"{tag}: passage needs exactly one [BLANK]")
            o = x["options"]
            if list(o) != list("ABCDE"):
                errors.append(f"{tag}: options must be A-E in order, got {list(o)}")
                continue
            if o["E"] != "Not given":
                errors.append(f"{tag}: E must be 'Not given'")
            texts = [o[k].strip().lower() for k in "ABCD"]
            if len(set(texts)) != 4 or any(not t for t in texts):
                errors.append(f"{tag}: A-D options must be 4 distinct non-empty strings")
            if x["answer"] not in "ABCD":
                errors.append(f"{tag}: answer must be one of A-D, got {x['answer']!r}")
            if x["kind"] not in ("heard", "measured"):
                errors.append(f"{tag}: kind must be heard|measured")
            # numeric options should be clearly apart (>= 20 %), so the examiner can tell them apart
            nums = [float(t) for t in texts if re.fullmatch(r"\d+(\.\d+)?", t)]
            if len(nums) == 4:
                srt = sorted(nums)
                if any(b < a * 1.2 for a, b in zip(srt, srt[1:]) if a > 0):
                    warnings.append(f"{tag}: numeric options closer than 20 %: {srt}")
            letters[x["answer"]] += 1
            kinds[x["kind"]] += 1
            dims[x["dimension"]] += 1

        a = anchors.get(c, {})
        items = a.get("anchors", [])
        m_per_clip.append(len(items))
        dur = s["duration_s"]
        if not 2 <= len(items) <= 6:
            errors.append(f"{c}: {len(items)} anchors (want 2-6)")
        if abs(a.get("duration_s", -1) - dur) > 1e-6:
            errors.append(f"{c}: anchors duration_s differs from samples")
        descs = [x["event"].strip().lower() for x in items]
        if len(set(descs)) != len(descs):
            errors.append(f"{c}: two anchors share the same event description")
        for x in items:
            tag = f"{c}/{x['aid']}"
            if not (0.0 <= x["start"] <= x["end"] <= dur + 0.05):
                errors.append(f"{tag}: need 0 <= start <= end <= duration ({x['start']}, {x['end']}, {dur})")
            if x["kind"] == "point" and x["start"] != x["end"]:
                errors.append(f"{tag}: point anchor needs start == end")
            if x["kind"] == "interval" and x["end"] - x["start"] < 0.15:
                errors.append(f"{tag}: interval shorter than 0.15 s; use a point anchor")
            if x["kind"] not in ("interval", "point"):
                errors.append(f"{tag}: kind must be interval|point")
        # two interval anchors with (nearly) the same span would make the events indistinguishable by time alone
        iv = [(x["start"], x["end"], x["aid"]) for x in items if x["kind"] == "interval"]
        for i in range(len(iv)):
            for j in range(i + 1, len(iv)):
                (s1, e1, a1), (s2, e2, a2) = iv[i], iv[j]
                inter = max(0.0, min(e1, e2) - max(s1, s2))
                union = max(e1, e2) - min(s1, s2)
                if union > 0 and inter / union > 0.9:
                    warnings.append(f"{c}: anchors {a1} and {a2} cover almost the same span")

    total = sum(letters.values())
    if total:
        for k in "ABCD":
            share = letters[k] / total
            if not 0.15 <= share <= 0.35:
                errors.append(f"answer letter {k} used {share:.0%} of the time (want 15-35 %)")

    print(f"clips: {len(samples)}   questions: {total} (per clip {min(k_per_clip)}-{max(k_per_clip)})   "
          f"anchors: {sum(m_per_clip)} (per clip {min(m_per_clip)}-{max(m_per_clip)})")
    print("answer letters:", dict(sorted(letters.items())))
    print("kinds:", dict(kinds), f"-> heard share {kinds['heard'] / max(total, 1):.0%}")
    print("dimensions:", dict(dims.most_common()))
    for w in warnings:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print("OK" if not errors else f"{len(errors)} error(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
