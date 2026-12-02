"""Score converter runs on a calibration split (CPU, stdlib only).

  python -m calib.evaluate --set calib/data/tune.jsonl --runs calib/runs/v1 calib/runs/v2 --out calib/eval [--gold calib/data/gold.jsonl]

Automatic checks (no annotation needed), per clip and per run:
  valid      share of calls that returned parsable JSON; invalid claims (unknown atom/value) are counted
  grounded   claim evidence is found in the description (fuzzy) -> otherwise ADDED (unsupported)
  coverage   share of description clauses quoted by at least one claim -> uncovered clauses are MISSED
  numbers    every number+unit in the text appears in some claim (recall); claim numbers not in the text (added)
  times      claim times appear in the text (else invented); sentences with a time span whose claims have no time
  polarity   negation cue in the evidence <-> polarity absent
  hedge      hedge cue in the evidence's clause <-> hedged true
  other      share of claims with value other or atom unmapped
With --gold (same claim format, per clip_id): precision / recall / F1 by atom+value(+time), plus value, polarity,
hedge and time errors on matched atoms.

Writes <out>/leaderboard.md, per_clip.csv, issues.csv (one row per problem: the review sheet).

EVAL_VERSION eval-2 (2026-11-28) fixed false alarms seen on the first real run:
  1. a number inside an absent claim's evidence ("no pauses of 200 ms or more") counts as recalled
  2. a clause made of time spans ("3.8-7.9 s") is covered when every span is some claim's start/end
  3. number words: "four and a half semitones" = 4.5, "half a semitone" = 0.5
  4. negation cue + a value that already means "not there" (wideband "no band limit", reaction none, ...) is not a
     polarity error; a count claim ("three breath groups, 0.0-1.8 s, ...") does not need its own time
  5. coverage overlap is scaled to the shorter of clause and evidence (long quotes cover short clauses; one-word
     header clauses such as "Hindi" can be covered)
  (coverage is computed on the union of all group outputs of a clip, as load_runs merges them)
EVAL_VERSION eval-3: grounding is verbatim (see found_in); scattered fuzzy blocks no longer count.
EVAL_VERSION eval-4 (false alarms verified on prompts_5): rate shorthand "6.7/s", "~5.3 syl/s"; unit-less decimals in a
  pace sentence ("slowing to 4.6 in the second") are syll_per_s; "one and two semitones" gives both numbers; every
  "N s" / "between A and B" in the text is a time ("through 9.26 s", "continues to 6.83 s"); negation cues add
  neither / nor / devoid / digital silence, and "without interfering / affecting / intruding" is not a negation;
  section headers ("Channel and space", "The voice") are not clauses.
EVAL_VERSION eval-5: a missed clause or missed number earns MISSED_CREDIT = -0.5 instead of 0 in coverage and
  number_recall (floored at 0 per description).
"""
import argparse
import csv
import json
import os
import re
from difflib import SequenceMatcher

EVAL_VERSION = "eval-5"
# Credit of a missed item (a description clause no claim quotes, a number of the text in no claim). A covered item
# earns 1. eval-1..4: 0.0; eval-5 (2026-11-28, scoring change): -0.5, so leaving information out costs more than
# not earning it. coverage / number_recall = max(0, (covered + MISSED_CREDIT x missed) / total).
MISSED_CREDIT = -0.5
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ATOMS = json.load(open(os.path.join(ROOT, "schema", "atoms_v3.json")))["atoms"]

NEG = re.compile(r"\b(no|not|without|never|none|nothing|absent|lacks?|lacking|free of|neither|nor|devoid)\b|almost no\b"
                 r"|\bdigital silence\b", re.I)
NOT_NEG = re.compile(r"\bwithout (?:interfer|affect|intrud|disrupt|interrupt|distract|mask)\w*", re.I)
HEDGE = re.compile(r"\b(seems?|seemingly|perhaps|possibly|likely|may|might|suggests?|suggesting|apparently|probably|appears? to)\b", re.I)
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "eleven": 11, "twelve": 12, "half": 0.5}
UNIT_PAT = [  # (regex on text, canonical unit)
    (r"k\s?hz\b", "kHz"), (r"hz\b", "Hz"), (r"semitones?\b|st\b", "st"), (r"ms\b|milliseconds?\b", "ms"),
    (r"db\b", "dB"), (r"syllables? (?:a|per) second|syl{1,2}(?:ables?)?\s*/\s*s\b|/\s*s\b", "syll_per_s"),
    (r"%|per ?cent", "pct")]
RATE_SENT = re.compile(r"syllab|\bpace\b|\brate\b|/\s*s\b|\bsyl", re.I)
NOT_RATE_UNIT = re.compile(r"(?:s|sec|seconds?|ms|hz|khz|db|st|semitones?|%|per ?cent)\b|[–-]\s*\d", re.I)
TIME_ANY = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b")
BETWEEN = re.compile(r"between (\d+(?:\.\d+)?) and (\d+(?:\.\d+)?)", re.I)
HEADER = re.compile(r"^(?:channel and space|channel|space|the voice|voice|the delivery|delivery|timing|speaker|prosody)$", re.I)
NUM = r"(\d+(?:\.\d+)?|" + "|".join(WORDNUM) + r")"
SPAN = re.compile(r"(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)\s*s\b")
POINT = re.compile(r"\bat (\d+(?:\.\d+)?)(?:\s*s\b| and)")
NEG_VALUES = {("bandwidth", "wideband"), ("reverb", "none"), ("reaction_to_noise", "none"), ("addressee", "none"),
              ("affect", "neutral"), ("loudness", "stable"), ("phrase_ending", "level"), ("noise", "digital_silence")}
STOP = set("a an the of and or in on at to with by for is are was were be its it her his their this that from as "
           "than then into over under after before about around near roughly".split())


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower())]


def content(s):
    return [w for w in toks(s) if w not in STOP]


def numval(x):
    return WORDNUM.get(x.lower(), None) if not re.match(r"\d", x) else float(x)


HALF = re.compile(r"\b(" + "|".join(k for k in WORDNUM if k != "half") + r"|\d+) and a half\b", re.I)


def number_words(desc):
    """'four and a half semitones' -> '4.5 semitones'; 'half a semitone' -> '0.5 semitone'."""
    desc = HALF.sub(lambda m: f"{numval(m.group(1)) + 0.5:g}", desc)
    return re.sub(r"\bhalf an? (?=semitone|second|db\b|decibel)", "0.5 ", desc, flags=re.I)


def text_numbers(desc):
    """number+unit mentions in the description -> list of (value, unit, text)."""
    desc = number_words(desc)
    out = []
    for m in re.finditer(r"(?<![\d.])" + NUM + r"(?:\s*(?:to|and|or|–|-)\s*" + NUM + r")?\s*", desc, flags=re.I):
        rest = desc[m.end():m.end() + 25].lower()
        for pat, unit in UNIT_PAT:
            if re.match(pat, rest):
                for g in (m.group(1), m.group(2)):
                    if g:
                        out.append((numval(g), unit, desc[m.start():m.end() + 10].strip()))
                break
        else:
            # "slowing to 4.6 in the second", "second 7.3": a bare decimal in a sentence about pace is a rate
            g = m.group(1)
            if (m.group(2) is None and re.fullmatch(r"\d+\.\d+", g) and 1.5 <= float(g) <= 12
                    and not NOT_RATE_UNIT.match(rest) and RATE_SENT.search(_sentence_at(desc, m.start()))):
                out.append((float(g), "syll_per_s", desc[m.start():m.end() + 10].strip()))
    for m in re.finditer(r"\ban octave\b", desc, re.I):
        out.append((12.0, "st", m.group(0)))
    return [o for o in out if o[0] is not None]


def _sentence_at(desc, i):
    a = max(desc.rfind(".", 0, i - 1) if i > 1 else -1, desc.rfind(";", 0, i))
    b = min([x for x in (desc.find(". ", i), desc.find(";", i)) if x >= 0] or [len(desc)])
    return desc[a + 1:b]


def to_unit(v, from_u, to_u):
    if from_u == to_u:
        return v
    if from_u == "kHz" and to_u == "Hz":
        return v * 1000
    if from_u == "Hz" and to_u == "kHz":
        return v / 1000
    return None


def close(a, b, unit):
    tol = {"Hz": max(2, 0.03 * abs(b)), "kHz": 0.15, "st": 0.6, "ms": max(15, 0.05 * abs(b)), "dB": 1.0,
           "syll_per_s": 0.25, "pct": 3}.get(unit, 0.05 * abs(b) + 0.01)
    return abs(abs(a) - abs(b)) <= tol


DURATION_ONLY = re.compile(r"^\(?\d+(?:\.\d+)?\s*s\)?$")


def clauses(desc):
    """Fact-sized pieces: split at . ; : and commas; drop the bare clip length; merge tiny fragments back."""
    parts = re.split(r"(?<=[.;:])\s+|,\s+|\s+\(|\)", desc)
    out = []
    for p in parts:
        p = p.strip(" ,.;:()")
        if not p or DURATION_ONLY.match(p) or HEADER.match(p):
            continue
        if len(content(p)) < 2 and out:
            out[-1] += ", " + p
        elif len(content(p)) >= 1:
            out.append(p)
    return out


def covers(ev, ct):
    """A claim quotes a clause when most of the clause's content words are in its evidence (scaled to the shorter of
    the two, so a long quote covers a short clause, and a one-word clause such as "Hindi" can be covered)."""
    if not ct:
        return False
    return len(ev & ct) >= max(1 if len(ct) == 1 else 2, 0.6 * min(len(ev), len(ct)))


def _norm(s):
    s = s.lower().replace("–", "-").replace("—", "-").replace("’", "'")
    return re.sub(r"\s+", " ", s).strip(" .,;:\"'")


def found_in(evidence, desc):
    """1.0 when the evidence is in the description verbatim (case, dashes and spaces normalised; pieces joined with
    "..." each verbatim). Otherwise the share of the evidence covered by its LONGEST contiguous match: eval-1/2 summed
    scattered blocks, so "narrowband" scored 1.0 from "narrow range" + "wideband" and "quiet than the rest" passed."""
    if not evidence:
        return 0.0
    d = _norm(desc)
    parts = [_norm(p) for p in re.split(r"\.\.\.|…", evidence)]
    parts = [p for p in parts if p]
    if parts and all(p in d for p in parts):
        return 1.0
    e = _norm(evidence)
    m = SequenceMatcher(None, e, d, autojunk=False).find_longest_match(0, len(e), 0, len(d))
    return m.size / max(1, len(e))


def sentence_of(evidence, desc):
    for s in re.split(r"(?<=[.;])\s+", desc):
        if evidence and evidence.lower()[:25] in s.lower():
            return s
    return ""


def load_runs(run_dir):
    claims, calls = {}, []
    for f in sorted(os.listdir(run_dir)):
        if f.startswith("raw_") and f.endswith(".jsonl"):
            for l in open(os.path.join(run_dir, f), encoding="utf-8"):
                r = json.loads(l)
                calls.append(r)
                claims.setdefault(r["clip_id"], []).extend(dict(c, _group=r["group"]) for c in r["claims"])
    return claims, calls


def _credit(total, missed, missed_credit):
    """Share of items earned when covered items earn 1 and missed items earn missed_credit (floored at 0)."""
    if not total:
        return 1.0
    return max(0.0, ((total - missed) + missed_credit * missed) / total)


def eval_clip(desc, cl, issues, run, cid, missed_credit=None):
    missed_credit = MISSED_CREDIT if missed_credit is None else missed_credit
    m = {}
    conv = [c for c in cl]
    # grounded / added
    g = [found_in(c.get("evidence", ""), desc) for c in conv]
    added = [c for c, s in zip(conv, g) if s < 0.75]
    for c in added:
        issues.append([run, cid, "added", c["atom"], c.get("value", c.get("number")), c.get("evidence", ""), "evidence not in description"])
    m["claims"] = len(conv)
    m["grounded"] = 1 - len(added) / max(1, len(conv))
    # coverage / missed
    cls = clauses(desc)
    ev_toks = [set(content(c.get("evidence", ""))) for c in conv if c not in added]
    missed = []
    claim_spans = [(c["start"], c.get("end", c["start"])) for c in conv if c not in added
                   and isinstance(c.get("start"), (int, float)) and isinstance(c.get("end", c["start"]), (int, float))]
    for s in cls:
        ct = set(content(s))
        hit = any(covers(e, ct) for e in ev_toks if e)
        spans = SPAN.findall(s)
        if not hit and spans:          # a clause made of time spans is covered when every span is some claim's time
            hit = all(any(abs(float(a) - cs) <= 0.11 and abs(float(b) - ce) <= 0.11 for cs, ce in claim_spans)
                      for a, b in spans)
        if not hit:
            missed.append(s)
            issues.append([run, cid, "missed_clause", "", "", s, "no claim quotes this clause"])
    m["coverage"] = _credit(len(cls), len(missed), missed_credit)
    # numbers
    tn = text_numbers(desc)
    cn = [(c["number"], ATOMS[c["atom"]].get("unit"), c) for c in conv if isinstance(c.get("number"), (int, float))]
    absent_nums = {float(x) for c in conv if c.get("polarity") == "absent"
                   for x in re.findall(r"\d+(?:\.\d+)?", number_words(c.get("evidence", "")))}
    rec = 0
    for v, u, t in tn:
        ok = any(cu and to_unit(v, u, cu) is not None and close(cv, to_unit(v, u, cu), cu) for cv, cu, _ in cn)
        ok = ok or v in absent_nums    # "no pauses of 200 ms or more": the number lives in an absent claim's evidence
        if not ok and u == "st":   # semitone numbers sometimes sit in phrase_ending/pitch_range: already checked
            pass
        rec += ok
        if not ok:
            issues.append([run, cid, "missed_number", "", f"{v} {u}", t, "number in text, in no claim"])
    m["number_recall"] = _credit(len(tn), len(tn) - rec, missed_credit)
    fab = 0
    for cv, cu, c in cn:
        ok = any(cu and to_unit(v, u, cu) is not None and close(cv, to_unit(v, u, cu), cu) for v, u, _ in tn)
        if not ok:
            fab += 1
            issues.append([run, cid, "added_number", c["atom"], f"{cv} {cu}", c.get("evidence", ""), "claim number not in text"])
    m["number_precision"] = 1 - fab / len(cn) if cn else 1.0
    # times
    times = ({float(x) for s in SPAN.findall(desc) for x in s} | {float(x) for x in POINT.findall(desc)}
             | {float(x) for x in TIME_ANY.findall(desc)} | {float(x) for s in BETWEEN.findall(desc) for x in s})
    inv = 0
    nt = 0
    for c in conv:
        for k in ("start", "end"):
            if isinstance(c.get(k), (int, float)):
                nt += 1
                if not any(abs(c[k] - t) <= 0.11 for t in times):
                    inv += 1
                    issues.append([run, cid, "invented_time", c["atom"], f"{k}={c[k]}", c.get("evidence", ""), "time not in text"])
    m["time_precision"] = 1 - inv / nt if nt else 1.0
    drop = 0
    nd = 0
    for c in conv:
        s = sentence_of(c.get("evidence", ""), desc)
        if s and SPAN.search(c.get("evidence", "")) and c.get("start") is None and c.get("count") is None:
            drop += 1
            issues.append([run, cid, "time_dropped", c["atom"], c.get("value", ""), c.get("evidence", ""), "evidence has a time span, claim has none"])
        nd += 1
    m["time_kept"] = 1 - drop / max(1, nd)
    # polarity and hedge
    pol_err = hed_err = 0
    for c in conv:
        ev = c.get("evidence", "")
        # values that already mean "not there" ("no band limit" = wideband, "does not react" = none): a negation cue
        # is expressed by the value, so the claim stays present
        want_abs = bool(NEG.search(NOT_NEG.sub("", ev))) and (c["atom"], c.get("value")) not in NEG_VALUES
        is_abs = c.get("polarity") == "absent"
        if want_abs != is_abs:
            pol_err += 1
            issues.append([run, cid, "polarity", c["atom"], c.get("value", ""), ev, f"cue={'neg' if want_abs else 'none'} claim={c.get('polarity', 'present')}"])
        ctx = sentence_of(ev, desc) or ev
        want_h = bool(HEDGE.search(ev)) or (bool(HEDGE.search(ctx)) and len(ctx) < 160)
        if want_h != bool(c.get("hedged")):
            hed_err += 1
            issues.append([run, cid, "hedge", c["atom"], c.get("value", ""), ev, f"cue={want_h} claim={bool(c.get('hedged'))}"])
    m["polarity_acc"] = 1 - pol_err / max(1, len(conv))
    m["hedge_acc"] = 1 - hed_err / max(1, len(conv))
    m["other_rate"] = sum(c.get("value") == "other" or c["atom"] == "unmapped" for c in conv) / max(1, len(conv))
    return m


def gold_match(pred, gold):
    """Greedy match on atom (+value, +time overlap). Returns counts."""
    def tkey(c):
        return (c.get("start"), c.get("end"))

    def t_ok(a, b):
        if a.get("start") is None and b.get("start") is None:
            return True
        if a.get("start") is None or b.get("start") is None:
            return False
        return abs(a["start"] - b["start"]) <= 0.25 and abs((a.get("end") or a["start"]) - (b.get("end") or b["start"])) <= 0.25
    used = set()
    tp = val_err = pol_err = hed_err = time_err = 0
    for gc in gold:
        best = None
        for i, pc in enumerate(pred):
            if i in used or pc["atom"] != gc["atom"]:
                continue
            score = (pc.get("value") == gc.get("value")) * 2 + t_ok(pc, gc)
            if best is None or score > best[0]:
                best = (score, i)
        if best is None:
            continue
        pc = pred[best[1]]
        used.add(best[1])
        if pc.get("value") == gc.get("value") and t_ok(pc, gc):
            tp += 1
        elif pc.get("value") != gc.get("value"):
            val_err += 1
        else:
            time_err += 1
        pol_err += pc.get("polarity", "present") != gc.get("polarity", "present")
        hed_err += bool(pc.get("hedged")) != bool(gc.get("hedged"))
    p = tp / max(1, len(pred))
    r = tp / max(1, len(gold))
    return {"g_precision": p, "g_recall": r, "g_f1": 2 * p * r / max(1e-9, p + r), "g_value_err": val_err,
            "g_time_err": time_err, "g_polarity_err": pol_err, "g_hedge_err": hed_err}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--gold")
    ap.add_argument("--out", default="calib/eval")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    clips = {c["clip_id"]: c for c in (json.loads(l) for l in open(a.set, encoding="utf-8") if l.strip())}
    gold = {}
    if a.gold and os.path.exists(a.gold):
        for l in open(a.gold, encoding="utf-8"):
            r = json.loads(l)
            gold[r["clip_id"]] = r["claims"]
    issues, per_clip, board = [], [], []
    for run in a.runs:
        name = os.path.basename(os.path.normpath(run))
        claims, calls = load_runs(run)
        pv = {c["pv"] for c in calls}
        ms = []
        for cid, clip in clips.items():
            cl = claims.get(cid, [])
            m = eval_clip(clip["description"], cl, issues, name, cid)
            if cid in gold:
                m.update(gold_match(cl, gold[cid]))
            m.update({"run": name, "clip_id": cid, "language": clip.get("language")})
            per_clip.append(m)
            ms.append(m)
        mine = [c for c in calls if c["clip_id"] in clips]
        row = {"run": name, "prompt": ",".join(sorted(pv)), "clips": len(ms),
               "valid_calls": sum(c["error"] is None for c in mine) / max(1, len(mine)),
               "invalid_claims": sum(len(c["invalid"]) for c in mine),
               "sec_per_call": sum(c["sec"] for c in mine) / max(1, len(mine))}
        keys = ["claims", "coverage", "grounded", "number_recall", "number_precision", "time_precision", "time_kept",
                "polarity_acc", "hedge_acc", "other_rate"] + (["g_precision", "g_recall", "g_f1"] if gold else [])
        for k in keys:
            vals = [m[k] for m in ms if k in m]
            row[k] = sum(vals) / max(1, len(vals))
        board.append(row)

    with open(os.path.join(a.out, "per_clip.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for m in per_clip for k in m}, key=lambda k: (k not in ("run", "clip_id"), k)))
        w.writeheader()
        w.writerows(per_clip)
    with open(os.path.join(a.out, "issues.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "clip_id", "problem", "atom", "value", "text", "detail", "reviewer_verdict"])
        w.writerows(issues)
    cols = [k for k in board[0] if k not in ("prompt",)]
    L = ["# Converter calibration leaderboard", "", f"Set: {a.set} ({len(clips)} clips)" + (", with gold" if gold else ""), "",
         "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in board:
        L.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    from collections import Counter
    L += ["", "## Problems by type (issues.csv is the review sheet)", ""]
    for run in board:
        cnt = Counter(i[2] for i in issues if i[0] == run["run"])
        L.append(f"- {run['run']}: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))
    L += ["", "Targets: valid 1.00, coverage >= 0.95, grounded >= 0.98, number recall >= 0.98, number precision >= 0.99,",
          "time precision >= 0.98, polarity/hedge accuracy >= 0.97, other rate <= 0.10."]
    open(os.path.join(a.out, "leaderboard.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
