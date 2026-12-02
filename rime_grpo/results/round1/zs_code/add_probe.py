"""Step A: the round-0 descriptions (notebook 04) + MOSS's own probe answers (notebook 05) -> new descriptions, scored
with the frozen round-0 scorer. Local, CPU; MOSS is not run again and notebook 04's outputs are not touched.

    python add_probe.py [--nb03 "output of nb03"] [--nb04 "output of nb4"] [--nb05 "output of nb5"] [--out stepA]

What code adds (the way zs_measured already writes the DSP sentences), only from answers a real pipeline could have:
  events      every category MOSS names in the open answer ("what other sounds ...?") -> "A cough is heard at 10.0 s.",
              right after the speaker sentence (inside Rime's 300-word cut); its time from the "when does the <that
              category> happen?" answer, else from the open answer. "Nothing else happens." (and any denial of that
              category) goes only when an event was added.
  background  music / other voices when MOSS says yes: "Noise floor: <DSP type> with music in the background, <DSP
              level>." (the DSP noise word and level stay)
  gender      MOSS's one-word answer to "a man or a woman?" when it differs from the description: gender words and
              pronouns swapped
Honesty rule: only open_sounds, music, voices, gender and event_time (when its category is the one MOSS named) on the
changed clip are read. event_yes / event_decoy / room_echo and every answer on an original asked about the TRUE
category or are the false-alarm controls, so they are dropped when the answers are loaded.

Outputs in --out: captions_A.jsonl (captions_raw format), changes.csv, score/ (score_tx.py on captions_A),
compare.md / compare.json (04 vs A per group and item, and an ablation: events / background / gender alone).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_score as PS       # noqa: E402   (the probe's own parsers)
import score_tx as S           # noqa: E402   (the frozen round-0 scorer)

TRUTH_SHA = "a362d00e59b146ed485fc00aec9e2faf5c78b3c7b4d45028ba1884614062367f"      # 04's round0_manifest.json
SCORE_TX_SHA = "8607b231f251b147e744eb7ffa38a9841e3080c781c086db404b517cda493cf8"
ALLOWED = {"open_sounds", "music", "voices", "gender", "event_time"}                  # on the changed clip only
EVENT_NP = {"laughing": "A short laugh", "coughing": "A cough", "sneezing": "A sneeze", "breathing": "A loud breath",
            "dog": "A dog barking", "door_wood_knock": "A knock on a door", "car_horn": "A car horn",
            "clock_alarm": "An alarm beeping", "keyboard_typing": "Keyboard typing"}
SPEAKER = re.compile(r"\b(man|woman|boy|girl|male|female|speaker|voice)\b", re.I)     # as zs_measured._SPEAKER
NO_FOLLOW = {"and", "or", "but", "to", "in", "at", "with", "for", "as", "from", "of", "on", "by", "is", "was", "that",
             "than", "who", "when", "while", "so", "if", "into", "about", "over", "under", "through", "after", "before"}
_Z = _M = None


def load_code(code_dir):
    """zs_common.read_gender and zs_measured.split_sentences from notebook 04's code (read-only)."""
    global _Z, _M
    if _Z is None:
        sys.path.insert(0, str(code_dir))
        import zs_common as Z
        import zs_measured as M
        _Z, _M = Z, M
        S.load_z(code_dir)
    return _Z, _M


def lf_sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------------------------------------- facts
def load_answers(path) -> dict:
    """{(clip_id, qid): row}, only the questions a pipeline could ask without the truth, on the changed clip."""
    out = {}
    for r in S.load_jsonl(path):
        if r["version"] == "after" and r["qid"] in ALLOWED:
            out[(r["clip_id"], r["qid"])] = r
    return out


def facts_of(cid: str, A: dict) -> dict:
    """What MOSS said about this clip: events [(category, span or None, time source)], music, voices, gender."""
    f = {"events": [], "music": False, "voices": False, "gender": None}
    op = A.get((cid, "open_sounds"))
    if op:
        o = PS.parse_open(op["answer"])
        et = A.get((cid, "event_time"))
        for c in o["named"]:
            sp, src = [], None
            if et and et["category"] == c:              # the question the pipeline would ask about what MOSS named
                sp, src = PS.spans(et["answer"]), "event_time"
            if not sp:
                sp, src = o["times"].get(c, []), "open"
            f["events"].append((c, sp[0] if sp else None, src if sp else None))
    for q in ("music", "voices"):
        r = A.get((cid, q))
        f[q] = bool(r) and PS.parse_yes(r["answer"]) == "yes"
    g = A.get((cid, "gender"))
    if g:
        pg = PS.parse_gender(g["answer"])
        f["gender"] = pg if pg in ("male", "female") else None
    return f


# ------------------------------------------------------------------------------------------------- text edits
def num(x: float) -> str:
    return f"{x:.1f}" if abs(round(x, 1) - x) < 1e-9 else f"{x:.2f}"


def event_sentence(cat: str, span) -> str:
    if span is None:
        return f"{EVENT_NP[cat]} is heard."
    a, b = span
    return f"{EVENT_NP[cat]} is heard at {num(a)} s." if b - a < 0.05 else f"{EVENT_NP[cat]} is heard at {num(a)}–{num(b)} s."


def _case(src: str, word: str) -> str:
    return word.capitalize() if src[:1].isupper() else word


def swap_gender(text: str, to: str) -> str:
    """Gender words and pronouns to `to` ('female' / 'male'), case kept. For 'her' -> 'his' / 'him' the next word
    decides (a noun follows -> 'his')."""
    if to == "female":
        table = {"man": "woman", "men": "women", "male": "female", "boy": "girl", "gentleman": "lady", "he": "she",
                 "him": "her", "his": "her", "himself": "herself", "masculine": "feminine"}
    else:
        table = {"woman": "man", "women": "men", "female": "male", "girl": "boy", "lady": "gentleman", "she": "he",
                 "hers": "his", "herself": "himself", "feminine": "masculine"}
    rx = re.compile(r"\b(" + "|".join(sorted(table, key=len, reverse=True)) + r")\b", re.I)
    text = rx.sub(lambda m: _case(m.group(0), table[m.group(0).lower()]), text)
    if to == "male":
        def her(m):
            nxt = m.group(2)
            w = "his" if nxt and nxt.lower() not in NO_FOLLOW else "him"
            return _case(m.group(1), w) + m.group(0)[len(m.group(1)):]
        text = re.sub(r"\b([Hh]er)\b(?=(?:\s+([A-Za-z][\w-]*))?)", her, text)
    return text


def build(desc: str, f: dict, use=("events", "background", "gender"), code_dir=None) -> tuple[str, dict]:
    """The step-A description from the round-0 one and MOSS's facts; `use` picks the additions (the ablation)."""
    Z, M = load_code(code_dir)
    sents = M.split_sentences(desc)
    log = {"events": [], "neh_removed": 0, "background": "", "gender": "", "added": []}
    early = []                                          # new sentences right after the speaker sentence
    if "events" in use and f["events"]:
        for c, sp, src in f["events"]:
            early.append(event_sentence(c, sp))
            log["events"].append(f"{c}@{'-'.join(num(x) for x in sp) if sp else 'none'}[{src or '-'}]")
        cats = [c for c, _, _ in f["events"]]
        keep = []
        for s in sents:
            denies = any(m["pol"] == "neg" for c in cats for m in S.mentions([S.unquote(s)], S.EVENT_RX[c]))
            if S.GENERIC_NO_EVENT.search(s) or denies:
                log["neh_removed"] += 1
                continue
            keep.append(s)
        sents = keep
    if "background" in use and (f["music"] or f["voices"]):
        add = " and ".join(x for x, on in (("music", f["music"]), ("other people talking", f["voices"])) if on)
        i = next((j for j, s in enumerate(sents) if s.startswith("Noise floor:")), None)
        if i is not None and not S.BG_DENY.search(sents[i]):
            body = sents[i][len("Noise floor:"):].strip().rstrip(".")
            x, level = (body.split(", ", 1) + [""])[:2]
            sents[i] = f"Noise floor: {x} with {add} in the background" + (f", {level}." if level else ".")
            log["background"] = "rewrote noise floor"
        else:
            new = f"Noise floor: {add} in the background, audible under the voice."
            if i is not None:
                sents[i] = new
                log["background"] = "replaced a denial"
            else:
                early.append(new)
                log["background"] = "added"
        sents = [s for s in sents if not (S.BG_DENY.search(s) and not s.startswith(("Channel:", "Room:")))]
    if early:
        k = next((j for j in (1, 2) if j < len(sents) and SPEAKER.search(sents[j])), 0)
        sents = sents[:k + 1] + early + sents[k + 1:]
        log["added"] = early
    changed = bool(early or log["neh_removed"] or log["background"])
    text = " ".join(sents) if changed else desc          # nothing to add: the round-0 text as it was
    if "gender" in use and f["gender"]:
        g = Z.read_gender(text)
        if g and g != f["gender"]:
            text = swap_gender(text, f["gender"])
            log["gender"] = f"{g}->{f['gender']}"
    return text, log


# ------------------------------------------------------------------------------------------------- scoring
def mean(xs):
    return sum(xs) / len(xs) if xs else None


def score_all(texts: dict, truth: dict, code_dir) -> dict:
    """{clip_id: score_text result} with the frozen scorer."""
    return {c: S.score_text(texts[c], truth[c], code_dir) for c in texts}


def by_group(res: dict, truth: dict) -> dict:
    groups = list(dict.fromkeys(t["group"] for t in truth.values()))
    out = {"all": mean([r["score"] for r in res.values()])}
    for L in ("hindi", "tamil"):
        out[L] = mean([r["score"] for c, r in res.items() if truth[c]["language"] == L])
    for g in groups:
        out[g] = mean([r["score"] for c, r in res.items() if truth[c]["group"] == g])
    return out


def item_rates(res: dict) -> dict:
    out = {}
    for r in res.values():
        for x in r["items"]:
            d = out.setdefault(x["item"], {"n": 0})
            d["n"] += 1
            d[x["verdict"]] = d.get(x["verdict"], 0) + 1
    return {k: {"n": v["n"], **{kk: round(vv / v["n"], 3) for kk, vv in v.items() if kk != "n"}} for k, v in out.items()}


def fmt(x):
    return "–" if x is None else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nb03", default=str(HERE / "output of nb03"))
    ap.add_argument("--nb04", default=str(HERE / "output of nb4"))
    ap.add_argument("--nb05", default=str(HERE / "output of nb5"))
    ap.add_argument("--out", default=str(HERE / "stepA"))
    a = ap.parse_args()
    nb03, nb04, nb05, out = Path(a.nb03), Path(a.nb04), Path(a.nb05), Path(a.out)
    truth_p, code = nb03 / "dev_tx" / "truth.jsonl", nb04 / "zs_code"
    assert lf_sha(truth_p) == TRUTH_SHA, f"{truth_p} is not the truth notebook 04 was scored with"
    assert lf_sha(HERE / "score_tx.py") == SCORE_TX_SHA, "score_tx.py is not the frozen round-0 scorer"
    load_code(code)
    truth = {t["clip_id"]: t for t in S.load_jsonl(truth_p)}
    caps = {r["clip_id"]: r for r in S.load_jsonl(nb04 / "zs_out_tx" / "captions_raw.jsonl")}
    A = load_answers(nb05 / "probe" / "answers.jsonl")
    assert set(caps) == set(truth), "notebook 04 captions do not cover the 500 clips"
    facts = {c: facts_of(c, A) for c in caps}

    # the round-0 numbers first: the local scorer must give notebook 04's own score
    r04 = score_all({c: caps[c]["description"] for c in caps}, truth, code)
    s04 = mean([r["score"] for r in r04.values()])
    k04 = json.load(open(nb04 / "score" / "summary.json", encoding="utf-8"))["overall"]["final"]["score"]
    assert abs(s04 - k04) < 1e-9, f"local re-score {s04} != notebook 04's {k04}"
    print(f"round 0 re-scored locally: {s04:.4f} (notebook 04: {k04:.4f})")

    variants = {"04 (round 0)": (), "+ events": ("events",), "+ background": ("background",), "+ gender": ("gender",),
                "A = all three": ("events", "background", "gender")}
    texts, logs, res = {}, {}, {}
    for name, use in variants.items():
        built = {c: build(caps[c]["description"], facts[c], use, code) for c in caps}
        texts[name] = {c: b[0] for c, b in built.items()}
        logs[name] = {c: b[1] for c, b in built.items()}
        res[name] = r04 if not use else score_all(texts[name], truth, code)
    assert texts["04 (round 0)"] == {c: caps[c]["description"] for c in caps}, "no addition must leave the text as it was"
    full = "A = all three"

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "captions_A.jsonl", "w", encoding="utf-8") as fh:
        for c in caps:
            fh.write(json.dumps(dict(caps[c], description=texts[full][c], words=len(texts[full][c].split()),
                                     step="A: round-0 description + probe facts"), ensure_ascii=False) + "\n")
    with open(out / "changes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "language", "group", "subtype", "events_added", "neh_removed", "background", "gender",
                    "words_04", "words_A", "score_04", "score_A"])
        for c in caps:
            L = logs[full][c]
            w.writerow([c, truth[c]["language"], truth[c]["group"], truth[c]["subtype"], " ".join(L["events"]),
                        L["neh_removed"], L["background"], L["gender"], len(caps[c]["description"].split()),
                        len(texts[full][c].split()), round(r04[c]["score"], 4), round(res[full][c]["score"], 4)])

    # full score_tx run on the step-A descriptions (same CLI as notebook 04)
    r = subprocess.run([sys.executable, str(HERE / "score_tx.py"), "--truth", str(truth_p), "--after",
                        str(out / "captions_A.jsonl"), "--lid-after", str(nb04 / "lid_tx" / "asr.jsonl"), "--code",
                        str(code), "--out", str(out / "score")], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rc = out / "score" / "results_round0.csv"
    if rc.is_file():           # the frozen scorer labels its rows round_0; these are the step-A rows
        (out / "score" / "results_stepA.csv").write_text(rc.read_text(encoding="utf-8").replace("round_0", "round0_plus_probe"),
                                                         encoding="utf-8")
        rc.unlink()
    sA = json.load(open(out / "score" / "summary.json", encoding="utf-8"))["overall"]["final"]
    assert abs(sA["score"] - mean([x["score"] for x in res[full].values()])) < 1e-9

    # ---- compare
    G = {n: by_group(res[n], truth) for n in variants}
    I04, IA = item_rates(r04), item_rates(res[full])
    L = logs[full]
    ev_clips = [c for c in caps if truth[c]["group"] in ("vocal_event", "sound_event")]
    stats = {
        "events_added_clips": sum(bool(L[c]["events"]) for c in caps),
        "events_added_on_event_clips": sum(bool(L[c]["events"]) for c in ev_clips),
        "events_added_on_other_clips": sum(bool(L[c]["events"]) for c in caps if c not in ev_clips),
        "event_times_from": {s: sum(x.endswith(f"[{s}]") for c in caps for x in L[c]["events"])
                             for s in ("event_time", "open", "-")},
        "neh_removed_clips": sum(L[c]["neh_removed"] > 0 for c in caps),
        "background_lines": {k: sum(L[c]["background"] == k for c in caps)
                             for k in ("rewrote noise floor", "replaced a denial", "added")},
        "gender_swaps": sum(bool(L[c]["gender"]) for c in caps),
        "gender_swaps_right": sum(bool(L[c]["gender"]) and L[c]["gender"].endswith(truth[c]["gender"].lower()) for c in caps),
        "words_over_300": {"04": sum(len(caps[c]["description"].split()) > 300 for c in caps),
                           "A": sum(len(texts[full][c].split()) > 300 for c in caps)},
        "added_sentences_ending_after_word_300": sum(
            1 for c in caps for x in L[c]["added"]
            if texts[full][c].find(x) >= 0 and len(texts[full][c][:texts[full][c].find(x) + len(x)].split()) > 300),
    }
    json.dump({"scores": G, "items_04": I04, "items_A": IA, "stats": stats, "ci_A": sA}, open(out / "compare.json", "w",
              encoding="utf-8"), indent=1)
    cols = list(G[full].keys())
    md = ["# Step A: round-0 descriptions + MOSS's probe answers (no MOSS rerun)\n",
          f"Frozen scorer (`score_tx.py` {SCORE_TX_SHA[:8]}), truth {TRUTH_SHA[:8]}; round 0 re-scored locally = "
          f"{s04:.4f} (notebook 04: {k04:.4f}). Rubric score x10; step A 95% CI "
          f"[{10 * sA['lo']:.2f}, {10 * sA['hi']:.2f}].\n",
          "## Score x10: round 0, each addition alone, all three\n",
          "| variant | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for n in variants:
        md.append(f"| {n} | " + " | ".join(f"{10 * G[n][k]:.2f}" for k in cols) + " |")
    md.append("| **gain (A − 04)** | " + " | ".join(f"{10 * (G[full][k] - G['04 (round 0)'][k]):+.2f}" for k in cols) + " |\n")
    md.append("## Items: stated / contradicted / falsely asserted, round 0 → A\n")
    md.append("| item | n | stated 04 | stated A | contradicted 04 | contradicted A | asserted 04 | asserted A |")
    md.append("|---|---|---|---|---|---|---|---|")
    for k in IA:
        a0, a1 = I04.get(k, {}), IA[k]
        md.append(f"| {k} | {a1['n']} | {fmt(a0.get('stated'))} | {fmt(a1.get('stated'))} | {fmt(a0.get('contradicted'))} | "
                  f"{fmt(a1.get('contradicted'))} | {fmt(a0.get('asserted'))} | {fmt(a1.get('asserted'))} |")
    md.append("\n## What was added\n")
    for k, v in stats.items():
        md.append(f"- {k.replace('_', ' ')}: {v}")
    md.append("\nAnswers read: open_sounds, music, voices, gender, and event_time only for the category MOSS named "
              "(changed clip). Not read: event_yes, event_decoy, room_echo, anything on the originals. Notebook 05 asked "
              "music / voices only on the 80 noise clips, so other clips get no background line here (false alarm on the "
              "originals: 3% / 1%; this scorer does not penalise background claims on non-noise clips).")
    (out / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[3:4 + len(variants) + 2]))
    print(f"\nstep A: {10 * sA['score']:.2f}/10 [{10 * sA['lo']:.2f}, {10 * sA['hi']:.2f}] (round 0: {10 * s04:.2f}) -> {out}")


if __name__ == "__main__":
    main()
