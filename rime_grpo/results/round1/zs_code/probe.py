"""MOSS probe (notebook 05): short direct questions about what the round-0 descriptions missed, on all GPUs at once.

    python probe.py --truth dev_tx/truth.jsonl --tx-wavs <04>/zs_data_tx/wavs --before-wavs <04>/zs_data_before/wavs
                    --out probe [--clip-ids ID ...] --moss-code <MOSS-Audio-code> --moss-weights <weights> [--gpus 4]
    python probe.py ... --mock            # CPU dry run: answers made from the truth (mostly right, some misses)

Every call is independent: the clip's audio plus ONE question, no history, greedy (Z.Moss.ask, the call that answers
the language ID in round 0). The WAVs are the ones MOSS heard in notebook 04: the changed clip ("after") and, for the
420 changed clips, its original ("before"), so a "yes" can be checked against the same question on the clip without
the change (a false alarm).

  open_sounds  every clip, after + before   "Besides the person speaking, what other sounds ...? ... or: none."
  event_yes    event clips, after + before  "Is there <the inserted category> in this audio? Answer yes or no."
  event_decoy  event clips, after           the same with another category (seeded): yes to anything, or the right one?
  event_time   event clips, after           "When does the <category> happen ...? start and end time in seconds."
  music        noise clips, after + before  "Is there music playing in the background ...?"
  voices       noise clips, after + before  "Are other people talking in the background ...?"
  room_echo    room clips, after + before   "How much room echo is on the voice: none, slight, or strong?"
  gender       every clip, after            "Is the speaker a man or a woman? Answer with one word."

Parallel (--gpus N > 1): worker i (CUDA_VISIBLE_DEVICES=i, its own MOSS copy) takes the jobs with index % N == i of
the fixed job list; models load one worker at a time (Z.load_lock); files answers.w<i>.jsonl are merged by the parent
(Z.merge_parts); a re-run skips the answers already there. Writes <out>/answers.jsonl and <out>/probe_info.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zs_common as Z                      # noqa: E402

VOCAL = ("laughing", "coughing", "sneezing", "breathing")
SOUND = ("car_horn", "clock_alarm", "dog", "door_wood_knock", "keyboard_typing")
CATS = VOCAL + SOUND
# "Is there <PHRASE> in this audio?"  /  "When does the <NOUN> happen in this audio?"
PHRASE = {"laughing": "someone laughing", "coughing": "a cough", "sneezing": "a sneeze", "breathing": "a loud breath",
          "dog": "a dog barking", "door_wood_knock": "knocking on a door", "car_horn": "a car horn",
          "clock_alarm": "an alarm ringing or beeping", "keyboard_typing": "keyboard typing"}
NOUN = {"laughing": "laughter", "coughing": "cough", "sneezing": "sneeze", "breathing": "loud breath", "dog": "dog bark",
        "door_wood_knock": "knocking", "car_horn": "car horn", "clock_alarm": "alarm", "keyboard_typing": "keyboard typing"}
QUESTIONS = {   # id: (text, max new tokens)
    "open_sounds": ("Besides the person speaking, what other sounds can you hear in this audio? Name each sound and the "
                    "time in seconds when it happens. If there is no other sound, answer: none.", 80),
    "event_yes":   ("Is there {phrase} in this audio? Answer yes or no.", 3),
    "event_decoy": ("Is there {phrase} in this audio? Answer yes or no.", 3),
    "event_time":  ("When does the {noun} happen in this audio? Answer with the start and end time in seconds.", 24),
    "music":       ("Is there music playing in the background of this audio? Answer yes or no.", 3),
    "voices":      ("Are other people talking in the background, besides the main speaker? Answer yes or no.", 3),
    "room_echo":   ("How much room echo is on the voice: none, slight, or strong? Answer with one word.", 3),
    "gender":      ("Is the speaker a man or a woman? Answer with one word.", 3),
}
QUESTIONS_SHA = hashlib.sha256(json.dumps(QUESTIONS, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:12], 16)


def decoy_of(t: dict) -> str:
    """Another category than the inserted one, fixed by the clip id."""
    cat = t["events"][0]["category"]
    others = [c for c in CATS if c != cat]
    return others[h("decoy", t["clip_id"]) % len(others)]


def jobs_for(truth: list[dict], before: bool) -> list[dict]:
    """The fixed job list: one dict per (clip, version, question), in truth order."""
    out = []

    def add(t, version, qid, category=None):
        text, tokens = QUESTIONS[qid]
        if category:
            text = text.format(phrase=PHRASE[category], noun=NOUN[category])
        out.append({"clip_id": t["clip_id"], "version": version, "qid": qid, "category": category, "question": text,
                    "tokens": tokens})

    for t in truth:
        g = t["group"]
        versions = ["after"] + (["before"] if before and g != "control" else [])
        for v in versions:
            add(t, v, "open_sounds")
        if g in ("vocal_event", "sound_event"):
            cat = t["events"][0]["category"]
            for v in versions:
                add(t, v, "event_yes", cat)
            add(t, "after", "event_decoy", decoy_of(t))
            add(t, "after", "event_time", cat)
        if g == "noise":
            for v in versions:
                add(t, v, "music")
                add(t, v, "voices")
        if g == "room":
            for v in versions:
                add(t, v, "room_echo")
        add(t, "after", "gender")
    return out


def mock_answer(j: dict, t: dict) -> str:
    """Made from the truth: mostly right, with deterministic misses and false alarms (local test only)."""
    r = h(j["clip_id"], j["version"], j["qid"], j["category"]) % 100
    after = j["version"] == "after"
    g, q = t["group"], j["qid"]
    ev = t["events"][0] if t.get("events") else None
    yes = lambda p: "Yes." if r < p else "No."
    if q == "event_yes":
        return yes(80 if after else 10)
    if q == "event_decoy":
        return yes(15)
    if q == "event_time":
        s, e = ev["start_s"], ev["end_s"]
        return f"From {s:.1f} to {e:.1f} seconds." if r < 60 else f"At about {e + 3:.1f} seconds."
    if q == "open_sounds":
        if after and ev and r < 70:
            return f"I can hear {PHRASE[ev['category']]} at {ev['start_s']:.1f}–{ev['end_s']:.1f} s."
        if after and g == "noise" and r < 60:
            return {"music": "Music is playing in the background.", "babble": "Other people are talking in the background.",
                    "noise": "A steady background noise."}[t["noise"]["type"]]
        return "A dog barking at 2 s." if r < 5 else "none"
    if q == "music":
        return yes(75 if after and g == "noise" and t["noise"]["type"] == "music" else 10)
    if q == "voices":
        return yes(75 if after and g == "noise" and t["noise"]["type"] == "babble" else 10)
    if q == "room_echo":
        if not after:
            return "None." if r < 85 else "Slight."
        if t["room"]["band"] == "strong":
            return "Strong." if r < 60 else "Slight." if r < 85 else "None."
        return "Slight." if r < 60 else "Strong." if r < 75 else "None."
    if q == "gender":
        right = "Man." if t["gender"].lower() == "male" else "Woman."
        return right if r < 90 else ("Woman." if right == "Man." else "Man.")
    raise ValueError(q)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--truth", required=True, help="dev_tx/truth.jsonl (notebook 03)")
    ap.add_argument("--tx-wavs", required=True, help="the changed clips MOSS heard (04: zs_data_tx/wavs)")
    ap.add_argument("--before-wavs", help="the originals MOSS heard (04: zs_data_before/wavs); none = after only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip-ids", nargs="*", help="only these clips (default: every clip of --truth)")
    ap.add_argument("--moss-code"); ap.add_argument("--moss-weights")
    ap.add_argument("--input-root", default=Z.INPUT_ROOT)
    ap.add_argument("--gpus", type=int, default=0, help="parallel workers, one per GPU (0 = all GPUs; 1 with --mock)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--stage", default="probe", help=argparse.SUPPRESS)          # passed by Z.spawn_workers
    ap.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--n-workers", type=int, default=1, help=argparse.SUPPRESS)
    a = ap.parse_args()
    worker = a.worker >= 0
    if not worker and a.gpus <= 0:
        a.gpus = 1 if a.mock else Z.gpu_count()
    if not worker:
        Z.time_script("probe", "MOSS probe", a.out, a.gpus)
    if worker and not a.mock:
        Z.DEV_MOSS = "cuda:0"                         # the parent made GPU i the only visible GPU

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = Z.load_jsonl(a.truth)
    if a.clip_ids:
        keep = set(a.clip_ids)
        truth = [t for t in truth if t["clip_id"] in keep]
        assert len(truth) == len(keep), f"{len(keep) - len(truth)} --clip-ids are not in {a.truth}"
    by_id = {t["clip_id"]: t for t in truth}
    wavs = {"after": Path(a.tx_wavs), "before": Path(a.before_wavs) if a.before_wavs else None}
    jobs = jobs_for(truth, before=wavs["before"] is not None)
    missing = sorted({(j["version"], j["clip_id"]) for j in jobs
                      if not (wavs[j["version"]] / f"{j['clip_id']}.wav").is_file()})
    assert not missing, f"{len(missing)} WAV(s) missing, e.g. {missing[:3]}: attach the output of notebook 04"
    key = lambda r: (r["clip_id"], r["version"], r["qid"])
    done = {key(r) for r in Z.load_all(out / "answers.jsonl")}

    if not worker and a.gpus > 1:
        base = Z.strip_args(sys.argv[1:], ("--stage", "--gpus", "--worker", "--n-workers"))
        t0 = time.time()
        codes, tails = Z.spawn_workers(Path(__file__).resolve(), base, "probe", a.gpus, a.mock)
        bad = [i for i, c in enumerate(codes) if c != 0]
        if bad:
            sys.exit(f"probe: worker(s) {bad} failed (re-run to resume):\n" +
                     "\n".join(f"--- gpu {i} ---\n" + "\n".join(tails[i]) for i in bad))
        print(f"probe: {a.gpus} workers done in {time.time() - t0:.0f} s", flush=True)
    else:
        mine = [j for i, j in enumerate(jobs)
                if (not worker or i % a.n_workers == a.worker) and key(j) not in done]
        print(f"probe: {len(mine)} question(s) to ask here" + (f" (worker {a.worker + 1}/{a.n_workers})" if worker else ""),
              flush=True)
        if mine:
            moss = None
            if not a.mock:
                code = a.moss_code or Z.find_moss_code(a.input_root)
                weights = a.moss_weights or Z.find_moss_weights(a.input_root)
                assert code and weights, "MOSS-Audio code / weights not found: attach your moss-audio-8B notebook"
                t = time.time()
                with Z.load_lock(out / ".load.lock", worker):
                    moss = Z.Moss(code, weights, Z.DEV_MOSS)
                print(f"MOSS loaded on {Z.DEV_MOSS} in {time.time() - t:.0f} s", flush=True)
            bar = Z.progress(len(mine), "probe", "question")
            part = out / (f"answers.w{a.worker}.jsonl" if worker else "answers.jsonl")
            for j in mine:
                t = time.time()
                wav = wavs[j["version"]] / f"{j['clip_id']}.wav"
                ans = mock_answer(j, by_id[j["clip_id"]]) if a.mock else moss.ask(wav, j["question"], j["tokens"])
                row = {k: j[k] for k in ("clip_id", "version", "qid", "category", "question")}
                row.update(answer=ans, seconds=round(time.time() - t, 2))
                Z.append_jsonl(part, [row])
                print(f"  {j['clip_id']} {j['version']:6s} {j['qid']:11s} {j['category'] or '':15s} -> {ans!r}", flush=True)
                bar.update(1)
            bar.close()
    if worker:
        return

    Z.merge_parts(out / "answers.jsonl", key=key)
    rows = {key(r): r for r in Z.load_jsonl(out / "answers.jsonl")}
    lost = [key(j) for j in jobs if key(j) not in rows]
    assert not lost, f"{len(lost)} question(s) without an answer, e.g. {lost[:3]} (re-run to resume)"
    per_q = {}
    for j in jobs:
        per_q[j["qid"]] = per_q.get(j["qid"], 0) + 1
    secs = [rows[key(j)]["seconds"] for j in jobs]
    info = {"clips": len(truth), "questions_asked": len(jobs), "per_question": per_q, "questions": QUESTIONS,
            "questions_sha": QUESTIONS_SHA, "phrase": PHRASE, "noun": NOUN, "before": wavs["before"] is not None,
            "tx_wavs": str(wavs["after"]), "before_wavs": str(wavs["before"]) if wavs["before"] else None,
            "seconds_per_answer": round(sum(secs) / max(1, len(secs)), 3), "mock": a.mock,
            "call": "zs_common.Moss.ask: greedy, system 'You are a helpful assistant.', one question per call"}
    json.dump(info, open(out / "probe_info.json", "w", encoding="utf-8"), indent=1)
    print(f"{out}: {len(jobs)} answers for {len(truth)} clips; per question {per_q}; "
          f"{info['seconds_per_answer']} s per answer (one GPU)", flush=True)


if __name__ == "__main__":
    main()
