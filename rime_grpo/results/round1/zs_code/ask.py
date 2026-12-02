"""Pipeline questions to MOSS (notebook 06): what a real run can ask without knowing anything about the clip.

    python ask.py --wavs <zs_prepare out>/wavs --out ask [--clip-ids ID ...] --moss-code ... --moss-weights ... [--gpus 4]
    python ask.py ... --mock            # CPU dry run: answers from a hash of the clip id (never from any truth)

Per clip, on one worker, one question per call (greedy Z.Moss.ask, the language-ID call), the texts of probe.QUESTIONS
(identical to notebook 05):
  open_sounds   "Besides the person speaking, what other sounds can you hear ...? ... or: none."
  music         "Is there music playing in the background ...?"
  voices        "Are other people talking in the background ...?"
  gender        "Is the speaker a man or a woman?"
  event_time    for every category MOSS named in its open answer: "When does the <category> happen ...?"
Input is the WAV folder only: no truth, no dataset metadata (gt.jsonl holds the metadata gender), no DSP.

Parallel (--gpus N > 1): worker i (CUDA_VISIBLE_DEVICES=i, its own MOSS) takes the clips with index % N == i, so a
clip's time questions are asked by the worker that read its open answer; models load one at a time (Z.load_lock);
answers.w<i>.jsonl are merged by the parent (Z.merge_parts); a re-run skips what is answered. Writes <out>/answers.jsonl
(the rows of probe.py: clip_id, version="after", qid, category, question, answer, seconds) and <out>/ask_info.json.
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
import probe as P                          # noqa: E402   (the question texts of notebook 05)
import probe_score as PS                   # noqa: E402   (parse_open)

BASE = ("open_sounds", "music", "voices", "gender")


def question(qid: str, category: str | None = None) -> tuple[str, int]:
    text, tokens = P.QUESTIONS[qid]
    if category:
        text = text.format(phrase=P.PHRASE[category], noun=P.NOUN[category])
    return text, tokens


def mock_answer(cid: str, qid: str, category: str | None) -> str:
    """A local-test answer from a hash of the clip id (some clips name a sound, some say yes to music ...)."""
    r = int(hashlib.sha256(f"{cid}|{qid}|{category}".encode()).hexdigest()[:8], 16) % 100
    if qid == "open_sounds":
        if r < 25:
            c = P.CATS[r % len(P.CATS)]
            return f"I can hear {P.PHRASE[c]} at {2 + r % 7:.1f} s."
        return "none"
    if qid in ("music", "voices"):
        return "Yes." if r < 15 else "No."
    if qid == "gender":
        return "Woman." if r % 2 else "Man."
    if qid == "event_time":
        return f"From {1 + r % 9:.1f} to {1.6 + r % 9:.1f} seconds."
    raise ValueError(qid)


def expected(rows_of_clip: dict) -> list[tuple[str, str | None]]:
    """Every (qid, category) a clip must have, given its open answer."""
    out = [(q, None) for q in BASE]
    op = rows_of_clip.get(("open_sounds", None))
    if op is not None:
        out += [("event_time", c) for c in PS.parse_open(op["answer"])["named"]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wavs", required=True, help="the WAVs MOSS hears (zs_prepare output: wavs/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip-ids", nargs="*", help="only these clips (default: every WAV in --wavs)")
    ap.add_argument("--moss-code"); ap.add_argument("--moss-weights")
    ap.add_argument("--input-root", default=Z.INPUT_ROOT)
    ap.add_argument("--gpus", type=int, default=0, help="parallel workers, one per GPU (0 = all GPUs; 1 with --mock)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--stage", default="ask", help=argparse.SUPPRESS)            # passed by Z.spawn_workers
    ap.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--n-workers", type=int, default=1, help=argparse.SUPPRESS)
    a = ap.parse_args()
    worker = a.worker >= 0
    if not worker and a.gpus <= 0:
        a.gpus = 1 if a.mock else Z.gpu_count()
    if not worker:
        Z.time_script("ask", "pipeline questions", a.out, a.gpus)
    if worker and not a.mock:
        Z.DEV_MOSS = "cuda:0"

    wavs, out = Path(a.wavs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = list(a.clip_ids) if a.clip_ids else sorted(p.stem for p in wavs.glob("*.wav"))
    missing = [c for c in clips if not (wavs / f"{c}.wav").is_file()]
    assert clips and not missing, f"no clips, or {len(missing)} WAV(s) missing in {wavs}, e.g. {missing[:3]}"
    key = lambda r: (r["clip_id"], r["qid"], r["category"])
    have = {}
    for r in Z.load_all(out / "answers.jsonl"):
        have.setdefault(r["clip_id"], {})[(r["qid"], r["category"])] = r

    if not worker and a.gpus > 1:
        base = Z.strip_args(sys.argv[1:], ("--stage", "--gpus", "--worker", "--n-workers"))
        t0 = time.time()
        codes, tails = Z.spawn_workers(Path(__file__).resolve(), base, "ask", a.gpus, a.mock)
        bad = [i for i, c in enumerate(codes) if c != 0]
        if bad:
            sys.exit(f"ask: worker(s) {bad} failed (re-run to resume):\n" +
                     "\n".join(f"--- gpu {i} ---\n" + "\n".join(tails[i]) for i in bad))
        print(f"ask: {a.gpus} workers done in {time.time() - t0:.0f} s", flush=True)
    else:
        mine = [c for i, c in enumerate(clips) if (not worker or i % a.n_workers == a.worker)]
        todo = [c for c in mine if any(k not in have.get(c, {}) for k in expected(have.get(c, {})))
                or ("open_sounds", None) not in have.get(c, {})]
        print(f"ask: {len(todo)} clip(s) to ask here" + (f" (worker {a.worker + 1}/{a.n_workers})" if worker else ""),
              flush=True)
        if todo:
            moss = None
            if not a.mock:
                code = a.moss_code or Z.find_moss_code(a.input_root)
                weights = a.moss_weights or Z.find_moss_weights(a.input_root)
                assert code and weights, "MOSS-Audio code / weights not found: attach your moss-audio-8B notebook"
                t = time.time()
                with Z.load_lock(out / ".load.lock", worker):
                    moss = Z.Moss(code, weights, Z.DEV_MOSS)
                print(f"MOSS loaded on {Z.DEV_MOSS} in {time.time() - t:.0f} s", flush=True)
            part = out / (f"answers.w{a.worker}.jsonl" if worker else "answers.jsonl")
            bar = Z.progress(len(todo), "ask", "clip")
            for cid in todo:
                rows = have.setdefault(cid, {})

                def ask(qid, category=None):
                    if (qid, category) in rows:
                        return
                    text, tokens = question(qid, category)
                    t = time.time()
                    ans = mock_answer(cid, qid, category) if a.mock else moss.ask(wavs / f"{cid}.wav", text, tokens)
                    row = {"clip_id": cid, "version": "after", "qid": qid, "category": category, "question": text,
                           "answer": ans, "seconds": round(time.time() - t, 2)}
                    Z.append_jsonl(part, [row])
                    rows[(qid, category)] = row
                    print(f"  {cid} {qid:11s} {category or '':15s} -> {ans!r}", flush=True)

                for q in BASE:
                    ask(q)
                for q, c in expected(rows):
                    ask(q, c)
                bar.update(1)
            bar.close()
    if worker:
        return

    Z.merge_parts(out / "answers.jsonl", key=key)
    got = {}
    for r in Z.load_jsonl(out / "answers.jsonl"):
        got.setdefault(r["clip_id"], {})[(r["qid"], r["category"])] = r
    lost = [(c, k) for c in clips for k in expected(got.get(c, {})) if k not in got.get(c, {})]
    assert not lost, f"{len(lost)} question(s) without an answer, e.g. {lost[:3]} (re-run to resume)"
    per_q = {}
    for c in clips:
        for (q, _) in got[c]:
            per_q[q] = per_q.get(q, 0) + 1
    named = {}
    for c in clips:
        for x in PS.parse_open(got[c][("open_sounds", None)]["answer"])["named"]:
            named[x] = named.get(x, 0) + 1
    secs = [r["seconds"] for c in clips for r in got[c].values()]
    info = {"clips": len(clips), "answers": sum(per_q.values()), "per_question": per_q, "named_in_open_answer": named,
            "yes": {q: sum(PS.parse_yes(got[c][(q, None)]["answer"]) == "yes" for c in clips) for q in ("music", "voices")},
            "questions_sha": P.QUESTIONS_SHA, "seconds_per_answer": round(sum(secs) / max(1, len(secs)), 3),
            "wavs": str(wavs), "mock": a.mock,
            "call": "zs_common.Moss.ask: greedy, system 'You are a helpful assistant.', one question per call"}
    json.dump(info, open(out / "ask_info.json", "w", encoding="utf-8"), indent=1)
    print(f"{out}: {info['answers']} answers for {len(clips)} clips; per question {per_q}; named {named}; "
          f"yes {info['yes']}", flush=True)


if __name__ == "__main__":
    main()
