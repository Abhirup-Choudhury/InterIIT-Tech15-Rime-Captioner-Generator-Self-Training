"""Language ID only: MOSS answers "Hindi or Tamil?" for every clip, on all GPUs at once (notebook 04).

    python tx_lid.py --data <zs_prepare out> [<zs_prepare out> ...] --out <lid dir> [<lid dir> ...]
                     --moss-code <MOSS-Audio-code> --moss-weights <weights> [--gpus 4]
    python tx_lid.py ... --mock            # CPU dry run: the dataset language

This is step 1 of kaggle_zeroshot/code/zs_asr.py unchanged (Z.Moss(...).ask(wav, Z.LID_QUESTION, 12) greedy, then
Z.parse_lid; Hindi when the answer names neither), without step 2 (IndicWhisper): pass A takes only the language
(zs_prepare.py --lid), and the ASR would add ~40 min for 500 clips (4.7 s per clip in round 0). The rows have the keys
zs_prepare.py --lid reads (clip_id, lid_raw, lid_parsed, language, lid_ok) plus true_language; transcript is empty.

Parallel (--gpus N > 1): worker i (CUDA_VISIBLE_DEVICES=i, its own MOSS copy) takes the jobs with index % N == i of
the fixed list of every (data folder, clip); models load one worker at a time (Z.load_lock), files asr.w<i>.jsonl are
merged by the parent (Z.merge_parts), and a re-run skips the clips already done.
Writes <out>/asr.jsonl and <out>/asr_info.json per data folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zs_common as Z                      # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", nargs="+", required=True, help="zs_prepare.py output folder(s) (wavs/ + gt.jsonl)")
    ap.add_argument("--out", nargs="+", required=True, help="one output folder per --data folder")
    ap.add_argument("--moss-code"); ap.add_argument("--moss-weights")
    ap.add_argument("--input-root", default=Z.INPUT_ROOT)
    ap.add_argument("--lid-tokens", type=int, default=12, help="max new tokens of MOSS's answer (as zs_asr.py)")
    ap.add_argument("--gpus", type=int, default=0, help="parallel workers, one per GPU (0 = all GPUs; 1 with --mock)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--stage", default="lid", help=argparse.SUPPRESS)          # passed by Z.spawn_workers
    ap.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--n-workers", type=int, default=1, help=argparse.SUPPRESS)
    a = ap.parse_args()
    assert len(a.data) == len(a.out), "give one --out folder per --data folder"
    worker = a.worker >= 0
    if not worker and a.gpus <= 0:
        a.gpus = 1 if a.mock else Z.gpu_count()
    if not worker:
        Z.time_script("tx_lid", "language id", a.out[0], a.gpus)
    if worker and not a.mock:
        Z.DEV_MOSS = "cuda:0"                         # the parent made GPU i the only visible GPU

    sets = []
    for d, o in zip(a.data, a.out):
        d, o = Path(d), Path(o)
        o.mkdir(parents=True, exist_ok=True)
        gts = Z.load_jsonl(d / "gt.jsonl")
        assert gts and all((d / "wavs" / f"{g['clip_id']}.wav").exists() for g in gts), \
            f"no clips / wavs in {d}: run zs_prepare.py first"
        sets.append((d, o, gts))
    jobs = [(si, g) for si, (_, _, gts) in enumerate(sets) for g in gts]           # fixed list -> fixed shares
    done = {(si, r["clip_id"]) for si, (_, o, _) in enumerate(sets) for r in Z.load_all(o / "asr.jsonl")}

    if not worker and a.gpus > 1:
        base = Z.strip_args(sys.argv[1:], ("--stage", "--gpus", "--worker", "--n-workers"))
        t0 = time.time()
        codes, tails = Z.spawn_workers(Path(__file__).resolve(), base, "lid", a.gpus, a.mock)
        bad = [i for i, c in enumerate(codes) if c != 0]
        if bad:
            sys.exit(f"tx_lid: worker(s) {bad} failed (re-run to resume):\n" +
                     "\n".join(f"--- gpu {i} ---\n" + "\n".join(tails[i]) for i in bad))
        print(f"language id: {a.gpus} workers done in {time.time() - t0:.0f} s", flush=True)
    else:
        mine = [(si, g) for i, (si, g) in enumerate(jobs)
                if (not worker or i % a.n_workers == a.worker) and (si, g["clip_id"]) not in done]
        print(f"language id: {len(mine)} clip(s) to do here" + (f" (worker {a.worker + 1}/{a.n_workers})" if worker else ""),
              flush=True)
        if mine:
            moss = None
            if not a.mock:
                code = a.moss_code or Z.find_moss_code(a.input_root)
                weights = a.moss_weights or Z.find_moss_weights(a.input_root)
                assert code and weights, "MOSS-Audio code / weights not found: attach your moss-audio-8B notebook"
                t = time.time()
                with Z.load_lock(Path(a.out[0]) / ".load.lock", worker):
                    moss = Z.Moss(code, weights, Z.DEV_MOSS)
                print(f"MOSS loaded on {Z.DEV_MOSS} in {time.time() - t:.0f} s", flush=True)
            bar = Z.progress(len(mine), "language id", "clip")
            for si, g in mine:
                d, o, _ = sets[si]
                cid = g["clip_id"]
                t = time.time()
                ans = ("mock: " + g["language"]) if a.mock else moss.ask(d / "wavs" / f"{cid}.wav", Z.LID_QUESTION,
                                                                         a.lid_tokens)
                parsed = g["language"].title() if a.mock else Z.parse_lid(ans)
                language = parsed or "Hindi"
                row = {"clip_id": cid, "lid_raw": ans, "lid_parsed": parsed is not None, "language": language,
                       "true_language": g["language"].title(), "lid_ok": language.lower() == g["language"].lower(),
                       "asr_model": None, "transcript": "", "cer_vs_dataset": None,
                       "lid_seconds": round(time.time() - t, 2)}
                Z.append_jsonl(o / (f"asr.w{a.worker}.jsonl" if worker else "asr.jsonl"), [row])
                print(f"  LID {cid}: {ans!r} -> {language} ({'ok' if row['lid_ok'] else 'WRONG'})", flush=True)
                bar.update(1)
            bar.close()
    if worker:
        return

    for d, o, gts in sets:
        Z.merge_parts(o / "asr.jsonl", key=lambda r: r["clip_id"])
        rows = {r["clip_id"]: r for r in Z.load_jsonl(o / "asr.jsonl")}
        missing = [g["clip_id"] for g in gts if g["clip_id"] not in rows]
        assert not missing, f"{o}: {len(missing)} clip(s) without a language answer, e.g. {missing[:3]}"
        rs = [rows[g["clip_id"]] for g in gts]
        by = lambda L: [r for r in rs if r["true_language"] == L]
        m = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
        info = {"data": str(d), "clips": len(rs), "lid_accuracy": m([float(r["lid_ok"]) for r in rs]),
                "lid_unparsed": sum(not r["lid_parsed"] for r in rs),
                "per_language": {L: {"clips": len(by(L)), "lid_accuracy": m([float(r["lid_ok"]) for r in by(L)])}
                                 for L in ("Hindi", "Tamil")},
                "lid_question": Z.LID_QUESTION, "lid_tokens": a.lid_tokens, "asr": None, "mock": a.mock}
        json.dump(info, open(o / "asr_info.json", "w", encoding="utf-8"), indent=1)
        print(f"{o}: {info['clips']} clips, LID accuracy {info['lid_accuracy']}, unparsed {info['lid_unparsed']}, "
              f"per language {info['per_language']}", flush=True)


if __name__ == "__main__":
    main()
