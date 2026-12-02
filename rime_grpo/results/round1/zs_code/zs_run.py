"""Zero-shot MOSS-Audio-8B vs the golden truth: caption -> convert -> score -> report (resumable, Kaggle offline).

    python zs_run.py --data /kaggle/working/zs_data --out /kaggle/working/zs_out --stage all [--runs 5] [--limit N]
    python zs_run.py ... --mock          # CPU dry run: fake MOSS / converter / judges (rubric must come out ~1.0)
    python zs_run.py ... --gpus 4        # caption / convert / score in 4 parallel workers, one per GPU (default: all GPUs)

Parallel (--gpus N > 1): the parent starts N workers per heavy stage, worker i with CUDA_VISIBLE_DEVICES=i (its own
copy of MOSS / Qwen3 / Qwen3 + DeBERTa on GPU i). Worker i takes the jobs with index % N == i of the full, fixed job
list (caption: every (clip, run); convert: every caption + golden control; score: every clip) and skips those already
done, so a re-run resumes without duplicates. Workers write captions_raw.w<i>.jsonl / converted.w<i>.jsonl, merged by
the parent; models are loaded one worker at a time (file lock), then all GPUs generate at once. Seeds are per
(clip, run), so the outputs do not depend on N. The parent writes the report.

The mode (audio_only / asr / oracle) is the one zs_prepare.py wrote into prompts.jsonl: it decides what MOSS was
given, and therefore the language / gender / transcript the converter gets (only what MOSS had).

Stages
  caption   MOSS hears the clip with the golden describe prompt (DESCRIBE_SYSTEM as system turn + the per-clip user
            message with MEASURED and whatever the mode gives); --runs runs per clip: run 0 greedy = the single
            official output, runs 1.. sampled (confidence only); output tidied + linted exactly as the golden pipeline
            did (describe_clip.tidy / lint). Language not given -> read back from the first sentence (golden
            describe(), step 9)                                                                 -> captions_raw.jsonl
  convert   Qwen3-8B turns each MOSS description into claims JSON with the golden CONVERT prompt, then the golden
            describe_clip.to_structured / dump / validate_structured, with the language / gender / transcript MOSS
            had. Control: the 10 golden descriptions are converted with their own dataset meta, as the golden truth
            was (converter ceiling)                                                             -> converted.jsonl
  score     the teammate's scoring, unchanged (weakness_script: consensus, compare, rubric, field_confidence) with
            the judges Qwen3-8B + DeBERTa NLI, plus rubric by group / without metadata-given facts  -> results/<clip>.json
  report    summary.csv, weak_areas.csv, report.html, summary.md, summary.json; rubric_official (greedy run 0) and
            95% bootstrap CIs over the clips
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import gc
import html
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zs_common as Z                                        # noqa: E402
import zs_measured as ZM                                     # noqa: E402
import zs_convert as ZC                                      # noqa: E402
from zs_common import dc                                     # noqa: E402
from common2 import flatten, unflatten                       # noqa: E402
from consensus import consensus_atoms, medoid_description    # noqa: E402
from compare2 import compare, Judges                         # noqa: E402
from score2 import rubric, field_confidence                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="output folder of zs_prepare.py")
ap.add_argument("--out", required=True)
ap.add_argument("--stage", default="all", choices=["caption", "convert", "score", "report", "all"])
ap.add_argument("--runs", type=int, default=5)
ap.add_argument("--limit", type=int, default=0, help="only the first N clips")
ap.add_argument("--conv-batch", type=int, default=4, help="converter batch size")
ap.add_argument("--converter", help="converter model folder (default: the Qwen3-8B judge model); e.g. Qwen3-14B-FP8 "
                                    "picked by zs_convbench.py. The judge is always Qwen3-8B (+ DeBERTa)")
ap.add_argument("--input-root", default=Z.INPUT_ROOT)
ap.add_argument("--moss-weights"); ap.add_argument("--moss-code"); ap.add_argument("--qwen"); ap.add_argument("--nli")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--gpus", type=int, default=0,
                help="parallel workers for caption / convert / score, one per GPU (0 = all GPUs; 1 with --mock)")
ap.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)     # set by the parent
ap.add_argument("--n-workers", type=int, default=1, help=argparse.SUPPRESS)
a = ap.parse_args()
WORKER = a.worker >= 0


if not WORKER and a.gpus <= 0:
    a.gpus = 1 if a.mock else Z.gpu_count()
if not WORKER:
    Z.time_script("zs_run", a.stage, a.out, a.gpus)
if WORKER and not a.mock:                    # the parent made GPU i the only visible GPU: every model goes there
    Z.DEV_MOSS = Z.DEV_QWEN = Z.DEV_NLI = Z.DEV_ASR = "cuda:0"

data, out = Path(a.data), Path(a.out)
(out / "results").mkdir(parents=True, exist_ok=True)
gts = Z.load_jsonl(data / "gt.jsonl")
prompts = {p["clip_id"]: p for p in Z.load_jsonl(data / "prompts.jsonl")}
registry = json.load(open(data / "registry.json", encoding="utf-8"))
parity = {p["clip_id"]: p for p in json.load(open(data / "dsp_parity.json", encoding="utf-8"))}
if a.limit:
    gts = gts[:a.limit]
wav = lambda cid: data / "wavs" / f"{cid}.wav"
assert all(wav(g["clip_id"]).exists() for g in gts), "missing wavs: run zs_prepare.py first"
CAP, CONV = out / "captions_raw.jsonl", out / "converted.jsonl"
CAP_W = out / f"captions_raw.w{a.worker}.jsonl" if WORKER else CAP      # where this process writes
CONV_W = out / f"converted.w{a.worker}.jsonl" if WORKER else CONV
print(f"{len(gts)} clips; stage {a.stage}; runs {a.runs}; {'MOCK' if a.mock else 'real models'}; "
      + (f"worker {a.worker + 1}/{a.n_workers}" if WORKER else f"{a.gpus} GPU worker(s)"), flush=True)


def mine(idx):
    """This process's share of a fixed job list (all jobs when not a worker)."""
    return not WORKER or idx % a.n_workers == a.worker


parts_of, load_all, merge_parts = Z.parts_of, Z.load_all, Z.merge_parts
CONV_NAME = Path(a.converter).name if a.converter else "Qwen3-8B"


def load_lock():
    return Z.load_lock(out / ".load.lock", WORKER and not a.mock)


def run_workers(stage):
    """Run one stage in a.gpus worker processes (worker i on GPU i), stream their output, merge their files."""
    base = Z.strip_args(sys.argv[1:], ("--stage", "--gpus", "--worker", "--n-workers"))
    t0 = time.time()
    codes, tails = Z.spawn_workers(Path(__file__).resolve(), base, stage, a.gpus, a.mock)
    merged = {p.name: merge_parts(p) for p in (CAP, CONV)}
    bad = [i for i, c in enumerate(codes) if c != 0]
    print(f"{stage}: {a.gpus} workers done in {time.time() - t0:.0f} s; rows merged {merged}", flush=True)
    if bad:
        sys.exit(f"{stage}: worker(s) {bad} failed (re-run this cell to resume):\n" +
                 "\n".join(f"--- gpu {i} ---\n" + "\n".join(tails[i]) for i in bad))


HEAVY = [s for s in ("caption", "convert", "score") if a.stage in (s, "all")]
if not WORKER and a.gpus > 1:
    for st in HEAVY:
        run_workers(st)
    DO = set()                                          # done by the workers
else:
    DO = set(HEAVY)
REPORT = not WORKER and a.stage in ("report", "score", "all")


def used_f(cid):
    d = json.load(open(data / "dsp" / f"{cid}.json", encoding="utf-8"))
    return Z.f_from_json(d[d.get("used", "fresh")])


def meta_of(cid):
    return prompts[cid]["meta"]


def free():
    """Release GPU memory after the caller has dropped its references (del)."""
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


_QWEN = _CONV = None


def get_converter():
    """The converter: --converter (e.g. Qwen3-14B-FP8, one GPU) or, by default, the Qwen3-8B judge model itself."""
    global _CONV
    if _CONV is None:
        if a.mock or not a.converter:
            _CONV = get_qwen()
        else:
            t = time.time()
            with load_lock():
                _CONV = Z.Qwen3(a.converter, Z.DEV_QWEN)
            print(f"converter {CONV_NAME} loaded from {a.converter} on {Z.DEV_QWEN} in {time.time() - t:.0f} s", flush=True)
    return _CONV


def get_qwen():
    """Qwen3-8B, loaded once (converter + judge)."""
    global _QWEN
    if _QWEN is None:
        if a.mock:
            _QWEN = Z.MockConverter(gts)
        else:
            path = a.qwen or Z.find_qwen3_8b(a.input_root)
            assert path, "Qwen3-8B not found: attach the output of 01_fetch_judges (or pass --qwen)"
            t = time.time()
            with load_lock():
                _QWEN = Z.Qwen3(path, Z.DEV_QWEN)
            print(f"Qwen3-8B loaded from {path} on {Z.DEV_QWEN} in {time.time() - t:.0f} s", flush=True)
    return _QWEN


# ===================================================================================================== 1. caption
if "caption" in DO:
    done = {(r["clip_id"], r["k"]) for r in load_all(CAP)}
    jobs = [(g["clip_id"], k) for g in gts for k in range(a.runs)]            # fixed list -> fixed worker shares
    my = [j for i, j in enumerate(jobs) if mine(i) and j not in done]
    todo = [g for g in gts if any(j[0] == g["clip_id"] for j in my)]
    print(f"caption: {len(my)} run(s) to do here", flush=True)
    if todo:
        if a.mock:
            cap = Z.MockMossProse(gts)
        else:
            code = a.moss_code or Z.find_moss_code(a.input_root)
            weights = a.moss_weights or Z.find_moss_weights(a.input_root)
            assert code, ("MOSS-Audio code (src/modeling_moss_audio.py) not found: attach your moss-audio-8B notebook "
                          "(MOSS-Audio-code/src), or set CLONE_MOSS_CODE = True in 02_fetch_wheels")
            assert weights, ("MOSS-Audio-8B weights (config.json with MossAudioModel + *.safetensors) not found: attach "
                             "your moss-audio-8B notebook (moss-audio-8b-instruct/)")
            t = time.time()
            with load_lock():
                cap = Z.Moss(code, weights, Z.DEV_MOSS)
            print(f"MOSS loaded from {weights} (code {code}) on {Z.DEV_MOSS} in {time.time() - t:.0f} s", flush=True)
        bar = Z.progress(len(my), "caption", "run")
        for g in todo:
            cid = g["clip_id"]; p = prompts[cid]
            need = [k for c2, k in my if c2 == cid]
            t = time.time()
            base = 1500 + int(Z.hashlib.sha256(cid.encode()).hexdigest()[:6], 16)
            improved = p.get("describe") == "improved"
            chat = Z.moss_chatml(Z.system_for(p), p["user"])     # golden system prompt, or its fact-free variant
            f = used_f(cid); rows = []
            for k in need:                      # run 0 greedy (the official output), runs 1.. sampled (seed per run)
                gen = dict(Z.MOSS_GEN, temperature=None) if k == 0 else Z.MOSS_GEN
                txt = cap.generate(wav(cid), chat, seed=base + k, **gen)
                moss = dc.tidy(Z.clean_moss(txt))
                # improved: the measured sentences are written by code from the golden DSP (zs_measured.compose)
                desc = dc.tidy(ZM.compose(moss, f, p["language"])) if improved else moss
                lang = p["language"] or Z.read_language(moss)        # golden describe(): read back when not given
                flags = dc.lint(desc, f, lang if lang != "unknown" else r"[A-Z][a-z]+")
                rows.append({"clip_id": cid, "k": k, "greedy": k == 0, "raw": txt, "moss_text": moss,
                             "describe": "improved" if improved else "golden", "description": desc,
                             "words": len(desc.split()), "lint_flags": flags, "language": lang,
                             "placeholders_dropped": len(ZM.PLACEHOLDER.findall(moss)) if improved else 0,
                             "language_read_back": not p["language"]})
            Z.append_jsonl(CAP_W, rows)
            print(f"captioned {cid}: {len(need)} run(s) in {time.time() - t:.0f} s, words {[r['words'] for r in rows]}, "
                  f"language {[r['language'] for r in rows]}", flush=True)
            bar.update(len(need))
        bar.close()
        del cap
        free()
    else:
        print("caption: all done", flush=True)


# ===================================================================================================== 2. convert
_CAP_LANG = None


def convert_inputs(cid, k):
    """(language, gender, transcript) for the converter. MOSS runs: only what MOSS had (the mode's meta; the language
    MOSS was given, else the one it wrote, read back). Golden control ('gt'): the dataset meta, as the GT was made."""
    global _CAP_LANG
    if k == "gt":
        m = prompts[cid].get("gt_meta") or meta_of(cid)
        return m["language"] or "unknown", m["gender"], m["transcript_raw"] or ""
    if _CAP_LANG is None:
        _CAP_LANG = {(r["clip_id"], r["k"]): r.get("language") for r in load_all(CAP)}
    m = meta_of(cid)
    return _CAP_LANG.get((cid, k)) or m["language"] or "unknown", m["gender"], m["transcript_raw"] or ""


def convert_rows(items):
    """items = [(clip_id, k, description)] -> converted rows (golden convert prompt + golden post-processing).
    MOSS rows (round 29): a gender the mode did not give is read back from the description's own words (as the language
    is), so the golden code writes speaker_gender; improved descriptions also carry the claims of the sentences the code
    wrote (zs_measured.measured_parts), which replace the converter's claims with those ids. Golden controls: as before."""
    its = []
    for cid, k, desc in items:
        lang, gender, tx = convert_inputs(cid, k)
        it = {"clip_id": cid, "k": k, "description": desc, "language": lang, "gender": gender, "transcript": tx,
              "duration_s": prompts[cid]["duration_s"]}
        if k != "gt":
            if not gender:
                it["gender"] = Z.read_gender(desc)
                it["gender_read_back"] = it["gender"] is not None
            if prompts[cid].get("describe") == "improved":
                mp = ZM.measured_parts(used_f(cid))
                it["code_claims"], it["code_ids"] = mp["claims"], mp["code_ids"]
        its.append(it)
    rows = ZC.convert_items(get_converter(), its, 3000, a.conv_batch)
    for r in rows:
        r["converter"] = CONV_NAME
    return rows


if "convert" in DO:
    done = {(r["clip_id"], r["k"]) for r in load_all(CONV)}
    order = {g["clip_id"]: i for i, g in enumerate(gts)}
    caps = sorted([r for r in load_all(CAP) if r["k"] < a.runs and r["clip_id"] in order],
                  key=lambda r: (order[r["clip_id"]], r["k"]))
    every = [(r["clip_id"], r["k"], r["description"]) for r in caps]
    every += [(g["clip_id"], "gt", g["description"]) for g in gts]                 # converter ceiling (controls)
    items = [x for i, x in enumerate(every) if mine(i) and (x[0], x[1]) not in done]
    print(f"convert: {len(items)} description(s) to convert ({sum(1 for i in items if i[1] == 'gt')} golden controls) "
          f"with {CONV_NAME}", flush=True)
    step = max(1, a.conv_batch) * 3
    bar = Z.progress(len(items), "convert", "desc")
    for i in range(0, len(items), step):
        t = time.time()
        rows = convert_rows(items[i:i + step])
        Z.append_jsonl(CONV_W, rows)
        print(f"  converted {min(i + step, len(items))}/{len(items)} in {time.time() - t:.0f} s; "
              f"claims {[r['n_claims'] for r in rows]}; JSON failures {sum(not r['parse_ok'] for r in rows)}; "
              f"retried {sum(bool(r.get('retried')) for r in rows)}", flush=True)
        bar.update(len(rows))
    bar.close()


# ===================================================================================================== 3. score
def load_judges():
    if a.mock:
        from mock_models2 import MockJudge
        return Judges(MockJudge(0.0, 1), MockJudge(0.0, 2))
    from models import NLIJudge
    qwen = nli = None
    try:
        qwen = get_qwen()
    except Exception as e:
        print("!! Qwen3-8B could not load, continuing with DeBERTa only:", str(e)[:300], flush=True)
    try:
        path = a.nli or Z.find_deberta_nli(a.input_root)
        with load_lock():
            nli = NLIJudge(path, Z.DEV_NLI)
        print(f"DeBERTa NLI loaded from {path} on {Z.DEV_NLI}", flush=True)
    except Exception as e:
        print("!! DeBERTa could not load:", str(e)[:300], flush=True)
    assert qwen or nli, "no judge could be loaded"
    return Judges(qwen, nli)


def sub_rubric(recs, keep):
    rs = [r for r in recs if keep(r)]
    return rubric(rs) if rs else None


class HedgeUnlessGolden:
    """Stand-in for compare2.HEDGE used only for the *_hedge_fixed numbers: the teammate's regex flags any bare 'or',
    so a label identical to the golden one ('no pauses of 200 ms or more', 'colleague or supervisor') is scored
    'hedged' (0). Here a label/span equal to a golden label/span of the clip is never a hedge."""
    def __init__(self, gat):
        import common2
        from consensus import norm_label
        self.rx, self.norm = common2.HEDGE, norm_label
        self.golden = {norm_label(x["label"]) for x in gat if x["label"]} | {norm_label(x["src"]) for x in gat if x.get("src")}

    def search(self, text):
        return None if self.norm(text) in self.golden else self.rx.search(text)


def score_hedge_fixed(gat, runs, descs, cons, raw_desc, J):
    import compare2
    orig = compare2.HEDGE
    compare2.HEDGE = HedgeUnlessGolden(gat)
    try:
        rr = [rubric(compare(gat, r, d, J)[0]) for r, d in zip(runs, descs)]
        cr = rubric(compare(gat, cons, raw_desc, J)[0])
    finally:
        compare2.HEDGE = orig
    return cr, round(sum(x["score"] for x in rr) / len(rr), 4), rr


my_clips = [g for i, g in enumerate(gts) if mine(i)] if "score" in DO else []
if my_clips:
    print(f"score: {len(my_clips)} clip(s) here: {[g['clip_id'] for g in my_clips]}", flush=True)
    J = load_judges()
    caps_all = load_all(CAP)
    conv_all = {(r["clip_id"], r["k"]): r for r in load_all(CONV)}
    for g in my_clips:
        cid = g["clip_id"]
        caps = sorted([r for r in caps_all if r["clip_id"] == cid and r["k"] < a.runs], key=lambda r: r["k"])
        if not caps:
            print("no captions for", cid); continue
        t = time.time()
        gat = flatten(g["claims"])
        runs, descs, n_conv_fail = [], [], 0
        for c in caps:
            cv = conv_all.get((cid, c["k"]))
            if cv is None or not cv["parse_ok"]:
                n_conv_fail += 1
            runs.append(flatten(cv["structured"]["claims"]) if cv else [])
            descs.append(c["description"])
        # ---- the teammate's scoring (weakness_script/run_v2.py stage 2), unchanged
        cons = consensus_atoms(runs, registry); raw_desc = medoid_description(descs)
        run_recs = [compare(gat, r, d, J)[0] for r, d in zip(runs, descs)]
        cons_recs, nw = compare(gat, cons, raw_desc, J)
        stats = field_confidence(gat, runs, run_recs)
        res = {"clip_id": cid, "language": g["language"], "source": g.get("source"), "duration_s": g["duration_s"],
               "gender": g.get("gender"), "age_group": g.get("age_group"), "scenario": g.get("scenario"),
               "transcript": g.get("transcript"), "gt_description": g.get("description"),
               "gt_atoms": gat, "n_runs": len(runs), "parse_failures": n_conv_fail,
               "run_rubric": [rubric(r) for r in run_recs], "raw": {"description": raw_desc, "words": nw, "claims": unflatten(cons)},
               "raw_rubric": rubric(cons_recs), "raw_records": cons_recs, "run_records": run_recs, "fields": stats, "cons_atoms": cons}
        sc = [r["score"] for r in res["run_rubric"]]
        res["run_score_mean"] = round(sum(sc) / len(sc), 4)
        res["overall_confidence"] = round(sum(s["confidence"] * s["w"] for s in stats) / (sum(s["w"] for s in stats) or 1), 3)
        # ---- additions: official (greedy run 0), groups, rubric without metadata-given facts, converter ceiling
        m = meta_of(cid)
        given = prompts[cid].get("given")
        if given is None:                                    # prompts.jsonl written before the round-0 modes
            given = Z.given_ids(dict(m, language_from_metadata=True))
        grp = lambda r: Z.group_of(r["id"], r["item"], given)
        i0 = next((i for i, c in enumerate(caps) if c["k"] == 0), None)
        res["mode"] = prompts[cid].get("mode", "oracle"); res["given"] = list(given)
        res["rubric_official"] = res["run_rubric"][i0] if i0 is not None else None
        res["official_greedy"] = bool(i0 is not None and caps[i0].get("greedy"))
        res["language_used"] = (caps[i0].get("language") if i0 is not None else None) or m.get("language")
        res["language_correct"] = (str(res["language_used"] or "").lower() == str(g["language"] or "").lower())
        res["asr"] = prompts[cid].get("asr")
        for r in cons_recs + [x for rr in run_recs for x in rr] + stats:
            r["group"] = grp(r)
        res["rubric_by_group"] = {k: sub_rubric(cons_recs, lambda r, k=k: r["group"] == k) for k in Z.GROUPS}
        res["rubric_without_given"] = sub_rubric(cons_recs, lambda r: r["group"] != "given")
        ng = [sub_rubric(rr, lambda r: r["group"] != "given") for rr in run_recs]
        res["run_score_mean_without_given"] = round(statistics.mean(x["score"] for x in ng if x), 4) if any(ng) else None
        hf_cons, hf_runs, hf_each = score_hedge_fixed(gat, runs, descs, cons, raw_desc, J)
        res["rubric_hedge_fixed"], res["run_score_mean_hedge_fixed"] = hf_cons, hf_runs
        res["rubric_official_hedge_fixed"] = hf_each[i0] if i0 is not None else None
        gc_row = conv_all.get((cid, "gt"))
        if gc_row:
            gconv = flatten(gc_row["structured"]["claims"])
            crec, _ = compare(gat, gconv, g["description"], J)
            res["converter_ceiling"] = rubric(crec)
            res["converter_ceiling_without_given"] = sub_rubric(crec, lambda r: grp(r) != "given")
            res["converter_ceiling_hedge_fixed"] = score_hedge_fixed(gat, [gconv], [g["description"]], gconv, g["description"], J)[0]
        res["moss_runs"] = [{"k": c["k"], "greedy": c.get("greedy", False), "language": c.get("language"),
                             "description": c["description"], "moss_text": c.get("moss_text", c["description"]),
                             "words": c["words"], "lint_flags": c["lint_flags"], "refine": c.get("refine")} for c in caps]
        res["describe"] = prompts[cid].get("describe", "golden")
        res["converter"] = next((r.get("converter") for (c2, _), r in conv_all.items() if c2 == cid and r.get("converter")), "Qwen3-8B")
        res["convert"] = [{"k": k, "parse_ok": r["parse_ok"], "n_claims": r["n_claims"], "problems": r["problems"][:40],
                           "errors": r["errors"][:20], "warnings": r["warnings"][:20]}
                          for (c2, k), r in sorted(conv_all.items(), key=lambda x: str(x[0][1])) if c2 == cid]
        res["prompt_user"] = prompts[cid]["user"]; res["measured_source"] = prompts[cid]["measured_source"]
        res["dsp_parity"] = {k: parity.get(cid, {}).get(k) for k in ("exact", "measured_text_identical")}
        json.dump(res, open(out / "results" / f"{cid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        cc = res.get("converter_ceiling", {}).get("score") if gc_row else None
        print(f"{cid}: rubric(official)={(res['rubric_official'] or {}).get('score', 0):.3f}  "
              f"rubric(consensus)={res['raw_rubric']['score']:.3f}  rubric(runs mean)={res['run_score_mean']:.3f}  "
              f"without given={(res['rubric_without_given'] or {}).get('score', 0):.3f}  confidence={res['overall_confidence']:.3f}  "
              f"weak={sum(s['weak'] for s in stats)}/{len(stats)}  converter ceiling={cc}  ({time.time() - t:.0f} s)", flush=True)
    j_cache = J.cache
    trusts = collections.Counter(round(v[3], 2) for v in j_cache.values())
    print(f"judge calls: {len(j_cache)}; trust values {dict(trusts)} (1.0 = both judges agree, 0.5 = disagree, 0.75 = one judge)", flush=True)


# ===================================================================================================== 4. report
def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def score_of(x):
    return x["score"] if isinstance(x, dict) else None


def boot_ci(xs, n=1000, seed=1500):
    """95% bootstrap CI of the mean over clips (n resamples with replacement, seeded; positions 2.5% / 97.5% of the
    sorted replicate means, no interpolation)."""
    xs = [float(x) for x in xs if x is not None]
    if len(xs) < 2:
        return None
    r = random.Random(seed)
    reps = sorted(sum(r.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(reps[int(0.025 * n) - 1], 3), round(reps[int(0.975 * n) - 1], 3)]


MODE_TEXT = {
    "audio_only": "Round 0, pass A (audio_only): MOSS got only the audio + the golden describe prompt: language "
                  "'unknown' (MOSS names it), no gender / age ('none given; decide by listening'), transcript '(not "
                  "available)', MEASURED from the golden DSP. No dataset metadata.",
    "audio_only_lid": "Round 0, pass A (audio_only): MOSS got only the audio + the golden describe prompt: language = "
                      "MOSS's own answer to 'Hindi or Tamil?', no gender / age ('none given; decide by listening'), "
                      "transcript '(not available)', MEASURED from the golden DSP. No dataset metadata.",
    "asr": "Round 0, pass B (asr): MOSS answered 'Hindi or Tamil?', IndicWhisper transcribed the clip in that language, "
           "then MOSS got the audio + that transcript + the golden describe prompt (language = its own answer, no "
           "gender / age, MEASURED from the golden DSP). No dataset metadata.",
    "oracle": "Oracle: MOSS got the golden describe prompt with the dataset metadata (language, gender, age) and the "
              "dataset transcript, as the golden model did.",
}


if REPORT:
    rs = [json.load(open(p, encoding="utf-8")) for p in sorted((out / "results").glob("*.json"))]
    rs = [r for r in rs if r["clip_id"] in {g["clip_id"] for g in gts}]
    if not rs:
        sys.exit("no results yet: run the score stage")
    tr = collections.Counter(round(x["trust"], 2) for r in rs for rr in r["run_records"] for x in rr
                             if x.get("qwen") is not None or x.get("nli") is not None)
    print(f"judged atoms (all runs, all clips): {sum(tr.values())}; trust {dict(tr)} "
          "(1.0 = both judges agree, 0.5 = disagree, 0.75 = one judge)", flush=True)
    # ---- summary.csv
    cols = ["clip_id", "mode", "language", "source", "duration_s", "rubric_official", "rubric_consensus",
            "rubric_runs_mean", "overall_confidence",
            "weak_fields", "fields", "rubric_without_given", "runs_mean_without_given", "rubric_given", "rubric_measured",
            "rubric_heard", "rubric_intent", "converter_ceiling", "rubric_hedge_fixed", "runs_mean_hedge_fixed",
            "converter_ceiling_hedge_fixed", "moss_words_mean", "lint_flags", "convert_failures",
            "convert_validation_errors", "dsp_exact", "rubric_official_hedge_fixed", "language_used",
            "language_correct", "asr_cer"]
    srows = []
    for r in rs:
        bg = r.get("rubric_by_group") or {}
        srows.append({"clip_id": r["clip_id"], "mode": r.get("mode", "oracle"), "language": r["language"],
                      "source": r.get("source"), "duration_s": r["duration_s"],
                      "rubric_official": score_of(r.get("rubric_official")), "rubric_consensus": r["raw_rubric"]["score"], "rubric_runs_mean": r["run_score_mean"],
                      "overall_confidence": r["overall_confidence"], "weak_fields": sum(s["weak"] for s in r["fields"]),
                      "fields": len(r["fields"]), "rubric_without_given": score_of(r.get("rubric_without_given")),
                      "runs_mean_without_given": r.get("run_score_mean_without_given"),
                      **{f"rubric_{k}": score_of(bg.get(k)) for k in Z.GROUPS},
                      "converter_ceiling": score_of(r.get("converter_ceiling")),
                      "rubric_hedge_fixed": score_of(r.get("rubric_hedge_fixed")),
                      "runs_mean_hedge_fixed": r.get("run_score_mean_hedge_fixed"),
                      "converter_ceiling_hedge_fixed": score_of(r.get("converter_ceiling_hedge_fixed")),
                      "moss_words_mean": mean([m["words"] for m in r.get("moss_runs", [])]),
                      "lint_flags": sum(len(m["lint_flags"]) for m in r.get("moss_runs", [])),
                      "convert_failures": r.get("parse_failures"),
                      "convert_validation_errors": sum(len(c["errors"]) for c in r.get("convert", []) if c["k"] != "gt"),
                      "dsp_exact": (r.get("dsp_parity") or {}).get("exact"),
                      "rubric_official_hedge_fixed": score_of(r.get("rubric_official_hedge_fixed")),
                      "language_used": r.get("language_used"), "language_correct": r.get("language_correct"),
                      "asr_cer": (r.get("asr") or {}).get("cer_vs_dataset")})
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(srows)

    # ---- weak_areas.csv: every ground-truth field of every clip, aggregated by atomic id / item / axis / group
    fields = [dict(f, clip_id=r["clip_id"], language=r["language"]) for r in rs for f in r["fields"]]
    status = collections.defaultdict(collections.Counter)
    for r in rs:
        for rr in r["run_records"]:
            for x in rr:
                status[("atomic_id", x["id"])][x["status"]] += 1
                status[("item", x["item"])][x["status"]] += 1
                status[("axis", x["axis"])][x["status"]] += 1
                status[("group", x.get("group"))][x["status"]] += 1
    wrows = []
    for level, key in (("group", "group"), ("axis", "axis"), ("item", "item"), ("atomic_id", "id")):
        by = collections.defaultdict(list)
        for f in fields:
            by[f.get(key)].append(f)
        for k, fs in by.items():
            st = status[(level, k)]; tot = sum(st.values()) or 1
            lang = lambda L: [f["accuracy"] for f in fs if str(f["language"]).lower() == L]
            wrows.append({"level": level, "key": k, "n_fields": len(fs), "n_clips": len({f["clip_id"] for f in fs}),
                          "accuracy": mean([f["accuracy"] for f in fs]), "confidence": mean([f["confidence"] for f in fs]),
                          "stability": mean([f["stability"] for f in fs]), "judge_trust": mean([f["trust"] for f in fs]),
                          "weak_rate": mean([float(f["weak"]) for f in fs]),
                          "main_failure": (collections.Counter(f["main_failure"] for f in fs if f["main_failure"]).most_common(1) or [[None]])[0][0],
                          **{f"pct_{s}": round(st[s] / tot, 3) for s in ("stated", "contradicted", "missed", "mistimed", "hedged")},
                          "priority_sum": round(sum(f["priority"] for f in fs), 3),
                          "accuracy_hindi": mean(lang("hindi")), "accuracy_tamil": mean(lang("tamil")),
                          "example_gt": fs[0]["gt"][:120]})
    order = {"group": 0, "axis": 1, "item": 2, "atomic_id": 3}
    wrows.sort(key=lambda x: (order[x["level"]], -x["priority_sum"]))
    with open(out / "weak_areas.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(wrows[0])); w.writeheader(); w.writerows(wrows)

    # ---- overall numbers
    CI_KEYS = ("rubric_official", "rubric_runs_mean", "rubric_consensus", "overall_confidence")

    def agg(rows, L=None):
        rr = [x for x in rows if L is None or str(x["language"]).lower() == L]
        v = {k: mean([x[k] for x in rr]) for k in ("rubric_official", "rubric_consensus", "rubric_runs_mean",
                                                   "overall_confidence", "rubric_without_given", "rubric_given",
                                                   "rubric_measured", "rubric_heard", "rubric_intent",
                                                   "converter_ceiling", "rubric_hedge_fixed", "runs_mean_hedge_fixed",
                                                   "converter_ceiling_hedge_fixed", "rubric_official_hedge_fixed",
                                                   "asr_cer")}
        v["language_correct"] = mean([float(x["language_correct"]) for x in rr if x["language_correct"] is not None])
        v["ci95"] = {k: boot_ci([x[k] for x in rr]) for k in CI_KEYS}
        return v | {"clips": len(rr)}
    overall = {"all": agg(srows), "hindi": agg(srows, "hindi"), "tamil": agg(srows, "tamil")}
    mode = srows[0]["mode"]
    if mode == "audio_only" and any(p.get("language_source") == "moss_lid" for p in prompts.values()):
        mode = "audio_only_lid"
    describe = rs[0].get("describe", "golden")
    DESCRIBE_TEXT = {"improved": "Improved: the short reference description in the golden system prompt is replaced by a "
                                 "template with no facts, and the measured sentences are written by code from the golden "
                                 "DSP (MOSS's own measured clauses removed).",
                     "golden": "Golden system prompt unchanged; MOSS's text used as it is."}[describe]
    converter = rs[0].get("converter", "Qwen3-8B")
    json.dump({"mode": mode, "mode_text": MODE_TEXT.get(mode), "describe": describe, "describe_text": DESCRIBE_TEXT,
               "converter": converter,
               "overall": overall, "clips": srows}, open(out / "summary.json", "w", encoding="utf-8"), indent=1)

    # ---- summary.md
    ids = [w for w in wrows if w["level"] == "atomic_id"]
    ci = lambda v, k: f"{v[k]} [{v['ci95'][k][0]}, {v['ci95'][k][1]}]" if v.get("ci95", {}).get(k) else str(v[k])
    head = ["", "## Official numbers (95% bootstrap CI over clips)", "",
            "| scope | clips | rubric official (greedy run 0) | rubric runs mean | rubric consensus | confidence | language correct | ASR CER | converter ceiling |",
            "|---|---|---|---|---|---|---|---|---|"]
    for k, v in overall.items():
        head.append(f"| {k} | {v['clips']} | {ci(v, 'rubric_official')} | {ci(v, 'rubric_runs_mean')} | "
                    f"{ci(v, 'rubric_consensus')} | {ci(v, 'overall_confidence')} | {v['language_correct']} | "
                    f"{v['asr_cer']} | {v['converter_ceiling']} |")
    md = [f"# Zero-shot MOSS-Audio-8B vs golden truth ({mode}, {describe}, converter {converter})", "",
          f"{MODE_TEXT.get(mode, '')} {DESCRIBE_TEXT} {len(rs)} clips, {rs[0]['n_runs']} MOSS runs each (run 0 greedy = official, the "
          "others sampled). Rubric = max(0, (Σw·stated − Σw·contradicted) / Σw) over the golden "
          "atoms (weights sound 1, ecology 1.5, intent 2.5). Confidence = 5-run stability × judge trust (Qwen3-8B + DeBERTa). "
          "Weak field = not (confidence ≥ 0.6 and accuracy ≥ 0.6). *given* = language/gender/age from metadata, "
          "*measured* = facts copied from MEASURED, *heard* = facts MOSS must hear, *intent* = addressee/subtext/change. "
          "Converter ceiling = the golden description itself converted by Qwen3-8B and scored the same way. "
          "*hedge-fixed* = the same scoring, except that a label identical to the golden one is never counted as a hedge "
          "(the teammate's regex flags any bare 'or', e.g. 'no pauses of 200 ms or more').", *head, "",
          "## All scores", "",
          "| scope | clips | rubric (consensus) | rubric (runs mean) | confidence | without given | given | measured | heard | intent | converter ceiling | hedge-fixed (consensus) | hedge-fixed (runs mean) | ceiling hedge-fixed |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in overall.items():
        md.append(f"| {k} | {v['clips']} | " + " | ".join(str(v[c]) for c in ("rubric_consensus", "rubric_runs_mean", "overall_confidence",
                  "rubric_without_given", "rubric_given", "rubric_measured", "rubric_heard", "rubric_intent", "converter_ceiling",
                  "rubric_hedge_fixed", "runs_mean_hedge_fixed", "converter_ceiling_hedge_fixed")) + " |")
    md += ["", "## Per clip", "", "| clip | lang | language used | rubric official | rubric consensus | runs mean | confidence | weak / fields | without given | ceiling | ASR CER |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in srows:
        md.append(f"| {s['clip_id']} | {s['language']} | {s['language_used']} | {s['rubric_official']} | {s['rubric_consensus']} | "
                  f"{s['rubric_runs_mean']} | {s['overall_confidence']} | {s['weak_fields']}/{s['fields']} | "
                  f"{s['rubric_without_given']} | {s['converter_ceiling']} | {s['asr_cer']} |")
    md += ["", "## Weakest areas (atomic ids, by summed priority)", "", "| atomic id | fields | accuracy | confidence | weak rate | main failure | hindi acc | tamil acc |", "|---|---|---|---|---|---|---|---|"]
    for w_ in ids[:20]:
        md.append(f"| {w_['key']} | {w_['n_fields']} | {w_['accuracy']} | {w_['confidence']} | {w_['weak_rate']} | {w_['main_failure']} | "
                  f"{w_['accuracy_hindi']} | {w_['accuracy_tamil']} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- report.html: overview + the teammate's per-clip page + MOSS runs / MEASURED / convert problems
    from review2 import CSS, clip_html
    E = html.escape
    def table(rows, keys):
        return ("<table><tr>" + "".join(f"<th>{E(k)}</th>" for k in keys) + "</tr>" +
                "".join("<tr>" + "".join(f"<td>{E(str(r.get(k)))}</td>" for k in keys) + "</tr>" for r in rows) + "</table>")
    parts = [CSS, "<div class='c'><h2>Zero-shot MOSS-Audio-8B vs golden truth</h2>",
             "<p>" + E(md[2]) + "</p>", "<h3>Overall</h3>",
             table([dict(scope=k, **v) for k, v in overall.items()], ["scope", "clips", "rubric_official", "ci95",
                   "rubric_consensus", "rubric_runs_mean", "overall_confidence", "language_correct", "asr_cer", "rubric_without_given", "rubric_given", "rubric_measured", "rubric_heard", "rubric_intent",
                   "converter_ceiling", "rubric_hedge_fixed", "runs_mean_hedge_fixed", "converter_ceiling_hedge_fixed"]),
             "<h3>Per clip</h3>", table(srows, cols),
             "<h3>Weak areas</h3>", table([w_ for w_ in wrows if w_["level"] != "atomic_id"], list(wrows[0])),
             "<h3>Weakest atomic ids</h3>", table(ids[:30], list(wrows[0])), "</div>"]
    for r in rs:
        parts.append(clip_html(r, data / "wavs" / f"{r['clip_id']}.wav"))
        extra = [f"<div class='c'><h3>{E(r['clip_id'])}: MOSS input and all runs</h3>",
                 "<p><b>Prompt user message</b> (system = golden DESCRIBE_SYSTEM)</p><pre class='box'>" + E(r.get("prompt_user", "")) + "</pre>"]
        bg = r.get("rubric_by_group") or {}
        extra.append("<p>" + "".join(f"<span class='pill'>{k} {score_of(bg.get(k))}</span>" for k in Z.GROUPS) +
                     f"<span class='pill'>without given <b>{score_of(r.get('rubric_without_given'))}</b></span>"
                     f"<span class='pill'>converter ceiling <b>{score_of(r.get('converter_ceiling'))}</b></span></p>")
        extra.append(f"<p><span class='pill'>official (greedy run 0) <b>{score_of(r.get('rubric_official'))}</b></span>"
                     f"<span class='pill'>language used {E(str(r.get('language_used')))} "
                     f"({'correct' if r.get('language_correct') else 'WRONG'})</span>"
                     + (f"<span class='pill'>ASR CER {E(str((r.get('asr') or {}).get('cer_vs_dataset')))}</span>" if r.get("asr") else "")
                     + "</p>")
        for m in r.get("moss_runs", []):
            tag = "greedy, OFFICIAL" if m.get("greedy") else "sampled"
            extra.append(f"<p><b>Run {m['k']}</b> ({tag}; {m['words']} words; language {E(str(m.get('language')))}; "
                         f"lint: {E('; '.join(m['lint_flags']) or 'none')})</p><div class='box'>{E(m['description'])}</div>")
            rf = m.get("refine") or {}
            if rf.get("weak"):                            # zs_refine.py: GT-free weak fields, fixes, the text before
                extra.append("<p style='color:#a40'>Refined (no ground truth used): " + E("; ".join(
                    f"{k}: {why} -> {rf['fixes'].get(k, {}).get('value')} ({rf['fixes'].get(k, {}).get('source')}, "
                    f"agreement {rf['fixes'].get(k, {}).get('agreement')})" for k, why in rf["weak"].items())) + "</p>"
                    f"<p style='color:#666'>Before the refinement:</p><div class='box' style='color:#666'>{E(rf['before'])}</div>")
            elif m.get("moss_text") and m["moss_text"] != m["description"]:
                extra.append(f"<p style='color:#666'>MOSS wrote (before the measured sentences were written by code):</p>"
                             f"<div class='box' style='color:#666'>{E(m['moss_text'])}</div>")
        for c in r.get("convert", []):
            if c["problems"] or c["errors"]:
                extra.append(f"<p><b>Convert {c['k']}</b>: {c['n_claims']} claims, JSON {'ok' if c['parse_ok'] else 'FAILED'}; "
                             f"errors: {E('; '.join(c['errors'][:5]) or 'none')}; problems: {E('; '.join(c['problems'][:8]))}</p>")
        extra.append("</div>")
        parts.append("".join(extra))
    (out / "report.html").write_text("<meta charset='utf-8'><title>Zero-shot MOSS report</title>" + "".join(parts), encoding="utf-8")

    print("\n".join(head))
    print(f"\nwrote {out / 'summary.csv'}, {out / 'weak_areas.csv'}, {out / 'summary.md'}, {out / 'report.html'}", flush=True)
