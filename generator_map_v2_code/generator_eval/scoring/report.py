"""One evaluation run (SPEC 5): collect every result into the results store (SPEC 12.1), then score it with
`rescore`, which reads the store only. `compare` puts two stored runs side by side (round vs round, SPEC 10.3)."""
import csv
import hashlib
import json
import sys
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from core import data, llm, local_llm, settings
from core.measure import check_pins, embed_clip, measure_clip, transcribe_clip
from core.parallel import cpu_map
from core.schema import CheckResult, ItemReport, RunReport, SampleReport
from metrics import naturalness
from metrics.cer import cer, is_broken, normalise
from metrics.tags import tags_from_claims, tags_from_row
from proxy import model as proxy_model
from relevance import claims as claims_mod
from relevance.checks import check
from relevance.fixed import fixed_checks, judge_answers
from relevance.judge import broken_results, judge_sample, prompt_version
from scoring import score, store


def _id(item: dict) -> str:
    return item.get("clip_id") or item["item_id"]


def _from_db(item: dict) -> bool:
    return "part" in item and "measure_json" in item


def write_csv(path: Path, rows: list[dict]) -> None:
    """Rows may have different keys (columns = their union, in first-seen order); lists and dicts as JSON."""
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()}
                    for r in rows)


def _k_of(items: list[dict], run_dir: Path, mode: str) -> int:
    """K from the run folder: the same for every item; 1 in train mode, at least 2 in eval mode."""
    ks = {_id(i): data.count_generated(run_dir, _id(i)) for i in items}
    if 0 in ks.values():
        raise FileNotFoundError(f"no wavs for {[c for c, k in ks.items() if not k][:5]} under {run_dir}")
    if len(set(ks.values())) > 1:
        raise ValueError(f"items have different K: {dict(list(ks.items())[:5])}")
    k = next(iter(ks.values()))
    if (mode == "train") != (k == 1):
        raise ValueError(f"mode {mode} needs K {'= 1' if mode == 'train' else '>= 2'}, the run folder has K = {k}")
    return k


def _claims(item: dict, cstore, budget, raw_log) -> tuple[list[dict], str]:
    """Flattened atomics and how they were obtained."""
    if item.get("claims_json"):
        status = "database"
    else:
        status = "stored" if claims_mod.store_get(cstore, item["description"]) is not None else "converted"
    try:
        atomics = claims_mod.flatten(claims_mod.claims_for(item, cstore, budget, raw_log))
    except llm.BudgetExceeded:
        return [], "not converted (budget)"
    return atomics, (status if atomics else "conversion failed")


def _with(r: CheckResult, **kw) -> CheckResult:
    return CheckResult(**{**r.model_dump(), **kw})


def _measure_job(path: str, text: str) -> dict:
    """analyse() of one wav, in a worker process (cached on disk by measure_clip)."""
    y, sr = data.load_wav(path)
    return measure_clip(y, sr, text)


def _judge_job(path: str, text: str, jatoms: list[dict], cache, budget, raw_log):
    """One sample's judge call, in a worker thread: (results, cached), or None when the LLM is off (budget)."""
    y, _ = data.load_wav(path)
    try:
        return judge_sample(y, text, jatoms, cache, budget, raw_log)
    except llm.BudgetExceeded:
        return None


def _models(s: dict, judged_here: bool, pool, cache, budget, raw_log) -> None:
    """Main-thread stage of one sample: ASR and CER, every check, the judge call handed to `pool` (so it overlaps
    the model work), the ECAPA embedding and the naturalness features."""
    y, _ = data.load_wav(s["path"])
    m = s["m"]
    s["hyp"] = transcribe_clip(y, s["language"])
    s["cer"] = cer(s["text"], s["hyp"])
    s["broken"] = is_broken(s["cer"], m)
    results = [check(a, m) for a in s["atomics"]]
    for i, r in enumerate(results):
        if r.route == "asr":
            results[i] = _with(r, met=None if (s["cer"] is None and not s["broken"]) else not s["broken"],
                               measured=None if s["cer"] is None else round(s["cer"], 4), note=None)
    s["results"], s["jidx"] = results, [i for i, r in enumerate(results) if r.route == "judge"]
    if not s["broken"] and judged_here:
        s["future"] = pool.submit(_judge_job, str(s["path"]), s["text"], [s["atomics"][i] for i in s["jidx"]],
                                  cache, budget, raw_log)
    s["dsp"], s["mhubert"] = naturalness.clip_features(y, 16000)
    s["ecapa"] = embed_clip(y)


def _finish(s: dict) -> None:
    """The judge's answers into the checks (waits for its call), then the four fixed checks."""
    results, jidx = s["results"], s["jidx"]
    judged, cached, fixed_ans, unjudged = False, None, None, False
    if s["broken"]:
        jres = broken_results([s["atomics"][i] for i in jidx])
    elif "future" in s:
        out = s.pop("future").result()
        if out is None:
            jres, unjudged = [_with(results[i], note="budget exhausted") for i in jidx], True
        else:
            (res, cached), judged = out, True
            jres, fixed_ans = res[:len(jidx)], judge_answers(res)
    else:
        jres = [_with(results[i], note="not judged (profile)") for i in jidx]
    for i, r in zip(jidx, jres):
        results[i] = r
    y, _ = data.load_wav(s["path"])
    results += fixed_checks(s["atomics"], s["m"], y, s["text"], s["hyp"], fixed_ans)
    s.update(judged=judged, cached=cached, unjudged=unjudged)


def _naturalness_rows(items: list[dict], tags: dict, feats: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """naturalness_by_tag rows per language with a frozen reference (SPEC 10.2), and the reference hashes used."""
    rows, hashes = [], {}
    by_lang = defaultdict(list)
    for item in items:
        by_lang[item["language"]].append(_id(item))
    for lang, ids in sorted(by_lang.items()):
        path = settings.CACHE_DIR / f"reference_{lang}.npz"
        gen = defaultdict(lambda: {"dsp": [], "emb": []})
        for f in feats:
            if f["clip_id"] in ids:
                for fam, val in tags[f["clip_id"]].items():
                    gen[(fam, val)]["dsp"].append(f["dsp"])
                    gen[(fam, val)]["emb"].append(f["mhubert"])
        if not path.is_file():
            rows += [{"language": lang, "tag": f"{fam}={val}", "n": len(g["dsp"]), "note": f"no {path.name}"}
                     for (fam, val), g in sorted(gen.items())]
            continue
        ref = naturalness.load_reference(path)
        hashes[lang] = ref["meta"]["content_sha256"]
        gen_arr = {k: {"dsp": np.array(g["dsp"]), "emb": np.array(g["emb"])} for k, g in gen.items()}
        rows += [{"language": lang, **r} for r in naturalness.tag_report(gen_arr, ref, exclude_ids=ids)]
    return rows, hashes


def judged_samples(item_id: str, k: int, n: int | None) -> set[int]:
    """The samples of one description sent to the judge: n of 0..k-1 picked by the item id (the same positions in
    every round, so rounds compare on the same samples), or all when n is None."""
    if n is None or n >= k:
        return set(range(k))
    return set(random.Random(hashlib.sha256(item_id.encode()).hexdigest()).sample(range(k), n))


def limited(items: list[dict], profile: str) -> list[dict]:
    """The items a run scores: the profile's cap, then ITEM_LIMIT."""
    caps = [c for c in (settings.PROFILES[profile]["items"], settings.ITEM_LIMIT) if c is not None]
    return items[:min(caps)] if caps else items


def run(items: list[dict], run_dir: Path, mode: str, profile: str, ckpt_hash: str | None = None) -> RunReport:
    """Score the generated wavs in <run_dir>/<clip_id>/<k>.wav for these items; write the results store."""
    check_pins()
    run_dir, prof, started = Path(run_dir), settings.PROFILES[profile], time.time()
    items = limited(items, profile)
    k = _k_of(items, run_dir, mode)
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    raw_log = results_dir / "llm_raw.jsonl"
    raw_log.unlink(missing_ok=True)
    budget, cache, cstore = llm.Budget(prof["budget_usd"]), llm.LocalCache(), claims_mod.open_store()
    inputs, item_rows, plan, tags = [], [], [], {}
    # 1. items, claims and inputs (sequential: cheap; a convert call only for descriptions without claims)
    for item in items:
        iid, language = _id(item), item["language"]
        text = data.reference_text(item.get("transcript") or item.get("text") or "")
        atomics, status = _claims(item, cstore, budget, raw_log)
        tags[iid] = tags_from_row(item) if _from_db(item) else tags_from_claims(atomics, language)
        item_rows.append(ItemReport(clip_id=iid, source="database" if _from_db(item) else "jsonl",
                                    language=language, text=text, description=data.truncate_words(item["description"]),
                                    claims_status=status, n_samples=k, tags=tags[iid]).model_dump())
        for ki, path in enumerate(data.generated_paths(run_dir, iid)):
            sr, dur = data.wav_info(path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            rejected = f"sample rate {sr} Hz < {settings.MIN_SR} Hz" if sr < settings.MIN_SR else None
            inputs.append({"clip_id": iid, "k": ki, "path": str(path), "wav_sha256": sha, "native_sr": sr,
                           "duration_s": dur, "rejected": rejected,
                           "warning": f"longer than {settings.MAX_DURATION_S:g} s" if dur > settings.MAX_DURATION_S else None})
            if not rejected:
                plan.append({"iid": iid, "k": ki, "path": path, "sha": sha, "text": text, "language": language,
                             "atomics": atomics})
    # 2. measurements in CPU_WORKERS processes (before any model is loaded, so forking is safe)
    for s, m in zip(plan, cpu_map(_measure_job, [(str(s["path"]), s["text"]) for s in plan])):
        s["m"] = m
    # 3. models on this thread; judge calls in LLM_WORKERS threads, started as soon as a sample's CER is known
    if llm.is_local() and settings.PROFILES[profile]["judged"] != 0:
        # Load the local judge BEFORE any other torch model or thread exists: transformers switches torch's global default dtype to
        # bf16 while it loads, so loading it in a worker thread while the main thread builds ECAPA gives ECAPA bf16 weights (crash).
        local_llm.preload()
    pool = ThreadPoolExecutor(settings.LLM_WORKERS)
    try:
        t_m = time.time()
        print(f"[eval] speech recognition + speaker embeddings for {len(plan)} samples; judge calls are queued as samples become ready", file=sys.stderr, flush=True)
        for n_s, s in enumerate(plan, 1):
            _models(s, s["k"] in judged_samples(s["iid"], k, prof["judged"]), pool, cache, budget, raw_log)
            if n_s % 100 == 0 or n_s == len(plan):
                print(f"[eval] models done for {n_s}/{len(plan)} samples ({time.time() - t_m:.0f} s)", file=sys.stderr, flush=True)
        print("[eval] waiting for the remaining judge calls ...", file=sys.stderr, flush=True)
        for n_s, s in enumerate(plan, 1):
            _finish(s)
            if n_s % 100 == 0 or n_s == len(plan):
                print(f"[eval] judge results in for {n_s}/{len(plan)} samples ({time.time() - t_m:.0f} s since the models started)", file=sys.stderr, flush=True)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    # 4. rows in input order
    scored = {(s["iid"], s["k"]): s for s in plan}
    checks, samples, feats, unjudged = [], [], [], 0
    with open(results_dir / "measurements.jsonl", "w", encoding="utf-8") as mfile:
        for inp in inputs:
            iid, ki = inp["clip_id"], inp["k"]
            if inp["rejected"]:
                samples.append(SampleReport(clip_id=iid, k=ki, rejected=inp["rejected"]).model_dump())
                continue
            s = scored[(iid, ki)]
            unjudged += s["unjudged"]
            mfile.write(json.dumps({"clip_id": iid, "k": ki, "wav_sha256": s["sha"], "analyse": s["m"]},
                                   ensure_ascii=False) + "\n")
            for r in s["results"]:
                row = {"clip_id": iid, "k": ki, **r.model_dump(),
                       "cached": s["cached"] if r.route == "judge" and s["judged"] else None}
                row["measured"] = None if row["measured"] is None else str(row["measured"])
                checks.append(row)
            samples.append(SampleReport(clip_id=iid, k=ki, transcript=s["hyp"], reference_norm=normalise(s["text"]),
                                        transcript_norm=normalise(s["hyp"]), cer=s["cer"], broken=s["broken"],
                                        judged=s["judged"]).model_dump())
            feats.append({"clip_id": iid, "k": ki, "wav_sha256": s["sha"], "dsp": s["dsp"], "mhubert": s["mhubert"],
                          "ecapa": s["ecapa"]})
    nat_rows, ref_hashes = _naturalness_rows(items, tags, feats)
    write_csv(results_dir / "naturalness_by_tag.csv", nat_rows)
    for name, rows in (("inputs", inputs), ("checks", checks), ("samples", samples), ("items", item_rows)):
        store.write_table(results_dir, name, rows)
    store.write_features(results_dir, feats)
    store.write_manifest(results_dir, {
        "run_id": run_dir.name, "mode": mode, "k": k, "profile": profile, "ckpt_hash": ckpt_hash,
        "status": "incomplete" if budget.exhausted else "complete", "incomplete_reason": budget.exhausted,
        "unjudged_samples": unjudged, "started": started, "finished": time.time(), "device": naturalness.device(),
        "reference_hashes": ref_hashes, "llm_usage": budget.report(), "judge_prompt_version": prompt_version(),
        "convert_pv": claims_mod.convert_pv(), "models": {
            "asr": [settings.INDICCONFORMER_ID, settings.INDICCONFORMER_REVISION, settings.ASR_DECODING],
            "speaker": [settings.ECAPA_ID, settings.ECAPA_REVISION],
            "ssl": [settings.MHUBERT_ID, settings.MHUBERT_REVISION],
            "judge": llm.model_of("judge"), "convert": llm.model_of("convert")}})
    return rescore(results_dir)


def rescore(results_dir: Path) -> RunReport:
    """Scores and reports from the stored tables only (no audio, models or LLM): the derived columns of samples and
    items, per_atomic.csv, weak_areas.csv, rejected.csv and run_report.json."""
    results_dir = Path(results_dir)
    man = store.read_manifest(results_dir)
    checks = store.read_table(results_dir, "checks")
    samples, items = store.read_table(results_dir, "samples"), store.read_table(results_dir, "items")
    ecapa = {key: f["ecapa"] for key, f in store.read_features(results_dir).items()}
    by_sample, by_item = defaultdict(list), defaultdict(list)
    for r, e in zip(checks, score.expected_mets(checks, samples)):
        r["met_exp"] = e
        by_sample[(r["clip_id"], r["k"])].append(r)
    for s in samples:
        s.update(score.sample_scores(s, by_sample[(s["clip_id"], s["k"])]))
        by_item[s["clip_id"]].append(s)
    for item in items:
        item.update(score.item_report(item, by_item[item["clip_id"]], ecapa))
    store.write_table(results_dir, "samples", samples)
    store.write_table(results_dir, "items", items)
    head, pts = score.headline(checks, items, samples)
    write_csv(results_dir / "per_atomic.csv", score.per_atomic_table(checks))
    write_csv(results_dir / "weak_areas.csv", score.weak_areas(checks))
    rejected = [r for r in store.read_table(results_dir, "inputs") if r["rejected"]]
    write_csv(results_dir / "rejected.csv", rejected)
    report = RunReport(run_id=man["run_id"], mode=man["mode"], k=man["k"], profile=man["profile"],
                       status=man["status"], incomplete_reason=man["incomplete_reason"], ckpt_hash=man["ckpt_hash"],
                       pins=man["pins"], reference_hashes=man["reference_hashes"], device=man["device"],
                       n_items=len(items), n_samples=len(samples), rejected_count=len(rejected),
                       unjudged_samples=man["unjudged_samples"], points=pts, headline=head,
                       llm_usage=man["llm_usage"])
    (results_dir / "run_report.json").write_text(json.dumps(report.model_dump(), indent=1, sort_keys=True))
    return report


def compare(run_a: Path, run_b: Path, model_path: Path | None = None) -> dict:
    """Run B against run A on the items both scored: proxy_v1 round vs round and per-item relevance and CER.
    Written to <run_b>/results/compare_<run_a>/."""
    ra, rb = Path(run_a) / "results", Path(run_b) / "results"
    out = rb / f"compare_{Path(run_a).name}"
    out.mkdir(exist_ok=True)

    def side(results_dir):
        items = {i["clip_id"]: i for i in store.read_table(results_dir, "items")}
        rel = defaultdict(list)
        for s in store.read_table(results_dir, "samples"):
            if s["share_est"] is not None:
                rel[s["clip_id"]].append(s["share_est"])
        feats = defaultdict(lambda: {"dsp": [], "emb": []})
        for (cid, _), f in sorted(store.read_features(results_dir).items()):
            feats[cid]["dsp"].append(f["dsp"])
            feats[cid]["emb"].append(f["mhubert"])
        feats = {c: {"dsp": np.array(f["dsp"]), "emb": np.array(f["emb"]), "tags": items[c]["tags"]}
                 for c, f in feats.items()}
        return items, rel, feats, store.read_manifest(results_dir)

    ia, rel_a, fa, ma = side(ra)
    ib, rel_b, fb, mb = side(rb)
    rvr = naturalness.round_vs_round(fa, fb, proxy_model.load_model(model_path or settings.PROXY_MODEL))
    write_csv(out / "round_vs_round.csv",
              [{"level": "description", **r} for r in rvr["per_description"]] +
              [{"level": "tag", **r} for r in rvr["per_tag"]])
    rows = []
    for cid in sorted(set(ia) & set(ib)):
        a, b = (float(np.mean(x[cid])) if x.get(cid) else None for x in (rel_a, rel_b))
        rows.append({"clip_id": cid, "relevance_a": a, "relevance_b": b,
                     "relevance_diff": None if a is None or b is None else b - a,
                     "cer_a": ia[cid]["cer_mean"], "cer_b": ib[cid]["cer_mean"],
                     "cer_diff": None if ia[cid]["cer_mean"] is None or ib[cid]["cer_mean"] is None
                     else ib[cid]["cer_mean"] - ia[cid]["cer_mean"]})
    write_csv(out / "compare_items.csv", rows)
    warnings = [f"{m['run_id']} is incomplete: {m['incomplete_reason']}" for m in (ma, mb) if m["status"] != "complete"]
    summary = {"run_a": ma["run_id"], "run_b": mb["run_id"], "round_vs_round": rvr["overall"],
               "n_items": len(rows), "warnings": warnings}
    (out / "compare.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    return summary
