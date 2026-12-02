"""Scoring orchestration: rubric file + predictions -> results dict (used by scripts.score_all)."""
import hashlib
import json
from collections import Counter, defaultdict

from configs import judge_config as JC
from configs import paths
from configs import rubric_config as RC
from data import sources
from scoring import pred_format as PF
from scoring import registry
from scoring import router as RT
from scoring import rubric as RB
from scoring import stats as ST
from scoring.converter import Converter, ConverterUnavailable

CONTROLS = ["control:empty", "control:generic", "control:golden", "control:golden_converted"]


class RubricMismatch(RuntimeError):
    pass


def overlay_hash(rows):
    """Hash of overlay content without timestamps (timestamps must not change scores)."""
    blob = json.dumps([{k: v for k, v in r.items() if k != "timestamp"} for r in rows],
                      sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def load_rubric(path=None):
    path = path or paths.RUBRIC_FILE
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(x) for x in f if x.strip()]
    header, clips = lines[0]["_header"], lines[1:]
    if header["config_hash"] != RC.config_hash():
        raise RubricMismatch(f"rubric built with config {header['config_hash']} but current config is "
                             f"{RC.config_hash()}: re-run `python -m scripts.build_gt`")
    return header, {c["clip_id"]: c for c in clips}


def load_jsonl(path):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


def clip_context(clip):
    ctx = {"transcript": clip.get("transcript"), "metadata": clip.get("metadata") or {}}
    meas = clip.get("measurements") or {}
    for s in RC.TRUTH["dsp_source_order"]:
        if meas.get(s, {}).get("speech_segments"):
            ctx["speech_segments"] = meas[s]["speech_segments"]
            break
    wp = sources.wav_path(clip)
    if wp is not None:
        from dsp.audio import read_wav
        from dsp.measure import silent_regions
        x, sr = read_wav(wp)
        ctx["wav"] = (x, sr)
        ctx["silent_regions"] = silent_regions(x, sr)
    return ctx


def _model_claims(name, rubric, clips_by_id, preds, converter, conv_state):
    """{clip_id: (claims, description, invalid, n_raw)} or a 'not run' reason string."""
    out = {}
    if name == "control:empty":
        return {cid: ([], "", 0, 0) for cid in rubric}
    if name == "control:generic":
        text = RC.CONTROLS["generic"]["text"]
        try:
            claims, st = converter.convert(text)
        except ConverterUnavailable:
            claims, st = [], {"invalid": 0, "n_raw": 0}
        return {cid: (claims, text, st["invalid"], st["n_raw"]) for cid in rubric}
    if name == "control:golden":
        return {cid: (RB.golden_claims(rubric[cid]), "", 0, 0) for cid in rubric}
    if name == "control:golden_converted":
        for cid in rubric:
            clip = clips_by_id.get(cid, {})
            desc = (clip.get("teacher") or {}).get("description")
            if not desc:
                return "not run: no teacher description"
            try:
                claims, st = converter.convert(desc, clip.get("transcript") or "")
            except ConverterUnavailable as e:
                conv_state["unavailable"] = str(e)
                return f"not run: converter unavailable ({e})"
            out[cid] = (claims, desc, st["invalid"], st["n_raw"])
        return out
    per = preds.get(name, {})
    if PF.model_failed(per):
        return "not run: model failed / no outputs"
    for cid in rubric:
        p = per.get(cid)
        if p is None or p["status"] in PF.FAILED:
            continue
        if p["claims"] is None:
            try:
                claims, st = converter.convert(p["description"], clips_by_id.get(cid, {}).get("transcript") or "")
            except ConverterUnavailable as e:
                conv_state["unavailable"] = str(e)
                return f"not run: converter unavailable ({e})"
            out[cid] = (claims, p["description"], st["invalid"], st["n_raw"])
        else:
            out[cid] = (p["claims"], p["description"], p["invalid"], p["n_raw"])
    return out


def run(preds_dir=None, rubric_path=None, judge=None, converter=None, policies=None, tagger=None):
    from scoring.judge import CachedJudge
    header, rubric = load_rubric(rubric_path)
    if header.get("overlay_hash") != overlay_hash(load_jsonl(paths.OVERLAY_FILE)):
        raise RubricMismatch("truth_overrides.jsonl does not match the rubric header: re-run build_gt")
    clips = {c["clip_id"]: c for c in sources.load_clips()}
    planted = defaultdict(list)
    for p in load_jsonl(paths.PLANTED_FILE):
        planted[p["clip_id"]].append(p)
    calibration = RT.load_calibration()
    judge = judge or CachedJudge()
    converter = converter or Converter()
    policies = policies or RC.TRUTH["policies"]
    preds, dropped = PF.load_dir(preds_dir or paths.PREDS_DIR)
    ctxs = {cid: clip_context(clips[cid]) if cid in clips else {} for cid in rubric}

    names = CONTROLS + sorted(preds)
    conv_state = {}
    results = {"stamps": {"rubric_version": RC.RUBRIC_VERSION, "config_hash": RC.config_hash(),
                          "overlay_hash": header["overlay_hash"], "registry_version": registry.version(),
                          "api_schema_version": registry.api_schema_version(), "judge_backend": judge.name,
                          "judge_prompt": JC.JUDGE["prompt_version"],
                          "converter_backend": converter.backend, "converter_prompt": converter.prompt_version,
                          "calibration_hash": hashlib.sha256(json.dumps(calibration, sort_keys=True)
                                                             .encode("utf-8")).hexdigest()[:12]},
               "models": {}, "dropped_claims": len(dropped), "truth": header.get("truth_diag", {})}
    for name in names:
        mc = _model_claims(name, rubric, clips, preds, converter, conv_state)
        if isinstance(mc, str):
            results["models"][name] = {"status": mc}
            continue
        res = {"status": "ok", "policies": {}}
        for pol in policies:
            for strict in ([False, True] if pol == RC.TRUTH["default_policy"] else [False]):
                per_clip = []
                for cid in sorted(mc):
                    claims, desc, inv, nraw = mc[cid]
                    r = RB.score_clip(rubric[cid], claims, judge, policy=pol, strict=strict, ctx=ctxs[cid],
                                      planted=planted.get(cid), calibration=calibration, tagger=tagger,
                                      description=desc)
                    r["invalid"], r["n_raw"] = inv, nraw
                    per_clip.append(r)
                res["policies"][pol + ("_strict" if strict else "")] = summarize(per_clip)
        results["models"][name] = res
    results["converter_unavailable"] = conv_state.get("unavailable")
    results["comparisons"] = compare(results)
    return results


def summarize(per_clip):
    scored = [r for r in per_clip if r["score"] is not None]
    mean, lo, hi = ST.bootstrap_ci([r["score"] for r in scored])
    per_type = defaultdict(list)
    for r in scored:
        for t, v in r["per_type"].items():
            per_type[t].append(v)
    types = {}
    for t in RC.TYPE_WEIGHTS:
        v = per_type.get(t, [])
        types[t] = {"n_clips": len(v),
                    "score": (10.0 * sum(v) / len(v)) if len(v) >= RC.MIN_CLIPS_PER_TYPE else None,
                    "note": "" if len(v) >= RC.MIN_CLIPS_PER_TYPE else "not exercised"}
    D = Counter()
    for r in per_clip:
        for k, v in r["diag"].items():
            D[k] += v
        for k, v in r["false_other"].items():
            D["fo_" + k] += v
        D["invalid"] += r["invalid"]
        D["n_raw"] += r["n_raw"]
    unsupported = D["fo_confirmed_false"] + D["fo_unverified"] + D["fo_inconclusive"] + D["fo_checked_true"]
    diag = {
        "invalid_claim_rate": D["invalid"] / D["n_raw"] if D["n_raw"] else 0.0,
        "other_rate": D["n_other_claims"] / D["n_claims"] if D["n_claims"] else 0.0,
        "confirmed_false_other": D["fo_confirmed_false"],
        "unverified_rate": D["fo_unverified"] / unsupported if unsupported else 0.0,
        "unplaced_rate": D["n_unplaced"] / D["n_matched"] if D["n_matched"] else 0.0,
        "hedged_rate": D["n_hedged"] / D["n_claims"] if D["n_claims"] else 0.0,
        "ignored_unmapped": D["ignored_unmapped"],
        "penalties": dict(Counter(p["reason"] for r in per_clip for p in r["penalties"])),
    }
    return {"score": mean, "ci": [lo, hi], "n_clips": len(scored), "per_type": types, "diag": diag,
            "clips": {r["clip_id"]: {"score": r["score"], "raw": r["raw"], "per_type": r["per_type"],
                                     "penalties": r["penalties"], "facts": r["facts"],
                                     "false_other_log": r["false_other_log"]} for r in per_clip}}


def compare(results):
    real = [m for m, r in results["models"].items() if r.get("status") == "ok" and not m.startswith("control:")]
    out = {"rankings": {}, "rank_changes": [], "wilcoxon_holm": {}}
    for pol in RC.TRUTH["policies"] + [RC.TRUTH["default_policy"] + "_strict"]:
        scores = {m: results["models"][m]["policies"].get(pol, {}).get("score") for m in real}
        out["rankings"][pol] = sorted([m for m in real if scores[m] is not None], key=lambda m: (-scores[m], m))
    base = out["rankings"].get(RC.TRUTH["default_policy"], [])
    for pol, order in out["rankings"].items():
        if order != base:
            out["rank_changes"].append({"policy": pol, "order": order, "default_order": base,
                                        "kendall_tau": ST.kendall_tau(base, order)})
    pol = RC.TRUTH["default_policy"]
    pv = {}
    for i, a in enumerate(real):
        for b in real[i + 1:]:
            ca = results["models"][a]["policies"][pol]["clips"]
            cb = results["models"][b]["policies"][pol]["clips"]
            common = sorted(k for k in ca if k in cb and ca[k]["score"] is not None and cb[k]["score"] is not None)
            if common:
                pv[f"{a} vs {b}"] = ST.wilcoxon([ca[k]["score"] for k in common], [cb[k]["score"] for k in common])
    out["wilcoxon_holm"] = {k: {"p": pv[k], "p_holm": v[0], "significant": v[1]} for k, v in ST.holm(pv).items()}
    return out
