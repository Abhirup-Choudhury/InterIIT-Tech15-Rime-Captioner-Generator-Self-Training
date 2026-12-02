"""Fact-level export for the weakness table (round-2 plan A3): one row per scored truth fact, plus one row per
candidate claim, for ONE model, under one policy.

    python -m scripts.export_facts --model c1 [--preds DIR] [--policy default] [--out FILE]

Uses the same rubric, overlay, planted items, judge and score_clip as scripts.score_all (no second scoring scheme).
Fact rows (kind = "fact"):
  clip_id, fact_id, type, family, atom, values, numbers, start, end, polarity, level, origin, rule_id, unverified,
  c (truth confidence under the policy), m (max credit: 1, or OTHER cap for <type>:other), h (credit awarded),
  verdict (stated/near/unplaced/missed/hedged/mistimed/contradicted, or the other-judge relation),
  u_f (effective weight of this fact = u_t * c / n_family), D (clip denominator),
  loss_points = u_f * (m - h) / D * 10   (points of the 0-10 clip score this fact cost), matched_claim.
Claim rows (kind = "claim"): clip_id, claim index, atom, value, polarity, hedged, status:
  matched (gave positive credit) | contradicted (matched a fact as contradicted) | unmatched (not verified false;
  never counted as false here). Penalties of the clip are listed in the clip row (kind = "clip").
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from configs import paths
from configs import rubric_config as RC
from data import sources
from scoring import pred_format as PF
from scoring import router as RT
from scoring import rubric as RB
from scoring.judge import CachedJudge
from scoring.runner import RubricMismatch, clip_context, load_jsonl, load_rubric, overlay_hash
from scoring.truth import facts_for_policy


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--preds", default=str(paths.PREDS_DIR))
    ap.add_argument("--policy", default=RC.TRUTH["default_policy"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    header, rubric = load_rubric()
    if header.get("overlay_hash") != overlay_hash(load_jsonl(paths.OVERLAY_FILE)):
        raise RubricMismatch("truth_overrides.jsonl does not match the rubric header: re-run build_gt")
    clips = {c["clip_id"]: c for c in sources.load_clips()}
    planted = defaultdict(list)
    for p in load_jsonl(paths.PLANTED_FILE):
        planted[p["clip_id"]].append(p)
    preds, dropped = PF.load_dir(a.preds)
    per = preds.get(a.model)
    if not per:
        raise SystemExit(f"model {a.model!r} not in {a.preds} (models: {sorted(preds)})")
    missing = [p.get("claims") is None for p in per.values()]
    if any(missing):
        raise SystemExit(f"{sum(missing)} prediction lines have no claims: convert them first (benchmarking_converter)")
    judge, calibration = CachedJudge(), RT.load_calibration()
    out = Path(a.out or (paths.RESULTS_DIR / f"fact_results_{a.model}_{a.policy}.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    stamps = {"rubric_version": RC.RUBRIC_VERSION, "config_hash": RC.config_hash(),
              "overlay_hash": header["overlay_hash"], "judge_backend": judge.name, "policy": a.policy, "model": a.model}
    n_f = n_c = n_clip = 0
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_header": stamps}, ensure_ascii=False) + "\n")
        for cid in sorted(rubric):
            p = per.get(cid)
            if p is None or p["status"] in PF.FAILED:
                continue
            claims = p["claims"]
            r = RB.score_clip(rubric[cid], claims, judge, policy=a.policy, ctx=clip_context(clips.get(cid, {})),
                              planted=planted.get(cid), calibration=calibration, description=p["description"])
            D = r["denominator"]
            fam_n = {(f["type"], f["family"]): f["n"] for f in r["families"]}
            n_fam_of_type = defaultdict(int)
            for f in r["families"]:
                n_fam_of_type[f["type"]] += 1
            claim_status = {}
            for f in facts_for_policy(rubric[cid]["facts"], a.policy):
                res = r["facts"].get(f["fact_id"])
                if res is None:                     # c = 0 under this policy, or feature absence not spoken about
                    continue
                key = (f["type"], f["family"])
                if key not in fam_n:
                    continue
                is_other = f["kind"] == "other"
                m = RC.OTHER["cap"] if is_other else 1.0
                u_t = RC.TYPE_WEIGHTS[f["type"]] / n_fam_of_type[f["type"]]
                u_f = u_t * f["cw"] / fam_n[key]
                h = res["credit"]
                loss = u_f * (m - h) / D * 10.0 if D else None
                ci = res.get("claim")
                if ci is not None:
                    st = "contradicted" if res["label"] == "contradicted" else ("matched" if h > 0 else None)
                    if st and claim_status.get(ci) != "matched":
                        claim_status[ci] = st
                row = {"kind": "fact", "clip_id": cid, "fact_id": f["fact_id"], "type": f["type"],
                       "family": f["family"], "atom": f["atom"], "values": f["values"], "numbers": f["numbers"],
                       "start": f["start"], "end": f["end"], "polarity": f["polarity"], "level": f["level"],
                       "fact_kind": f["kind"], "origin": f["origin"], "rule_id": f["rule_id"],
                       "unverified": f["unverified"], "c": f["cw"], "m": m, "h": h, "verdict": res["label"],
                       "u_f": round(u_f, 6), "D": round(D, 6), "loss_points": None if loss is None else round(loss, 6),
                       "matched_claim": None if ci is None else {k: claims[ci].get(k) for k in
                                                                 ("atom", "value", "number", "start", "end",
                                                                  "polarity", "hedged", "evidence")}}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_f += 1
            for i, c in enumerate(claims):
                fh.write(json.dumps({"kind": "claim", "clip_id": cid, "claim": i, "atom": c.get("atom"),
                                     "value": c.get("value"), "number": c.get("number"), "start": c.get("start"),
                                     "end": c.get("end"), "polarity": c.get("polarity", "present"),
                                     "hedged": bool(c.get("hedged")),
                                     "status": claim_status.get(i, "unmatched"),
                                     "evidence": c.get("evidence")}, ensure_ascii=False) + "\n")
                n_c += 1
            fh.write(json.dumps({"kind": "clip", "clip_id": cid, "score": r["score"], "raw": r["raw"],
                                 "numerator": r["numerator"], "denominator": D, "per_type": r["per_type"],
                                 "penalties": r["penalties"], "false_other": r["false_other"],
                                 "n_claims": len(claims)}, ensure_ascii=False) + "\n")
            n_clip += 1
    print(json.dumps({"out": str(out), "clips": n_clip, "fact_rows": n_f, "claim_rows": n_c,
                      "dropped_claims": len(dropped), **stamps}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
