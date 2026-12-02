"""Description -> claims JSON, exactly as the golden pipeline converts (describe_clip.convert), with a local model.

    rows = convert_items(model, items, max_new_tokens=3000, batch=4)

items: dicts with clip_id, k, description, language, gender, transcript, duration_s. The model needs only
chat_batch(system, users, max_new_tokens, batch) (zs_common.Qwen3 or a mock). Per item: the golden CONVERT_SYSTEM +
build_convert_user, then parse_json, describe_clip.to_structured, dump and validate_structured. Used by zs_run.py
(MOSS descriptions + the golden controls) and zs_convbench.py (golden descriptions, to pick the converter).

Round 29:
  retry      a reply that is not JSON, or that has fewer than MIN_CLAIMS claims, is converted again on its own
             (batch 1, no padding) and the reply with more claims is kept (Qwen3-14B-FP8 returned 0-2 claims for a
             few ordinary descriptions; two of them hit official runs). Rows record retried / n_claims_first.
  code       optional item keys code_claims (raw convert format with a verbatim "quote") + code_ids: the converter's
             claims with those ids are dropped and the code's are added, then the golden to_structured checks every
             quote against the description (zs_run: the sentences zs_measured wrote). A code claim whose quote is not
             in the description is left out (code_claims_used counts the rest).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zs_common as Z                      # noqa: E402
from zs_common import dc                   # noqa: E402

MIN_CLAIMS = 5


def _model_claims(raw) -> list:
    return [c for c in raw["claims"] if isinstance(c, dict)] if isinstance(raw, dict) and isinstance(raw.get("claims"), list) else []


def _aid(c: dict) -> str:
    return str(c.get("id") or c.get("atomic_id") or "").strip().lower().replace(" ", "_").replace("-", "_")


def merge_code_claims(raw, desc: str, code_claims, code_ids):
    """The converter's claims minus those with code_ids, plus the code claims whose quote is in the description."""
    ids = set(code_ids or ())
    use = [c for c in (code_claims or []) if dc._exact_span(str(c.get("quote") or ""), desc)]
    if not ids and not use:
        return raw, 0
    kept = [c for c in _model_claims(raw) if _aid(c) not in ids]
    return {"claims": kept + use}, len(use)


def convert_items(model, items: list[dict], max_new_tokens: int = 3000, batch: int = 4) -> list[dict]:
    users = [dc.build_convert_user(it["description"], it["language"] or "unknown", it["transcript"] or "", it["gender"])
             for it in items]
    replies = model.chat_batch(dc.CONVERT_SYSTEM, users, max_new_tokens, batch)
    raws = [Z.parse_json(r) for r in replies]
    first = [len(_model_claims(r)) if r is not None else -1 for r in raws]
    bad = [i for i, n in enumerate(first) if n < MIN_CLAIMS]
    if bad:                                     # near-empty or not JSON: once more, alone (batch 1, no padding)
        again = model.chat_batch(dc.CONVERT_SYSTEM, [users[i] for i in bad], max_new_tokens, 1)
        for i, rep2 in zip(bad, again):
            raw2 = Z.parse_json(rep2)
            n2 = len(_model_claims(raw2)) if raw2 is not None else -1
            if n2 > first[i]:
                replies[i], raws[i] = rep2, raw2
    rows = []
    for j, (it, reply) in enumerate(zip(items, replies)):
        cid, desc, tx = it["clip_id"], it["description"], it["transcript"] or ""
        lang, gender = it["language"] or "unknown", it["gender"]
        raw = raws[j]
        parse_ok = raw is not None
        raw, n_code = merge_code_claims(raw, desc, it.get("code_claims"), it.get("code_ids"))
        try:
            if raw is None:
                structured = {"clip_id": cid, **dc.dump(dc.Description(description=desc, transcript=tx or None, claims=[]))}
                problems = ["convert reply is not a JSON object"]
            else:
                d, problems = dc.to_structured(desc, raw, tx, language=lang, gender=gender)
                structured = {"clip_id": cid, **dc.dump(d)}
            errors, warnings = dc.validate_structured(structured, tx, it["duration_s"])
        except Exception as e:
            structured = {"clip_id": cid, **dc.dump(dc.Description(description=desc or "-", transcript=tx or None, claims=[]))}
            problems, errors, warnings = [f"to_structured failed: {type(e).__name__}: {str(e)[:200]}"], ["to_structured failed"], []
        if not parse_ok and "convert reply is not a JSON object" not in problems:
            problems = ["convert reply is not a JSON object"] + list(problems)
        rows.append({"clip_id": cid, "k": it["k"], "language": lang, "parse_ok": parse_ok, "reply": reply,
                     "n_claims": len(dc.flat_claims(structured)), "structured": structured, "problems": problems,
                     "errors": errors, "warnings": warnings, "retried": j in bad,
                     "n_claims_first": first[j] if j in bad else None, "code_claims_used": n_code,
                     "gender_read_back": bool(it.get("gender_read_back"))})
    return rows
