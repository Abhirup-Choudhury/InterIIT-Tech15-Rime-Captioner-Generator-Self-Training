"""Prediction files (one JSON line per clip and model).

v3 line (preferred):
  {"model": "m", "clip_id": "c", "description": "plain text", "claims": [ {flat claim}, ... ],
   "status": "ok" | "failed" | "oom"}
  - zero-shot captioners write only `description`; claims come from the converter.
  - a captioner that writes JSON natively puts schema claims in `claims`; only schema-valid
    claims are accepted and the invalid rate is reported per model.
Old line (shim, still loads):
  {"model": "m", "clip_id": "c", "predictions": [{"item_type": "...", "atomics": [{"label": "...",
   "start": 1.0, "end": 2.0, "hedged": false}]}]}
"""
import json
from collections import defaultdict
from pathlib import Path

from configs import rubric_config as RC
from scoring import claims as CL

FAILED = ("failed", "oom", "error", "not_run")


def _old_to_claims(rec, dropped):
    out = []
    for item in rec.get("predictions") or rec.get("items") or []:
        for a in item.get("atomics", []):
            label = a.get("label") or a.get("atom")
            m = RC.OLD_LABEL_MAP.get(label)
            if m is None:
                dropped.append({"clip_id": rec.get("clip_id"), "reason": "unknown old label", "label": label})
                continue
            c = dict(m)
            for k in ("start", "end", "number", "count", "hedged", "note"):
                if a.get(k) is not None:
                    c[k] = a[k]
            c["evidence"] = a.get("evidence") or a.get("quote") or label
            out.append(c)
    return out


def parse_line(rec):
    """-> dict(model, clip_id, status, description, claims|None, invalid, dropped, format)."""
    dropped, invalid = [], 0
    fmt = "v3"
    claims = None
    if "predictions" in rec or "items" in rec:
        fmt = "old"
        raw = _old_to_claims(rec, dropped)
    else:
        raw = rec.get("claims")
    if raw is not None:
        claims = []
        for c in raw:
            err = CL.check_claim(c)
            if err:
                invalid += 1
                dropped.append({"clip_id": rec.get("clip_id"), "reason": err, "claim": c})
            else:
                claims.append(CL.clean(c))
    status = rec.get("status", "ok")
    return {"model": rec.get("model"), "clip_id": rec.get("clip_id"), "status": status,
            "description": rec.get("description", ""), "claims": claims, "invalid": invalid,
            "n_raw": len(raw) if raw is not None else 0, "dropped": dropped, "format": fmt}


def load_predictions(path):
    """Returns {model: {clip_id: parsed}} and a list of every dropped claim."""
    preds = defaultdict(dict)
    dropped = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            p = parse_line(json.loads(line))
            if not p["model"] or not p["clip_id"]:
                raise ValueError(f"{path}:{n} needs model and clip_id")
            preds[p["model"]][p["clip_id"]] = p
            dropped += p["dropped"]
    return dict(preds), dropped


def load_dir(d):
    allp, alld = {}, []
    for p in sorted(Path(d).glob("*.jsonl")):
        preds, dropped = load_predictions(p)
        for m, v in preds.items():
            allp.setdefault(m, {}).update(v)
        alld += dropped
    return allp, alld


def model_failed(per_clip):
    return all(p["status"] in FAILED for p in per_clip.values()) if per_clip else True
