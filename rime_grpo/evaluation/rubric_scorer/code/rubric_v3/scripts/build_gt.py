"""Build the v3 rubric (truth facts), the resolved-truth overlay and planted items.

    python -m scripts.build_gt                      # uses configs.paths (BENCH_DATA_ROOT)
    python -m scripts.build_gt --timestamp 2026-01-01T00:00:00Z

Writes artifacts/rubrics_v3.jsonl (header + one line per clip), truth_overrides.jsonl,
planted_v3.jsonl. The overlay hash ignores timestamps, so rebuilding is deterministic."""
import argparse
import datetime
import json
from collections import Counter

from configs import paths
from configs import rubric_config as RC
from data import sources
from data.planted import plant_clip
from scoring import registry
from scoring.runner import overlay_hash
from scoring.truth import build_clip


def truth_diag(rubric_clips, overlay):
    facts = [f for c in rubric_clips for f in c["facts"]]
    d = {"rules": dict(sorted(Counter(r["rule_id"] for r in overlay).items())),
         "dropped": {p: sum(1 for f in facts if f["c"][p] == 0) for p in RC.TRUTH["policies"]},
         "halved": {p: sum(1 for f in facts if f["c"][p] == 0.5) for p in RC.TRUTH["policies"]},
         "n_facts": len(facts)}
    n_other = sum(1 for f in facts if f["kind"] == "other")
    d["other_rate"] = n_other / len(facts) if facts else 0.0
    d["top_notes"] = [n for n, _ in Counter(f["note"].strip().lower() for f in facts if f["kind"] == "other")
                      .most_common(RC.OTHER["top_notes"])]
    for k in ("skipped_hedged", "other_dropped_gate", "unmapped_ignored", "teacher_alternatives", "unverified"):
        d[k] = sum(c["log"][k] for c in rubric_clips)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=str(paths.CLIPS_FILE))
    ap.add_argument("--timestamp", default=None)
    a = ap.parse_args(argv)
    ts = a.timestamp or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    clips = sources.load_clips(a.clips)
    rub, overlay, planted = [], [], []
    for c in clips:
        rc, ov = build_clip(c, ts)
        rub.append(rc)
        overlay += ov
        planted += plant_clip(rc)
    paths.OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(paths.OVERLAY_FILE, "w", encoding="utf-8") as f:
        for r in overlay:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    header = {"rubric_version": RC.RUBRIC_VERSION, "config_hash": RC.config_hash(),
              "overlay_hash": overlay_hash(overlay), "registry_version": registry.version(),
              "api_schema_version": registry.api_schema_version(), "n_clips": len(rub),
              "truth_diag": truth_diag(rub, overlay)}
    with open(paths.RUBRIC_FILE, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_header": header}, ensure_ascii=False, sort_keys=True) + "\n")
        for r in rub:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with open(paths.PLANTED_FILE, "w", encoding="utf-8") as f:
        for p in planted:
            f.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"rubric v{RC.RUBRIC_VERSION} config_hash={header['config_hash']} overlay_hash={header['overlay_hash']}")
    print(f"clips={len(rub)} facts={header['truth_diag']['n_facts']} overlay_rows={len(overlay)} planted={len(planted)}")
    print(f"rules: {header['truth_diag']['rules']}")
    return header


if __name__ == "__main__":
    main()
