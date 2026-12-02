"""Convert descriptions to claims with one converter (main venv; GPU for the LLM converters).

    venv/bin/python -m conv.convert --config configs/parsers.json --converter c3 --input rows.jsonl --out claims_c3.jsonl

input: one row per description {id, language, description, text} (conv.inputs). output: one row per description
{id, claims_json, problems, seconds, tokens_in, tokens_out, attempts}; resumable (ids already in the output are
skipped). <out>.stats.json: model load time, time per description, peak GPU memory, retries, failures, OOM splits."""
import argparse
import json
import time
from pathlib import Path

from . import paths
from .common import append_jsonl, jsonl, load_cfg, log


def model_path(spec: dict) -> str:
    p = Path(spec["path"])
    return str(p if p.is_absolute() else paths.ROOT / p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--converter", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths.eval_env_defaults()
    cfg = load_cfg(a.config)
    spec = cfg["converters"][a.converter]
    rows, out = jsonl(a.input), Path(a.out)
    done = {r["id"] for r in jsonl(out)}
    todo = [r for r in rows if r["id"] not in done]
    log(f"converter {a.converter} ({spec['kind']}): {len(rows)} descriptions, {len(todo)} to do")
    stats_f = Path(str(out) + ".stats.json")
    prev = json.loads(stats_f.read_text()) if stats_f.exists() else {}
    if not todo:
        return 0
    t0 = time.time()
    if spec["kind"] in ("rules", "rules3"):
        if spec["kind"] == "rules":
            from .rules import parse
        else:                                                   # the rule parser v3 (generator_parser3/p3)
            import sys
            sys.path.insert(0, str(paths.REPO / "generator_parser3"))
            from p3.parser import parse
        from .schema import structure
        for r in todo:
            t1 = time.time()
            cj, problems = structure(r["description"], parse(r["description"]), r["text"], r["language"])
            append_jsonl(out, [{"id": r["id"], "claims_json": cj, "problems": problems,
                                "seconds": round(time.time() - t1, 4), "tokens_in": 0, "tokens_out": 0, "attempts": 1}])
        st = {"rows": len(todo), "load_s": 0.0, "peak_gb": 0.0, "retried": 0, "failed": 0, "oom_splits": 0}
    else:
        from .llm import LLM, convert
        llm = LLM(spec["kind"], model_path(spec), spec.get("dtype", "bfloat16"))
        st = convert(todo, llm, int(spec["batch_size"]), int(spec["max_new_tokens"]), done,
                     lambda row: append_jsonl(out, [row]))
        st["load_s"] = llm.load_s
    st["wall_s"] = round(time.time() - t0, 1)
    rows_out = jsonl(out)
    st["s_per_description"] = round(sum(r["seconds"] for r in rows_out) / max(len(rows_out), 1), 3)
    st["descriptions"] = len(rows_out)
    st["runs"] = prev.get("runs", 0) + 1
    stats_f.write_text(json.dumps(st, indent=1))
    log(f"converter {a.converter}: {st}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
