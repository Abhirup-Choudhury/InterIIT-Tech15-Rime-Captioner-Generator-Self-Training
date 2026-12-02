"""Prove that benchmarking_converter converts exactly like the run that built updated_dataset/dataset_22k.sqlite.
No API calls. Needs the original project next to this folder (new_conv/: converter_api/, updated_dataset/,
rime-captioner-bench/); run it from anywhere:

    python benchmarking_converter/tools/verify_same_as_dataset.py            # every DeepSeek clip of the dataset
    python benchmarking_converter/tools/verify_same_as_dataset.py --n 2000   # a sample (faster)

Checks
  1 files     prompt v7 (vs converter_api/prompts/v7 and the dataset's prompt snapshot), atoms_v3.json, the scorer
  2 frozen    prompt hash / api schema / pp / schema version / config.toml [model] == converter.FROZEN ==
              updated_dataset/config.toml [model]
  3 request   the exact request (model, messages, response_format JSON schema, provider pin, reasoning, seed, ...) for
              all 5 groups, built by this folder and by updated_dataset/pipeline: identical
  4 parse     every stored raw reply re-parsed + validated -> the stored group claims / rejected claims
  5 pp        the 5 groups merged + post-processed -> the stored claims_json and post-processor log
  6 runner    the whole runner (seeding, workers, finalize, DB, export) on 30 dataset clips with the API replaced by the
              stored replies -> the exported claims == claims_json
"""
from __future__ import annotations

import argparse
import asyncio
import filecmp
import json
import os
import random
import sqlite3
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))            # benchmarking_converter/
ROOT = os.path.dirname(HERE)                                                   # new_conv/
BENCH = os.path.join(ROOT, "rime-captioner-bench", "rime-captioner-bench")
DATASET = os.path.join(ROOT, "updated_dataset", "dataset_22k.sqlite")
sys.path.insert(0, HERE)

from converter import FROZEN  # noqa: E402
from converter.parse import parse  # noqa: E402
from converter.postprocess import POSTPROCESS_VERSION, postprocess  # noqa: E402
from converter.prompt import Prompts  # noqa: E402
from converter.schema import API_SCHEMA_VERSION, GROUPS, SCHEMA_VERSION, json_schema  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)


def same_dir(a: str, b: str, skip=("PROMPT_VERSION.txt",)) -> tuple[bool, str]:
    fa = sorted(f for f in os.listdir(a) if f not in skip)
    fb = sorted(f for f in os.listdir(b) if f not in skip)
    if fa != fb:
        return False, f"files differ: {fa} vs {fb}"
    bad = [f for f in fa if not filecmp.cmp(os.path.join(a, f), os.path.join(b, f), shallow=False)]
    return not bad, (f"different bytes: {bad}" if bad else f"{len(fa)} files byte-identical")


def step_files() -> None:
    print("1 files")
    p = os.path.join(HERE, "converter", "prompts", "v7")
    ok, d = same_dir(p, os.path.join(ROOT, "converter_api", "prompts", "v7"))
    check(ok, "prompt v7 == converter_api/prompts/v7", d)
    snap = os.path.join(ROOT, "updated_dataset", "prompt_snapshot", FROZEN["prompt_version"])
    if os.path.isdir(snap):
        ok, d = same_dir(p, snap)
        check(ok, "prompt v7 == updated_dataset/prompt_snapshot (what the dataset run sent)", d)
    for mine, orig in (("converter/schema/atoms_v3.json", "schema/atoms_v3.json"),
                       ("converter/calib/evaluate.py", "calib/evaluate.py")):
        check(filecmp.cmp(os.path.join(HERE, mine), os.path.join(BENCH, orig), shallow=False), f"{mine} == bench {orig}")


def step_frozen() -> None:
    print("2 frozen settings")
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib                                                 # type: ignore[no-redef]
    pv = Prompts("v7").pv
    check(pv == FROZEN["prompt_version"], "prompt hash", pv)
    check(API_SCHEMA_VERSION == FROZEN["api_schema"], "api schema", API_SCHEMA_VERSION)
    check(POSTPROCESS_VERSION == FROZEN["postprocess"], "post-processor", POSTPROCESS_VERSION)
    check(SCHEMA_VERSION == FROZEN["schema_version"], "schema version", SCHEMA_VERSION)
    mine = tomllib.load(open(os.path.join(HERE, "config.toml"), "rb"))
    orig = tomllib.load(open(os.path.join(ROOT, "updated_dataset", "config.toml"), "rb"))
    check(mine["model"] == orig["model"], "config.toml [model] == updated_dataset/config.toml [model]")
    for sec in ("limits", "timeouts", "retry", "breaker", "progress"):
        check(mine.get(sec) == orig.get(sec), f"config.toml [{sec}] == dataset run")
    m = mine["model"]
    for k in ("model", "provider_only", "provider_ignore", "allow_fallbacks", "reasoning_enabled", "temperature",
              "max_tokens", "seed", "cache_control"):
        check(m[k] == FROZEN[k], f"[model] {k} == FROZEN", repr(m[k]))
    if os.path.isfile(DATASET):
        c = sqlite3.connect(f"file:{DATASET}?mode=ro", uri=True)
        stamps = c.execute("SELECT prompt_version, api_schema, pp_version, model, COUNT(*) FROM status WHERE "
                           "status='done' GROUP BY 1,2,3,4 ORDER BY 5 DESC").fetchall()
        c.close()
        top = stamps[0]
        check(list(top[:4]) == [FROZEN["prompt_version"], FROZEN["api_schema"], FROZEN["postprocess"], FROZEN["model"]],
              "dataset_22k.sqlite stamps == FROZEN", f"{top[4]:,} clips {top[:4]}; others: {[tuple(s) for s in stamps[1:]]}")


REQ_SNIPPET = r"""
import json, sys
sys.path.insert(0, r"{ud}")
from pipeline.config import load_config
from pipeline.client import Flags, Prompts, request_kwargs
from converter_api.common.schema import GROUPS
cfg = load_config()
p = Prompts(cfg.prompt)
desc = json.load(sys.stdin)
out = {{g: request_kwargs(p.messages(g, desc, cfg.cache_control), g, cfg, Flags()) for g in GROUPS}}
out["_fallback"] = request_kwargs(p.messages(GROUPS[0], desc, cfg.cache_control), GROUPS[0], cfg, type("F", (), {{"json_schema_ok": False}})())
out["_correction"] = p.correction(p.messages(GROUPS[0], desc, False), "{{bad", "json: x")
print(json.dumps(out, sort_keys=True, ensure_ascii=False))
"""


def step_request() -> None:
    print("3 request (what is sent to OpenRouter)")
    from pipeline.client import Flags, request_kwargs
    from pipeline.config import load_config
    cfg = load_config()
    p = Prompts(cfg.prompt)
    desc = ("A woman in her thirties speaks Hindi at about 4.8 syllables a second, with a pause at 1.2-1.5 s. "
            "Median pitch about 210 Hz. Nothing else happens.\n")
    mine = {g: request_kwargs(p.messages(g, desc, cfg.cache_control), g, cfg, Flags()) for g in GROUPS}
    mine["_fallback"] = request_kwargs(p.messages(GROUPS[0], desc, cfg.cache_control), GROUPS[0], cfg,
                                       type("F", (), {"json_schema_ok": False})())
    mine["_correction"] = p.correction(p.messages(GROUPS[0], desc, False), "{bad", "json: x")
    code = REQ_SNIPPET.format(ud=os.path.join(ROOT, "updated_dataset"))
    r = subprocess.run([sys.executable, "-c", code], input=json.dumps(desc), capture_output=True, text=True,
                       encoding="utf-8", cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    if r.returncode:
        check(False, "dataset runner request", r.stderr[-500:])
        return
    orig = json.loads(r.stdout)
    mine = json.loads(json.dumps(mine, sort_keys=True, ensure_ascii=False))
    for g in GROUPS + ["_fallback", "_correction"]:
        check(mine[g] == orig[g], f"request {g} identical",
              f"{len(json.dumps(mine[g])):,} chars" if mine[g] == orig[g] else "differs")
    # and the JSON schema against converter_api's own builder
    sys.path.insert(0, ROOT)
    import converter_api  # noqa: F401
    from converter_api.common.schema import json_schema as orig_schema
    check(all(json_schema(g) == orig_schema(g) for g in GROUPS), "response_format schema == converter_api (5 groups)")


def step_replay(n: int | None, seed: int = 0) -> None:
    print("4 + 5 parse / validate / post-process every stored reply")
    if not os.path.isfile(DATASET):
        check(False, "dataset_22k.sqlite present", DATASET)
        return
    c = sqlite3.connect(f"file:{DATASET}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    ids = [r[0] for r in c.execute("SELECT clip_id FROM status WHERE status='done' AND model=? ORDER BY seq",
                                   (FROZEN["model"],))]
    if n and n < len(ids):
        ids = sorted(random.Random(seed).sample(ids, n))
    n_groups = bad_parse = bad_clip = bad_log = 0
    examples: list[str] = []
    for i, cid in enumerate(ids, 1):
        st = c.execute("SELECT description, claims_json, pp_log FROM status WHERE clip_id=?", (cid,)).fetchone()
        groups = {r["grp"]: r for r in c.execute("SELECT grp, claims, invalid, raw FROM groups WHERE clip_id=?", (cid,))}
        merged = []
        for g in GROUPS:
            row = groups[g]
            claims, inv, err = parse(row["raw"], g)
            n_groups += 1
            if err or claims != json.loads(row["claims"]) or inv != json.loads(row["invalid"] or "[]"):
                bad_parse += 1
                if len(examples) < 5:
                    examples.append(f"{cid} {g}: parse differs ({err})")
            merged += [dict(x, _group=g) for x in json.loads(row["claims"])]
        kept, log = postprocess(merged, st["description"])
        clean = [{k: v for k, v in x.items() if k != "_group"} for x in kept]
        obj = {"schema_version": SCHEMA_VERSION, "clip_id": cid, "claims": clean}
        if obj != json.loads(st["claims_json"]):
            bad_clip += 1
            if len(examples) < 5:
                examples.append(f"{cid}: claims_json differs")
        if log != json.loads(st["pp_log"] or "[]"):
            bad_log += 1
        if i % 2000 == 0:
            print(f"    {i:,}/{len(ids):,}", end="\r", file=sys.stderr)
    c.close()
    print(file=sys.stderr)
    check(bad_parse == 0, f"{n_groups:,} stored replies re-parsed -> stored group claims", f"{bad_parse} differ")
    check(bad_clip == 0, f"{len(ids):,} clips merged + post-processed -> stored claims_json", f"{bad_clip} differ")
    check(bad_log == 0, f"{len(ids):,} post-processor logs == stored pp_log", f"{bad_log} differ")
    for e in examples:
        print("     ", e)


def step_runner(n: int = 30) -> None:
    print(f"6 the runner end to end on {n} dataset clips (API replaced by the stored replies)")
    from pipeline import runner
    from pipeline.config import load_config
    c = sqlite3.connect(f"file:{DATASET}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    rows = c.execute("SELECT clip_id, description, claims_json FROM status WHERE status='done' AND model=? "
                     "ORDER BY seq LIMIT ?", (FROZEN["model"], n)).fetchall()
    replies = {}
    for r in rows:
        for g in c.execute("SELECT grp, raw FROM groups WHERE clip_id=?", (r["clip_id"],)):
            replies[(r["description"].strip(), g["grp"])] = g["raw"]
    c.close()
    calls = {"n": 0}

    async def fake_complete(client, messages, group, cfg, flags, attempt):
        calls["n"] += 1
        desc = messages[1]["content"][len("Description:\n"):]
        assert messages[0]["content"] == Prompts("v7").system[group]
        return replies[(desc, group)], {"cost_usd": 0.0, "prompt_tokens": 0, "cached_tokens": 0, "attempt": attempt,
                                        "model": cfg.model, "finish_reason": "stop", "total_s": 0.0}

    class _Client:
        async def close(self):
            pass

    runner.complete = fake_complete
    runner.get_api_key = lambda k: "offline"
    runner.credits_snapshot = lambda key: {}
    runner.make_client = lambda key, cfg: _Client()
    with tempfile.TemporaryDirectory() as tmp:
        pred = os.path.join(tmp, "replay.jsonl")
        with open(pred, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({"clip_id": r["clip_id"], "model": "dataset_replay",
                                     "description": r["description"]}, ensure_ascii=False) + "\n")
        cfg = load_config(None, {"input": pred, "out_dir": tmp, "logs_dir": tmp, "max_words": 0,
                                 "progress_line_s": 3600.0})
        code = asyncio.run(runner._main(cfg))
        out = [json.loads(l) for l in open(cfg.export, encoding="utf-8")]
        import logging
        for h in list(logging.getLogger("run_convert").handlers):
            h.close()
            logging.getLogger("run_convert").removeHandler(h)
    check(code == 0, "runner exit code 0", str(code))
    check(calls["n"] == 5 * len(rows), "5 calls per clip", f"{calls['n']} calls")
    want = {r["clip_id"]: json.loads(r["claims_json"])["claims"] for r in rows}
    got = {o["clip_id"]: o["claims"] for o in out}
    check(got == want, f"exported claims of {len(got)} clips == dataset claims_json")
    check(all(o["converter"] == {"prompt_version": FROZEN["prompt_version"], "api_schema": FROZEN["api_schema"],
                                 "postprocess": FROZEN["postprocess"], "model": FROZEN["model"]} for o in out),
          "export stamps == FROZEN")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, help="replay a random sample of N clips instead of all")
    a = ap.parse_args()
    step_files()
    step_frozen()
    step_request()
    step_replay(a.n)
    step_runner()
    print("\nALL CHECKS PASSED: this folder converts exactly like the dataset run" if not FAILS
          else f"\n{len(FAILS)} CHECKS FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
