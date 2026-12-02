"""The generator SYSTEM = Parler (unchanged or fine-tuned) -> DSP render driven by the chosen converter's claims.

  claims_for   claims for any descriptions with the chosen converter, cached per converter in claims/claims_<c>.jsonl
               (conv.convert in its own process; only descriptions not in the cache are converted)
  generate     Parler samples on a benchmark set (generator_benchmark/run_benchmark.py; --stage generate, or both to
               also score the raw samples), FT_MODEL_DIR for a fine-tuned model
  render_eval  the samples rendered with the claims (conv.dsp_io.render_dir) into runs/<name>/<tag>/, then scored by
               generator_eval (conv.dsp_io.evaluate_dir), profile as configured
  summary      one probe row (dpo.probe.summarize + distinct voices), against a base folder for the naturalness proxy"""
import json
import os
import subprocess
from pathlib import Path

from . import paths
from conv.common import jsonl, log, write_jsonl


def converter_tag(converter: str, claims_cfg: Path) -> str:
    """converter name + a hash of its settings (and, for the rule converter, of its source code): a changed model,
    prompt setting or parser never reuses claims cached by another version."""
    import hashlib
    spec = json.loads(Path(claims_cfg).read_text())["converters"][converter]
    blob = json.dumps(spec, sort_keys=True)
    if spec["kind"] == "rules":
        blob += (paths.CLAIMS / "conv" / "rules.py").read_text()
    if spec["kind"] == "rules3":                              # generator_parser3: every source file of the parser
        for f in sorted((paths.CLAIMS.parent / "generator_parser3" / "p3").glob("*.py")):
            if f.name in ("parser.py", "text.py", "timeline.py", "lists.py"):
                blob += f.read_text()
    from vendors import describe_clip as dc
    if spec["kind"] not in ("rules", "rules3"):
        blob += dc.CONVERT_SYSTEM + dc.CONVERT_USER
    return f"{converter}_{hashlib.sha256(blob.encode()).hexdigest()[:10]}"


def claims_for(rows: list[dict], converter: str, claims_cfg: Path, log_name: str) -> dict:
    """{id: claims_json} for every row, converting only the rows not cached yet."""
    cache = paths.CLAIMS_CACHE / f"claims_{converter_tag(converter, claims_cfg)}.jsonl"
    have = {r["id"] for r in jsonl(cache)}
    todo = [r for r in rows if r["id"] not in have]
    if todo:
        inp = paths.CLAIMS_CACHE / f"todo_{converter}.jsonl"
        write_jsonl(inp, todo)
        paths.LOGS.mkdir(exist_ok=True)
        log(f"claims: converting {len(todo)} descriptions with {converter} ({len(rows) - len(todo)} cached)")
        with open(paths.LOGS / log_name, "a", encoding="utf-8") as fh:
            rc = subprocess.run([str(paths.MAIN_PY), "-m", "conv.convert", "--config", str(claims_cfg), "--converter",
                                 converter, "--input", str(inp), "--out", str(cache)], cwd=str(paths.CLAIMS),
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise SystemExit(f"conversion with {converter} failed; see {paths.LOGS / log_name}")
    got = {r["id"]: r["claims_json"] for r in jsonl(cache)}
    missing = [r["id"] for r in rows if r["id"] not in got]
    if missing:
        raise SystemExit(f"{len(missing)} descriptions have no claims after conversion (e.g. {missing[:3]})")
    return {r["id"]: got[r["id"]] for r in rows}


def atomics(rows: list[dict], claims: dict, ground: bool) -> tuple[dict, dict]:
    """({id: atomics for the renderer}, grounding counts)."""
    from conv.dsp_io import atomics_for_render
    out, removed = {}, 0
    for r in rows:
        out[r["id"]], rm = atomics_for_render(claims[r["id"]], r["description"], ground)
        removed += rm
    return out, {"descriptions": len(rows), "removed_by_grounding": removed}


def generate(run_name: str, set_name: str, n, k: int, profile: str, model_dir: Path | None, stage: str,
             log_name: str, voices: bool = False) -> Path:
    """Parler samples -> generator_benchmark/runs/<run_name>/<model>/; resumable (the benchmark skips finished
    samples and finished evaluations)."""
    model = "indic-parler-tts" if model_dir is None else ("indic-parler-tts-voices" if voices else "indic-parler-tts-ft")
    env = dict(os.environ, **({"FT_MODEL_DIR": str(model_dir)} if model_dir else {}))
    cmd = [str(paths.MAIN_PY), str(paths.BENCH / "run_benchmark.py"), "--set", set_name, "--n", str(n), "--k", str(k),
           "--models", model, "--profile", profile, "--run-name", run_name, "--stage", stage]
    paths.LOGS.mkdir(exist_ok=True)
    with open(paths.LOGS / log_name, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {' '.join(cmd)}  (FT_MODEL_DIR={model_dir})\n")
        fh.flush()
        rc = subprocess.run(cmd, env=env, cwd=str(paths.REPO), stdout=fh, stderr=subprocess.STDOUT).returncode
    out = paths.BENCH / "runs" / run_name / model
    if rc != 0 or not out.exists():
        raise SystemExit(f"generation {run_name} failed (exit {rc}); see {paths.LOGS / log_name}")
    if stage in ("both", "eval") and not (out / "results" / "run_report.json").exists():
        raise SystemExit(f"the raw evaluation of {run_name} did not finish; see {paths.LOGS / log_name}")
    return out


def run_items(raw_dir: Path) -> list[str]:
    f = raw_dir.parent / "items.txt"
    return [l.strip() for l in open(f, encoding="utf-8") if l.strip()]


def render_eval(raw_dir: Path, dst: Path, items: list[str], k: int, atoms: dict, texts: dict, groups: list[str],
                cap: dict, workers: int, profile: str, log_name: str) -> Path:
    """raw_dir's samples of these items rendered -> dst, then scored. Returns dst."""
    from conv.dsp_io import evaluate_dir, render_dir
    st = render_dir(raw_dir, dst, [(i, j) for i in items for j in range(k)], atoms, texts, groups, cap, workers, dst.name)
    if st.get("missing_source"):
        log(f"WARNING {dst.name}: {st['missing_source']} source samples missing (not rendered, so not scored)")
    evaluate_dir(dst, items, profile, f"raft_dsp:{dst.parent.name}:{dst.name}", paths.LOGS / log_name)
    return dst


def summary(res: Path, base_res: Path | None) -> dict:
    """A probe row: points, relevance, intelligibility, CER, broken, distinct voices, proxy vs base."""
    from dpo.probe import summarize
    from ft.compare import extra_metrics
    row = summarize(res, base_res)
    ex = extra_metrics(res)
    row.update(voices_single=ex.get("voices_single"), voices_complete=ex.get("voices_complete"))
    return row


def bench_rows(set_name: str, n) -> list[dict]:
    from conv.inputs import from_set
    return from_set(set_name, None if n in (None, "all") else int(n))


def save_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=str))
