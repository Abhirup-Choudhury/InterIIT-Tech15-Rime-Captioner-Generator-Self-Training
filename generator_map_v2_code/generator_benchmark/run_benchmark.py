"""Benchmark the candidate TTS generators: generate audio for every model, then evaluate every model with generator_eval.

    python generator_benchmark/run_benchmark.py --n 1                      # smoke test: 1 item, all models, k=10
    python generator_benchmark/run_benchmark.py --n 1 --k 2 --models svara # tiny run of one model
    python generator_benchmark/run_benchmark.py                            # everything: benchmark_100, all models, k=10, generate then eval
    python generator_benchmark/run_benchmark.py --stage eval               # evaluate what was already generated
    python generator_benchmark/run_benchmark.py --set eval_500 --models svara maya2 --n all

Order: (1) generate all audio for model 1, model 2, ... (2) then evaluate model 1, model 2, ... and print one summary table.
Re-running the same command resumes: finished samples are skipped, and finished evaluations are skipped unless --force-eval.
A model that fails to load or keeps crashing is reported and skipped; it never stops the other models.
Layout:  generator_benchmark/runs/<run-name>/<model>/<item_id>/<k>.wav  and  .../<model>/results/ (generator_eval), logs/, summary.csv"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import adapters, evaluate, extras, scheduler, summary                       # noqa: E402
from bench.envs import python_for                                   # noqa: E402
from bench.items import load_items, set_dir                         # noqa: E402
from bench.paths import DATA, MODELS, ROOT, RUNS                    # noqa: E402


def banner(msg: str) -> None:
    print(f"\n{'=' * 100}\n[{time.strftime('%H:%M:%S')}] {msg}\n{'=' * 100}", flush=True)


def generate(model: str, items_json: Path, k: int, out_dir: Path, args) -> bool:
    """One worker process per model; restarted (resuming) if it dies, up to --worker-retries times."""
    py, note = python_for(model)
    print(f"  interpreter: {py}  ({note})")
    cmd = [py, "-m", "bench.worker", "--model", model, "--items", str(items_json), "--k", str(k), "--out-dir", str(out_dir),
           "--seed", str(args.seed), "--attempts", str(args.attempts), "--sample-timeout", str(args.sample_timeout)]
    if args.retry_failed:
        cmd.append("--retry-failed")
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
           "HF_HUB_CACHE": str(MODELS / "_hf_cache")}
    log = out_dir / "logs" / "generate.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, args.worker_retries + 2):
        print(f"  worker start (attempt {attempt}/{args.worker_retries + 1})   log: {log}", flush=True)
        with open(log, "a", encoding="utf-8") as fh:
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in p.stdout:
                    sys.stdout.write("    " + line)
                    fh.write(line)
            except KeyboardInterrupt:
                p.terminate()
                raise
        rc = p.wait()
        if rc == 0:
            return True
        print(f"  worker exited with code {rc}" + (" (crash/OOM?)" if rc not in (0, 130) else ""), flush=True)
        if rc == 130:
            raise KeyboardInterrupt
        time.sleep(5)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="benchmark_100", help="data/<set>/ (benchmark_100, eval_500, val_400, train_25k) or a folder")
    ap.add_argument("--models", nargs="+", default=["all"], help=f"names, or 'all'. Available: {', '.join(adapters.REGISTRY)}")
    ap.add_argument("--n", default="all", help="number of items, language-interleaved (1 = one Hindi item); or 'all'")
    ap.add_argument("--k", type=int, default=10, help="samples per item (Rime scores 10 per description)")
    ap.add_argument("--stage", choices=["generate", "eval", "both"], default="both")
    ap.add_argument("--profile", choices=["smoke", "dev", "dev1", "full", "nojudge"], default="dev", help="how many samples the judge hears (generator_eval profiles)")
    ap.add_argument("--run-name", help="folder under runs/ (default: <set>[_n<N>])")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attempts", type=int, default=2, help="tries per sample before a silent placeholder is written")
    ap.add_argument("--sample-timeout", type=int, default=600, help="seconds per sample (0 = none)")
    ap.add_argument("--worker-retries", type=int, default=3, help="restarts of a crashed worker (it resumes where it stopped)")
    ap.add_argument("--retry-failed", action="store_true", help="regenerate samples that were replaced by a placeholder")
    ap.add_argument("--force-eval", action="store_true", help="evaluate again even if results/run_report.json exists")
    ap.add_argument("--reference-n", type=int, default=1000, help="real clips per language in the naturalness reference (built once)")
    ap.add_argument("--shards", type=int, default=1, help="worker processes per model (each takes every n-th item)")
    ap.add_argument("--max-workers", type=int, default=1, help="workers running at the same time")
    ap.add_argument("--gpu-budget", type=float, default=29.0, help="GB of GPU memory the running workers may need together")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args()

    models = adapters.ALL if args.models == ["all"] else args.models
    bad = [m for m in models if m not in adapters.REGISTRY]
    if bad:
        sys.exit(f"unknown model(s) {bad}; available: {list(adapters.REGISTRY)}")
    n = None if args.n == "all" else int(args.n)
    items = load_items(args.set, n)
    name = args.run_name or (args.set + (f"_n{n}" if n else ""))
    run_root = RUNS / name
    run_root.mkdir(parents=True, exist_ok=True)

    items_json, items_txt = run_root / "items.json", run_root / "items.txt"
    items_json.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    items_txt.write_text("".join(i["item_id"] + "\n" for i in items), encoding="utf-8")
    langs = {l: sum(1 for i in items if i["language"] == l) for l in ("hindi", "tamil")}
    banner(f"BENCHMARK  set={args.set}  items={len(items)} {langs}  k={args.k}  models={len(models)}  stage={args.stage}")
    print(f"  run folder : {run_root}\n  models     : {', '.join(models)}")
    print(f"  samples    : {len(items) * args.k} per model, {len(items) * args.k * len(models)} in total")
    for m in models:
        print(f"    {m:24} env: {python_for(m)[1]}")
    if args.dry_run:
        return 0

    status = {m: {"generate": None, "eval": None} for m in models}
    t_start = time.time()
    if args.stage in ("generate", "both"):
        banner(f"STAGE 1/2: GENERATION ({len(models)} models x {len(items)} items x k={args.k})")
        jobs = scheduler.build_jobs(models, items_json, args.k, run_root, args, args.shards)
        print(f"  {len(jobs)} workers ({args.shards} per model), at most {args.max_workers} at once, GPU memory budget {args.gpu_budget} GB")
        try:
            scheduler.run_all(jobs, args.gpu_budget, args.max_workers, args.worker_retries)
        except KeyboardInterrupt:
            print("interrupted; run the same command again to resume")
            return 130
        for m in models:
            js = [j for j in jobs if j.model == m]
            scheduler.merge_reports(run_root / m)
            status[m]["generate"] = "ok" if all(j.status == "ok" for j in js) else "FAILED"
            print(f"  -> {m}: generation {status[m]['generate']}")

    if args.stage in ("eval", "both"):
        banner("STAGE 2/2: EVALUATION (generator_eval)")
        ref_items = set_dir("eval_500") / "eval_set.txt"            # one frozen reference serves benchmark_100 and eval_500
        try:
            ref_ok = evaluate.ensure_reference(ref_items if ref_items.exists() else items_txt, args.reference_n, run_root / "logs" / "reference.log")
        except Exception as e:                                   # never let the reference stop the evaluation
            print(f"  reference build crashed: {type(e).__name__}: {e}")
            ref_ok = False
        if not ref_ok:
            print("  could not build the naturalness reference: continuing without it (naturalness_by_tag will be empty)")
        for i, m in enumerate(models, 1):
            banner(f"evaluate [{i}/{len(models)}] {m}")
            d = run_root / m
            if status[m]["generate"] == "FAILED" and not any(d.glob("*/*.wav")):
                print("  no audio for this model: skipped")
                status[m]["eval"] = "no audio"
                continue
            if (d / "results" / "run_report.json").exists() and not args.force_eval:
                print("  already evaluated (use --force-eval to redo)")
                status[m]["eval"] = "already done"
                continue
            missing = [it["item_id"] for it in items if len(list((d / it["item_id"]).glob("*.wav"))) != args.k]
            if missing:
                print(f"  {len(missing)} items do not have {args.k} wav files (generate first): skipped")
                status[m]["eval"] = "incomplete audio"
                continue
            try:
                t_ev = time.time()
                rc = evaluate.run_eval(m, d, items_txt, args.k, args.profile, d / "logs" / "eval.log")
                extras.ledger_add(run_root, "eval", m, t_ev, time.time(), f"exit {rc}")
            except KeyboardInterrupt:
                print("interrupted; run the same command again to resume")
                return 130
            status[m]["eval"] = "ok" if rc == 0 else f"FAILED (exit {rc}, see {d / 'logs' / 'eval.log'})"
            print(f"  -> {m}: evaluation {status[m]['eval']}")

    banner("SUMMARY")
    rows = summary.write(run_root, models)
    print(summary.pretty(rows) if rows else "nothing to summarise")
    try:
        print("\n" + extras.write_report(run_root, models))
    except Exception as e:
        print(f"  (CI / GPU-hours / Pareto report failed: {type(e).__name__}: {e})")
    print("\nstatus per model:")
    for m, s in status.items():
        print(f"  {m:24} generate: {str(s['generate']):10} eval: {s['eval']}")
    print(f"\nfiles: {run_root / 'summary.csv'}   total time {(time.time() - t_start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
