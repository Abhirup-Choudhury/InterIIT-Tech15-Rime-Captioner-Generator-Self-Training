"""Re-score stored runs after the judge-parser fix (fixed natural-speech answers were dropped, 11 Nov 2026).

For each run folder: take the exact `cli.py run ...` command from its logs/eval.log, move results/ to
results.before_parse_fix/, run the command again (judge replies, transcripts and measurements are cached, so no new
judge calls and no generation), restore the old results if it fails, and print old -> new points.
Resumable: a run whose results.before_parse_fix/ exists is skipped. `--dry-run` only lists what would be done.

  python generator_benchmark/rescore_after_fix.py --dry-run
  python generator_benchmark/rescore_after_fix.py                     # priority runs (the ones the report cites)
  python generator_benchmark/rescore_after_fix.py --all               # plus the other seven benchmark models
"""
import argparse
import json
import shlex
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench.evaluate import _run  # noqa: E402

RUNS = HERE / "runs"
PRIORITY = ["ft_eval500_base/indic-parler-tts", "ft_eval500_ft/indic-parler-tts-ft",
            "gentle_eval100/indic-parler-tts-ft", "benchmark_100_n100/indic-parler-tts"]
OTHERS = [f"benchmark_100_n100/{m}" for m in
          ("voxcpm2", "svara", "maya2", "indic-speak", "qwen3-tts", "qwen3-tts-voicedesign", "qwen2.5-omni-3b")]


def logged_command(run: Path) -> list[str]:
    """The last `cli.py run` command line written to the run's eval.log."""
    lines = [l[2:].strip() for l in (run / "logs" / "eval.log").read_text(encoding="utf-8").splitlines()
             if l.startswith("$ ") and " cli.py run " in l]
    if not lines:
        raise SystemExit(f"no 'cli.py run' command in {run}/logs/eval.log")
    return shlex.split(lines[-1])


def points(run: Path) -> dict:
    rep = json.loads((run / "results" / "run_report.json").read_text())
    h = rep["headline"]
    return {**{k: rep["points"][k] for k in ("relevance", "intelligibility", "diversity")},
            "relevance_est": h["relevance_est"], "relevance_est_nofixed": h["relevance_est_nofixed"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    todo = PRIORITY + (OTHERS if a.all else [])
    summary = []
    for i, rel in enumerate(todo, 1):
        run = RUNS / rel
        backup = run / "results.before_parse_fix"
        print(f"[{time.strftime('%H:%M:%S')}] ({i}/{len(todo)}) {rel}", flush=True)
        if backup.exists():
            print("    already re-scored (backup exists): skipped")
            continue
        cmd = logged_command(run)
        print("    command:", " ".join(cmd)[:200])
        if a.dry_run:
            continue
        old = points(run)
        shutil.move(str(run / "results"), str(backup))
        t0 = time.time()
        try:
            rc = _run(cmd, run / "logs" / "eval.log", rel)
        except BaseException:                      # Ctrl-C or a crash: put the old results back before leaving
            shutil.rmtree(run / "results", ignore_errors=True)
            shutil.move(str(backup), str(run / "results"))
            print("    interrupted; old results restored")
            raise
        if rc != 0 or not (run / "results" / "run_report.json").exists():
            print(f"    FAILED (rc {rc}); restoring the old results")
            shutil.rmtree(run / "results", ignore_errors=True)
            shutil.move(str(backup), str(run / "results"))
            continue
        new = points(run)
        summary.append({"run": rel, "minutes": round((time.time() - t0) / 60, 1), "old": old, "new": new})
        print(f"    done in {summary[-1]['minutes']} min")
        for k in old:
            print(f"      {k:24s} {old[k]:.4f} -> {new[k]:.4f}")
        (HERE / "rescore_after_fix.json").write_text(json.dumps(summary, indent=1))
    print("finished")


if __name__ == "__main__":
    main()
