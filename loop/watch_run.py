#!/usr/bin/env python3
"""Live view of a loop run: training metrics per step, held-out scores of captioner and generator, progress, GPUs.

    python3 -u loop/watch_run.py phased13h              # prints only NEW steps / evaluations (default)
    python3 -u loop/watch_run.py phased13h --dashboard  # full-screen view, redrawn every -r seconds
Read-only. Waits if the run folder or its logs do not exist yet; missing fields are shown as '-'.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def f(x, spec="%.3f"):
    if isinstance(x, dict):                       # per-phase seconds: show the total
        x = x.get("step_total")
    try:
        return spec % float(x)
    except (TypeError, ValueError):
        return "-"


def read_jsonl(p):
    rows = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:          # a half-written last line
                pass
    return rows


BRIEF = False


def gib(r):
    g = r.get("gpu_gib")
    if isinstance(g, list):
        return "/".join(f(x, "%.1f") for x in g)
    return f(g, "%.1f")


def ph_times(r):
    d = r.get("seconds") if isinstance(r.get("seconds"), dict) else {}
    return " ".join(f"{k}={v:.0f}" for k, v in d.items() if k != "step_total" and isinstance(v, (int, float)) and v >= 2)


def step_lines(r) -> list:
    s = r.get("step")
    out = []
    cv = r.get("converter") if isinstance(r.get("converter"), dict) else {}
    if r.get("phase") == "P1":
        out.append(f"P1 {s:>4} CAPTIONER  reward {f(r.get('reward'))}  [claim {f(r.get('claim'))} ({f(r.get('claim_score_x10'), '%.2f')}/10)"
                   f"  audio {f(r.get('audio'))}  length {f(r.get('length'))}]  KL/tok {f(r.get('kl_per_tok'), '%.5f')}"
                   f"  |g| {f(r.get('grad_norm'))}  {f(r.get('seconds'), '%.0f')}s  {f(r.get('hours'), '%.2f')} h")
        if not BRIEF:
            out.append(f"        KL strength beta {f(r.get('kl_beta'), '%.3f')}  adv floor {f(r.get('adv_floor'), '%.3f')}"
                       f"  sigma_ref {f(r.get('sigma_ref'), '%.4f')}  lr {f(r.get('lr'), '%.2e')}"
                       f"  update RMS {f(r.get('update_rms'), '%.2e')} (scale {f(r.get('update_scale'), '%.2f')})"
                       f"  sync gap {f(r.get('sync_lp_abs'), '%.4f')}")
            out.append(f"        words {f(r.get('words'), '%.0f')}  claims {f(r.get('n_claims'), '%.1f')}  truncated {r.get('truncated', '-')}"
                       f"  tokens {r.get('tokens', '-')}  groups kept {r.get('groups_kept', '-')}/{r.get('clips', '-')}"
                       f"  failed conv {r.get('failed_conversions', '-')}  rollbacks {r.get('rollbacks', '-')}")
            out.append(f"        converter ${f(cv.get('cost_usd'), '%.3f')} (total ${f(r.get('converter_usd_total'), '%.2f')})"
                       f"  calls {cv.get('calls', '-')} retries {cv.get('retries', '-')} 429 {cv.get('rate_limited', '-')}"
                       f"  cache {f(cv.get('cache_share'), '%.0f' if False else '%.2f')} | GPU GiB {gib(r)} | {ph_times(r)}")
        if r.get("drift"):
            out.append(f"     !! DRIFT: {r['drift']} | rollback: {r.get('rollback')}")
    elif r.get("phase") == "P2":
        ls = r.get("loss") if isinstance(r.get("loss"), dict) else {}
        out.append(f"P2 {s:>4} GENERATOR  DSP relevance {f(r.get('rel_dsp'))}  heard-by-captioner {f(r.get('rel_cap'))}"
                   f"  CER {f(r.get('cer'), '%.4f')}  diversity {f(r.get('div'))}  voice cos {f(r.get('voice_cos'))}"
                   f"  |g| {f(r.get('grad_norm'))}  {f(r.get('seconds'), '%.0f')}s  {f(r.get('hours'), '%.2f')} h")
        if not BRIEF:
            out.append(f"        loss: flow {f(ls.get('flow_w'), '%.4f')}  anchor cond {f(ls.get('anchor_c'), '%.5f')}"
                       f"  anchor uncond {f(ls.get('anchor_u'), '%.5f')}  lr scale {f(r.get('lr_scale'), '%.3f')}"
                       f"  groups kept {r.get('groups_kept', '-')}/{r.get('descriptions', '-')}  broken {r.get('broken', '-')}"
                       f"  rollouts {r.get('rollouts', '-')}")
            out.append(f"        converter ${f(cv.get('cost_usd'), '%.3f')} (total ${f(r.get('converter_usd_total'), '%.2f')})"
                       f"  calls {cv.get('calls', '-')} retries {cv.get('retries', '-')} | GPU GiB {gib(r)} | {ph_times(r)}")
    return out


def score_line(r) -> str:
    cs = f(r.get("captioner_change_from_start"), "%+.3f")
    lo, hi = f(r.get("captioner_change_from_start_lo"), "%+.2f"), f(r.get("captioner_change_from_start_hi"), "%+.2f")
    return (f"EVAL step {r.get('step_AB', '?')}: captioner {f(r.get('captioner_score_x10'))}/10 ({cs} [{lo},{hi}] vs start)"
            f" | generator DSP {f(r.get('generator_dsp_relevance'), '%.4f')} "
            f"({f(r.get('generator_change_from_start'), '%+.4f')}) CER {f(r.get('generator_cer'), '%.4f')}"
            f" | best now: captioner {r.get('captioner_is_best', '')} generator {r.get('generator_is_best', '')}")


def follow(run: Path, every: int, back: int):
    """Print only what is new: finished steps, new evaluation rows, status changes. Silent while nothing happens."""
    seen_steps, seen_scores, status = 0, 0, None
    first = True
    print(f"following {run.name} (prints only new steps / evaluations; Ctrl-C to quit)", flush=True)
    while True:
        if not run.exists():
            time.sleep(every)
            continue
        rows = read_jsonl(run / "train_log.jsonl")
        start = max(0, len(rows) - back) if first else seen_steps
        for r in rows[start:]:
            for line in step_lines(r):
                print(time.strftime("%H:%M:%S ") + line, flush=True)
        seen_steps = len(rows)
        sc = run / "scores.csv"
        if sc.exists():
            with sc.open() as fh:
                rs = list(csv.DictReader(fh))
            for r in rs[(max(0, len(rs) - 1) if first else seen_scores):]:
                print(time.strftime("%H:%M:%S ") + score_line(r), flush=True)
            seen_scores = len(rs)
        pg = run / "progress.json"
        if pg.exists():
            try:
                st = json.loads(pg.read_text()).get("status")
            except ValueError:
                st = status
            if st != status:
                print(time.strftime("%H:%M:%S ") + f"STATUS: {st}", flush=True)
                status = st
                if st not in ("training", "loading", None) and not first:
                    return
        first = False
        time.sleep(every)


def show(run: Path, n: int):
    print(f"== {run.name}   {time.strftime('%a %H:%M:%S')}")
    pg = run / "progress.json"
    if pg.exists():
        try:
            p = json.loads(pg.read_text())
            print(f"status {p.get('status')} | step {p.get('step')}/{p.get('of') or '-'} | {p.get('hours')} h used, "
                  f"{p.get('hours_left')} h left, ends {p.get('finish_at')} | converter ${p.get('converter_usd')}")
            print(f"latest held-out: captioner {p.get('captioner')}/10  generator DSP relevance {p.get('generator')} | "
                  f"best {json.dumps(p.get('best'))}")
        except ValueError:
            pass
    else:
        print("(no progress.json yet: the run is still loading models)")
    rows = read_jsonl(run / "train_log.jsonl")
    print(f"\nsteps logged: {len(rows)}   (P1 = captioner, P2 = generator)")
    for r in rows[-n:]:
        for line in step_lines(r):
            print(line)
    sc = run / "scores.csv"
    print("\nheld-out scores (every evaluation):")
    if sc.exists():
        with sc.open() as fh:
            rs = list(csv.DictReader(fh))
        print("  step  captioner/10  change [95% CI]            generator DSP  change   CER     best(C/G)")
        for r in rs[-8:]:
            cs = f(r.get("captioner_change_from_start"), "%+.3f")
            lo, hi = f(r.get("captioner_change_from_start_lo"), "%+.2f"), f(r.get("captioner_change_from_start_hi"), "%+.2f")
            print(f"  {r.get('step_AB', '?'):>4}  {f(r.get('captioner_score_x10')):>12}  {cs} [{lo},{hi}]   "
                  f"{f(r.get('generator_dsp_relevance'), '%.4f'):>13}  {f(r.get('generator_change_from_start'), '%+.4f')}  "
                  f"{f(r.get('generator_cer'), '%.4f')}  {r.get('captioner_is_best', '')}/{r.get('generator_is_best', '')}")
    else:
        print("  (none yet: the first evaluation runs before step 1)")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
        print("\nGPU:", out.replace("\n", " | "))
        df = subprocess.run(["df", "-h", str(run)], capture_output=True, text=True).stdout.splitlines()[-1].split()
        print(f"disk: {df[3]} free ({df[4]} used)")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run name, e.g. phased13h")
    ap.add_argument("-n", type=int, default=12, help="training steps to show")
    ap.add_argument("-r", type=int, default=30, help="refresh seconds")
    ap.add_argument("--brief", action="store_true", help="one line per step instead of four")
    ap.add_argument("--dashboard", action="store_true", help="redraw the whole screen every -r seconds instead")
    a = ap.parse_args()
    global BRIEF
    BRIEF = a.brief
    run = RUNS / a.run
    if not a.dashboard:
        try:
            follow(run, min(a.r, 15), a.n)
        except KeyboardInterrupt:
            pass
        return
    try:
        while True:
            print("\033[2J\033[H", end="")
            if run.exists():
                show(run, a.n)
            else:
                print(f"waiting for {run} ...")
            time.sleep(a.r)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
