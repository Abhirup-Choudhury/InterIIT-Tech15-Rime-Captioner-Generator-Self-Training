"""Judge pilot (TASK M4): PILOT_CLIPS ground-truth clips, each judged twice (the second pass bypasses the cache).
Prints tokens and cost per call, failures, cache hits, agreement between the passes, the judge's answers on the
clips' own judge-routed claims and on the fixed questions. Changes nothing. Needs the parquet audio and an
OpenRouter key. Run as: python -m scripts.pilot --language hindi"""
import argparse
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from core import data, llm, settings
from core.measure import check_pins
from relevance.checks import check
from relevance.claims import flatten
from relevance.judge import judge_sample

WORD = {True: "yes", False: "no", None: "cannot_tell/none"}


def share(counter: Counter, n: int) -> str:
    return "  ".join(f"{WORD[k]} {counter[k] / n:.0%}" for k in (True, False, None)) if n else "-"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--language", choices=["hindi", "tamil"], required=True)
    p.add_argument("--clips", type=int, default=settings.PILOT_CLIPS)
    args = p.parse_args(argv)
    check_pins()
    con = data.connect()
    ids = sorted(random.Random(settings.NAT_SEED).sample(data.clip_ids(con, args.language), args.clips))
    out = settings.CACHE_DIR / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    cache, budget, raw_log = llm.LocalCache(), llm.Budget(settings.PILOT_BUDGET_USD), out / "llm_raw.jsonl"
    pairs, by_type, fixed, notes = [], defaultdict(Counter), defaultdict(Counter), Counter()
    jobs = []
    for cid in ids:
        item = data.load_item(con, cid)
        judged = [a for a in flatten(item["claims_json"]) if check(a, item["measure_json"]).route == "judge"]
        y, _ = data.load_gt_audio(item)
        jobs.append((cid, y, data.reference_text(item["transcript"] or ""), judged))
    with ThreadPoolExecutor(settings.LLM_WORKERS) as pool:
        futures = [[pool.submit(judge_sample, y, text, judged, cache, budget, raw_log, r) for r in (0, 1)]
                   for _, y, text, judged in jobs]
        answers = [[f.result()[0] for f in pair] for pair in futures]
    for (cid, _, _, judged), (first, second) in zip(jobs, answers):
        for r1, r2 in zip(first, second):
            pairs.append((r1.met, r2.met))
            (fixed[r1.atomic_id] if r1.item_type == "fixed" else by_type[r1.item_type])[r1.met] += 1
            if r1.note in ("judge call failed", "judge gave no answer"):
                notes[r1.note] += 1
            elif (r1.note or "").startswith("unreadable answer"):
                notes["unreadable answer"] += 1
        print(f"{cid}: {len(judged)} judge-routed claims")
    u = budget.report()
    calls = max(u["calls"], 1)
    print(f"\ncalls {u['calls']}  cache hits {u['cache_hits']}  failed calls {u['failures']}  spent ${u['spent_usd']:.4f}"
          f"  (budget ${settings.PILOT_BUDGET_USD:.2f})")
    print(f"per call: ${u['spent_usd'] / calls:.5f} mean, ${budget.max_cost.get('judge', 0):.5f} max;"
          f" tokens in {u['tokens_in'] / calls:.0f}, out {u['tokens_out'] / calls:.0f} (mean)")
    print(f"unusable answers: {dict(notes) or 'none'}")
    same = sum(a == b for a, b in pairs)
    decided = [(a, b) for a, b in pairs if a is not None and b is not None]
    print(f"agreement between passes: {same / max(len(pairs), 1):.0%} of {len(pairs)} answers;"
          f" {sum(a == b for a, b in decided) / max(len(decided), 1):.0%} of {len(decided)} decided in both")
    print("\njudge on the clips' own claims (pass 1), per item type:")
    for t, c in sorted(by_type.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {t:13} n={sum(c.values()):4}  {share(c, sum(c.values()))}")
    total = sum(by_type.values(), Counter())
    print(f"  {'all':13} n={sum(total.values()):4}  {share(total, sum(total.values()))}")
    print("\nfixed questions (pass 1; yes = artefacts heard for no_artefacts):")
    for name, c in fixed.items():
        print(f"  {name:15} {share(c, sum(c.values()))}")
    print(f"\nraw replies: {raw_log}")


if __name__ == "__main__":
    main()
