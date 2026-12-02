# Rubric v3.0.0 scoring package (team 9786)

Everything needed to score a speech captioner with rubric v3.0.0 and to reproduce the reference run
(round-1 captioner C1 on 200 clips) number for number.

## Check it works (2 minutes, CPU only)

```
pip install -r requirements.txt
python verify_reproduce.py
```

It runs the 63 tests, rebuilds the truth, scores, exports per-fact rows, and compares with the reference.
Expected last lines: every check `PASS` and `REPRODUCED: identical to the reference run`, with
C1 = 2.96 [2.80, 3.13], teacher claims = 8.91 [8.83, 8.98], results sha256 `a4a66ecc4b6f932b`.
No API key, GPU, network or audio is needed for this check.

## What is inside

**`example_run_c1_200/` is not in this repository.** It holds 200 clips of reference truth, the c1 predictions and
the expected results: data and evaluation evidence, so it ships in `evaluation.zip`. Point `RIME_RUBRIC_EXAMPLE` (or
`repro/check_rubric.py --example`) at it to run the reference check. Without it that check is skipped.

| path | what it is |
|---|---|
| `code/rubric_v3/` | the rubric v3.0.0 evaluator: truth building with conflict rules (`scoring/truth.py`), clip scoring (`scoring/rubric.py`), reports, tests. All rules and weights in `configs/rubric_config.py`; read `RUBRIC_V3_PLAN.md`, `ATOMS.md` there |
| `code/converter/` | the frozen converter that turns a free-text description into schema 3.2 claims (the same one that built the ground truth). Needs an OpenRouter key only to convert NEW descriptions |
| `example_run_c1_200/truth_input/` | the 200 clips in the rubric's canonical format (DSP measurements, metadata, teacher claims) |
| `example_run_c1_200/preds/` | converted claims of C1 (`c1.jsonl`) and of the teacher (`teacher_gt.jsonl`, the reference ceiling) |
| `example_run_c1_200/conversion/` | the converter's output file for the C1 descriptions |
| `example_run_c1_200/expected/` | the reference outputs: `report_v3.md`, `results_v3.json`, `fact_results_c1_default.jsonl` |
| `example_run_c1_200/config_used/` | frozen copies of every config used: rubric, judge, schema registry, converter config + prompt v7, captioner prompt and run info |
| `verify_reproduce.py` | the reproduction check above |

## How the score is produced

1. **Convert** each description into claims with `code/converter` (5 calls per description, prompt v7, schema 3.2).
2. **Build the truth** of each clip (`scripts.build_gt`): DSP measurements beat the teacher for measured atoms,
   metadata wins for language / gender / age / speech mode, disagreeing DSP passes give a set of values at
   confidence 0.5, every rule use is logged in `truth_overrides.jsonl` (the source data is never edited).
3. **Score** (`scripts.score_all`): each truth fact gets a credit (stated 1, near / unplaced 0.5, missed /
   mistimed / hedged 0, contradicted -1); the 13 rubric types carry fixed weights; clip score =
   credit / maximum x 10, floored at 0; model score = mean over clips with a 95 % bootstrap CI. Controls:
   empty and generic descriptions must score 0, the truth itself (golden) at least 6.
4. **Per-fact rows** (`scripts.export_facts`): one row per truth fact with its weight, credit, verdict and the
   points it cost: points lost = u_f (m - h) / D x 10. These feed the weakness analysis.

## Score a new captioner

From `code/converter/` (needs `OPENROUTER_API_KEY` in `code/converter/.env`, see `.env.example`; about $0.0003 per
description). Input: JSONL, one line per clip `{"clip_id": ..., "model": "<name>", "description": ...}`:
```
python convert.py --input my_preds.jsonl --dry-run --limit 3     # check, no API call
python convert.py --input my_preds.jsonl                         # convert (re-run the same command to resume)
```
Copy `out/my_preds.claims.jsonl` into a preds folder, then from `code/rubric_v3/`:
```
# bash; in PowerShell: $env:BENCH_DATA_ROOT="..."; $env:BENCH_OUT_ROOT="..."
export BENCH_DATA_ROOT=<folder with clips.jsonl>  BENCH_OUT_ROOT=<output folder>
python -m scripts.build_gt
python -m scripts.score_all --preds <preds folder>
python -m scripts.export_facts --model <name> --preds <preds folder>
```
For the same 200 clips, use `example_run_c1_200/truth_input` as `BENCH_DATA_ROOT`. For other clips of the 22k,
build `clips.jsonl` with `python -m scripts.make_clips_rime22k` from the rime22k dataset (ask the team for it).

## Notes

- The reference run used the `lexical` judge (a deterministic stand-in for open labels). For final numbers set
  `BENCH_JUDGE_BACKEND=hf` and `BENCH_JUDGE_MODEL=<path to Qwen3-8B>` (see `code/rubric_v3/INTEGRATION.md`).
- `control:golden_converted` shows "not run" here by design: the rubric's built-in converter hook is not wired;
  the teacher claims (`teacher_gt`) play that role.
- Audio is optional for this run: `truth_input/clips.jsonl` points to `audio/<clip_id>.flac`; without those files
  the scores are identical (only the "sound placed in silence" penalty uses audio, and it does not fire here).
- Base code: rubric_v3 commit 81456ed plus the integration changes of 2026-11-30 (real schema 3.2 `emphasis`
  mapping, the rime22k adapter, FLAC reading, `make_clips_rime22k.py`, `export_facts.py`).
- Limits of the reference run: 200 discovery clips (a pipeline test, not the official benchmark); heard facts come
  from one teacher run (not cross-checked).
