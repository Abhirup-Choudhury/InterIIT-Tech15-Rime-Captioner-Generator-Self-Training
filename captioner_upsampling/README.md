# Captioner scoring and upsampling of the weakest data points

**In one sentence:** every data point gets a score for how well the captioner describes it, the data points are
sorted from best to worst, and the lowest-scoring **5 %** are **doubled** in the next round's training list.

This replaces the earlier "weakness profile + targeted descriptions" step. Nothing new is written here, and no LLM
writes training text. The API is used only to *score* descriptions, through the same frozen converter as the
benchmark.

```
captions.jsonl ──► 1 check ──► 2 convert to claims ──► 3 rubric score per data point ──► 4 sort + upsample
(your captioner)              (frozen converter, API)   (rubric v3, judge)               (bottom 5 % x2)
```

## Quick start

```bash
pip install -r requirements.txt                 # Python 3.10+; Linux, macOS or Windows (Git Bash)
cp .env.example .env                            # put your OpenRouter key in .env (never share this file)
# put your dataset in data/dataset/ and your captions in data/captions.jsonl (see DATA_FORMAT.md),
# or point DATA / CAPTIONS in config.sh elsewhere; set CAPTIONER_NAME to the "model" field of your captions
bash run.sh
```

Results land in `runs/run1/selection/`. To change only the selection settings later, there's no need to convert or
score again:

```bash
SKIP_CONVERT=1 SKIP_SCORE=1 UPSAMPLE_FRACTION=0.10 bash run.sh
```

## What each step does

1. **Check inputs** (`select/check_inputs.py`). It checks the dataset layout, the captions fields and the model name,
   and that every caption's `clip_id` is in the dataset. It stops before any API spend if something is wrong.
2. **Convert** (`converter/`).
   - Each description is turned into structured claims (atoms such as pitch, pauses, noise, intent) by the frozen
     converter: a fixed model, prompt v7, schema 3.2 and post-processor. Each description takes 5 API calls.
   - The step is resumable: run it again and it continues.
   - Failed calls are retried (`--retry-failed`), and the exact cost is recorded in `runs/run1/conversion/claims.sqlite`.
   - Data points the captioner failed on (`status` other than ok, or an empty description) are not converted.
3. **Score** (`rubric_v3/`).
   - Per data point, the truth is built from the metadata, the code measurements and the converted reference claims.
   - The captioner's claims are matched against it. Each truth fact earns +1 if stated, +0.5 if near or unplaced, 0
     if missed, hedged or mistimed, and -1 if contradicted, weighted by the fact's importance and confidence.
   - Open-text details are compared by the **judge**: `lexical` (default, deterministic, no model) or `hf` (an LLM judge
     on a local GPU; set `BENCH_JUDGE_BACKEND=hf` and `BENCH_JUDGE_MODEL`).
   - This also writes the usual benchmark report, `artifacts/results/report_v3.md`, with the model score out of 10.
4. **Select** (`select/select_upsample.py`): described below.

## The score of a data point (positive: higher = better)

    captioner_score = 10 x (sum of weighted credits) / (sum of weighted maximum credits)

This is the rubric's clip score **before** it is clipped at 0. The rubric's raw value is the `raw` field of the `clip`
rows in `fact_results_<model>_default.jsonl`.
- 10 means every truth fact was stated correctly; 0 means nothing earned.
- The score can be **negative** when the captioner contradicts the truth more than it gets right.
- The unclipped value keeps those badly wrong data points *below* merely weak ones. With clipping they would all tie
  at 0.

## The selection rule

- Sort every scored data point by `captioner_score`, highest first.
- The lowest `UPSAMPLE_FRACTION` (default **0.05**) are upsampled: n = ceil(0.05 x number scored). Set
  `UPSAMPLE_COUNT` to choose an exact number instead.
- Each upsampled data point appears `UPSAMPLE_FACTOR` (default **2**) times in the next round's training list; every
  other data point appears once.
- Ties at the cut go lower score first, then `clip_id` alphabetically, so the result is identical on every run.
- Data points that could not be scored (captioner failure, conversion failure) are listed in `not_scored.csv` and are
  never upsampled.

All settings are in `config.sh`, and read by `select/select_config.py`. The settings and their hash are written into
`selection_info.json`.

## Outputs (`runs/run1/`)

| File | Contents |
|---|---|
| `selection/scores_sorted.csv` | every scored data point, best first: rank, clip_id, language, captioner_score, reported (clipped) score, numerator, denominator, facts, claims, upsampled (0/1), repeat |
| `selection/next_round_manifest.csv` | clip_id, repeat: **the training list for the next round** |
| `selection/next_round_expanded.txt` | the same, one line per training copy (upsampled ids appear `UPSAMPLE_FACTOR` times) |
| `selection/not_scored.csv` | data points without a score, and why |
| `selection/selection_info.json` | counts, threshold score (score of the last upsampled point), per-language counts, settings, hashes |
| `artifacts/results/report_v3.md` | the benchmark report (model score out of 10 with 95 % CI) |
| `artifacts/results/fact_results_<model>_default.jsonl` | every fact's verdict and weight per data point |
| `conversion/` | converter input, state database (cost per call) and claims |

## If some data points are "not scored"

| Reason in `not_scored.csv` / the log | What to do |
|---|---|
| status not `ok`, or empty description | the captioner failed on that clip: fix it upstream, or accept that it is left out |
| `429 - Provider returned error`, timeouts | the API provider rate-limited the run: run `bash run.sh` again (failed clips are retried automatically; finished ones are not paid for twice) |
| clip_id not in the dataset | `check_inputs.py` reports it before any API call |

Run selection only on a complete set: unscored data points are never upsampled, so a large gap shifts the 5 % cut.

## Planned next step (not implemented yet)

Once the generator's own per-data-point score is available, both scores will be z-score normalised and added per data
point. The highest 5 % of the sum will be removed from the next round. `scores_sorted.csv` (`clip_id`,
`captioner_score`) is the file that step will join on.

## Fixed parts: keep them identical between runs and captioners

- `converter/`: the model, prompt, schema and post-processor are frozen, and every run checks the fingerprint.
  Offline test: `cd converter && python tools/test_offline.py`.
- `rubric_v3/configs/rubric_config.py`: all scoring rules; its config hash is stamped on every result.
  Tests: `cd rubric_v3 && python -m tests.run_all`.

## Cost

There are about 5 converter calls per description, with prompt caching on. The exact spend is shown by
`cd converter && python convert.py --db ../runs/run1/conversion/claims.sqlite --report`. The default lexical judge
costs nothing; the `hf` judge needs a local GPU.
