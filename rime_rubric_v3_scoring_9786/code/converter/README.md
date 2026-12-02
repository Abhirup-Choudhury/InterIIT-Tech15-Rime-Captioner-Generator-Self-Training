# benchmarking_converter: captioner descriptions → schema 3.2 claims, with the dataset's own converter

In the benchmark, a captioner writes a free-text description of each clip. This folder converts each description into
schema 3.2 claims, using **the same converter that produced the ground-truth claims** in
`updated_dataset/dataset_22k.sqlite`. The prompt, model, request settings, schema, parser and post-processor are all
the same. A captioner and the ground truth therefore differ only in what their descriptions say, never in how they were
converted.

The folder is self-contained. It needs Python ≥ 3.10, three pip packages and an OpenRouter key. It does not need the
rest of the project.

## The converter (frozen)

| | |
|---|---|
| Model | `deepseek/deepseek-v4-flash-0731` via OpenRouter |
| Provider | **Baidu**, endpoint `baidu/fp8` only (`allow_fallbacks = false`: never served by anyone else) |
| Reasoning (thinking) | off |
| Temperature / seed | 0 / not sent (baidu/fp8 does not support a seed) |
| max_tokens | 8192 |
| Output format | `response_format` JSON schema (`api-3`: all keys required, evidence first); `json_object` fallback |
| Prompt | `converter/prompts/v7`, hash **`v7-c2129505`** (system.txt + one guide per group) |
| Calls per description | 5, sent at once: A1_prosody, A2_speaker_channel, B_voice, C_sounds, D_intent |
| Schema | 3.2 (`converter/schema/atoms_v3.json`): 30 atoms in 5 groups + `unmapped`; explained in `converter/schema/ATOMS.md` |
| Parsing | pydantic, claim by claim; null keys dropped; a reply missing only its final `}` is closed; one correction retry on invalid JSON |
| Post-processor | `pp-3` (`converter/postprocess.py`, rules R1-R11, deterministic) |
| Diagnostics | `eval-5` (`converter/calib/evaluate.py`): claims checked against their own description (coverage, grounded, number recall, ...) |

Measured on the dataset run (21,889 descriptions): **$0.00047 per description**, 91% of prompt tokens served from
the provider's cache, 5.6 s per A1 call and about 2 s for the other groups. On the 200-description pilot this
converter scored 97.64 (Qwen 3.7 Flash, the calibration model, scored 95.53). It has not been scored on desc_50 or
on the eval hold-out set.

`converter/__init__.py` holds `FROZEN`, the fingerprint of these settings. **Every run checks it before the first
call.** If `config.toml` or the prompt differs, the run stops with exit 3. `--unfrozen` overrides the check, for
experiments only. Never use it for benchmark numbers.

## Setup

    pip install -r benchmarking_converter/requirements.txt
    # API key: OPENROUTER_API_KEY in the environment, or in benchmarking_converter/.env (see .env.example).
    # Inside this project the existing new_conv/.env is found too.

## Run

The commands below are run from `benchmarking_converter/`. Each prediction file is one captioner. It produces one
state DB and one claims file in `out/`:

    python convert.py --input preds/my_captioner.jsonl --dry-run --limit 3   # read + show the prompts; no API calls
    python convert.py --input preds/my_captioner.jsonl --limit 5             # small live trial
    python convert.py --input preds/my_captioner.jsonl                       # everything (Ctrl-C = clean stop)
    python convert.py --input preds/my_captioner.jsonl                       # ... the same command again = resume
    python convert.py --input preds/my_captioner.jsonl --retry-failed        # re-queue clips that failed after 4 tries
    python convert.py --db out/my_captioner.sqlite --status                  # progress (works during a run)
    python convert.py --db out/my_captioner.sqlite --report                  # cost / latency / cache / quality
    python convert.py --input preds/all.jsonl --captioner moss               # one captioner out of a combined file

To try it on the example file, run `python convert.py --input examples/preds_example.jsonl --dry-run`.

On Windows, a long run that leaves the PC usable runs in cmd as below. Use `/affinity F` to pin it to 4 logical
processors; it needs about one core.

    start "convert" /belownormal /affinity F python convert.py --input preds\my_captioner.jsonl

Exit codes:
- 0: finished
- 1: interrupted
- 2: circuit breaker
- 3: stop-class error (auth / credits / provider / input / converter differs from FROZEN)
- 4: the DB holds results of another converter version (`--redo-stale`)

### Input: the captioner's prediction file

JSONL, one object per clip, as written by the bench's `run_captioner` (a JSON list or a CSV also works):

    {"clip_id": "...", "model": "my_captioner", "description": "A man in his thirties speaks Hindi ..."}

| Field | Notes |
|---|---|
| `clip_id` (or `id`) | Required and unique. A duplicate stops the run. |
| `description` | Or the first of `final_description`, `caption`, `free_text`, `summary`, `text` that is present. Use `--desc-field NAME` for any other field. |
| `model` (or `captioner`) | Optional. A file holding several captioners stops the run; pick one with `--captioner NAME`. |
| other fields | Ignored. `language` is kept for the report. |

- **300-word rule.** Only the first 300 words of a description count (PS rule, `rubric_config.MAX_WORDS`). Longer
  descriptions are cut before conversion, `config.toml [input] max_words`. The ground-truth descriptions were
  converted whole: 714 of the 21,889 exceed 300 words.
- **Empty descriptions.** An empty description is not sent to the API. It is exported with `claims: []` and
  `status: "skipped"`. An empty description makes no claims, so it scores nothing.
- **Changed predictions.** If you re-run a captioner and its descriptions change, the run stops. Either use a new
  `--db`, or pass `--redo-changed` to convert the changed clips again. Old claims never stay attached to a new
  description.

### Output: `out/<name>.claims.jsonl`

This file is rewritten at the end of every run, in prediction-file order. It has one line per converted clip:

    {"clip_id": "...", "model": "my_captioner", "description": "<the text that was converted>",
     "description_words": 73, "truncated": false, "status": "done", "schema_version": "3.2",
     "claims": [{"atom": "speaking_rate", "value": "average", "number": 4.6, "evidence": "..."}, ...],
     "n_claims": 31, "converter": {"prompt_version": "v7-c2129505", "api_schema": "api-3",
                                   "postprocess": "pp-3", "model": "deepseek/deepseek-v4-flash-0731"}}

The claims look exactly like the ground truth: `status.claims_json` → `claims` in `dataset_22k.sqlite`.

Clips that are not converted yet are **not written**, and the run prints how many are missing. These are clips still
`ready`, `failed_retryable`, or skipped by an error. A missing conversion must never pass for "no claims": re-run, with
`--retry-failed` if needed, until the count is 0 before scoring. `--export-jsonl FILE` writes the file elsewhere, and
`--export-dir DIR` writes one `<clip_id>.json` per clip.

`out/<name>.sqlite` keeps everything else:
- the description as given;
- every group's raw reply and its rejected claims;
- the post-processor log and the per-clip metrics;
- one row per API attempt, with tokens, cost, provider, latency and error.

`--report` summarises it. The tables are the same as in `dataset_22k.sqlite`; see `pipeline/state.py`.

**Determinism.** DeepSeek on baidu/fp8 at temperature 0 without a seed is close to deterministic, but not guaranteed.
The same description converted twice can differ in a claim or two, and the ground truth has the same property.
Conversions are cached in the DB, so re-scoring never re-converts. Keep the `.sqlite` and `.claims.jsonl` of every
benchmarked captioner.

## Proof that this is the dataset's converter

    python benchmarking_converter/tools/verify_same_as_dataset.py      # inside new_conv/; no API calls, ~2 min
    python benchmarking_converter/tools/test_offline.py                # this folder alone

`verify_same_as_dataset.py` compares this folder with the project that built the dataset. Result on 2026-11-29:
**all checks passed.**

1. The prompt files are byte-identical to `converter_api/prompts/v7` and to the dataset run's prompt snapshot.
   `atoms_v3.json` and the scorer are byte-identical to the bench repo's.
2. `config.toml` `[model]`, `[limits]`, `[timeouts]`, `[retry]`, `[breaker]` and `[progress]` equal
   `updated_dataset/config.toml`. They also equal `FROZEN` and the stamps on the 21,751 DeepSeek clips in the dataset.
3. The request is identical for all 5 groups, built here and by `updated_dataset/pipeline`. That includes the
   messages, the 12-24k character JSON schema, the provider pin, reasoning and the seed, plus the json_object fallback
   and the correction retry.
4. All **108,755** stored DeepSeek replies in `dataset_22k.sqlite` re-parse to exactly the stored group claims.
5. All **21,751** clips, merged and post-processed, give exactly the stored `claims_json` and post-processor log.
6. The whole runner was run on 30 dataset clips with the API replaced by the stored replies: seeding, workers, DB and
   export. Its claims file equals the dataset's `claims_json`.

`test_offline.py` tests this folder on its own:
- the prompt hash;
- schema accept and reject;
- the parser's normalisations;
- one fixture per post-processor rule;
- input files (JSONL / JSON / CSV, duplicates, several captioners, empty descriptions, the 300-word cut, changed
  descriptions);
- that unfinished clips are left out of the export.

## Files

| Path | What |
|---|---|
| `convert.py` | CLI: flags → `pipeline.config.Config` → `pipeline.runner.main` |
| `config.toml` | Settings. `[model]` and below are copied unchanged from `updated_dataset/config.toml`; `[paths]` and `[input]` are this folder's own. |
| `converter/__init__.py` | `FROZEN`: the converter fingerprint every run checks |
| `converter/prompts/v7/` | The converter prompt. `CHANGES.md` is its history and is not sent. |
| `converter/schema/` | `atoms_v3.json` (source of truth), `ATOMS.md`, the JSON schemas, an example |
| `converter/schema.py` | Pydantic claim models and the `response_format` schema (api-3) |
| `converter/parse.py` | Reply → validated claims |
| `converter/prompt.py` | The 5 static system prompts plus the per-description user message |
| `converter/postprocess.py` | pp-3 |
| `converter/calib/evaluate.py` | eval-5 per-clip metrics; post-processor helpers |
| `pipeline/` | The dataset runner (`updated_dataset/pipeline`) with only input and output changed: `client.py` (request, retries, adaptive concurrency), `runner.py`, `state.py` (SQLite, input reading, export), `config.py`, `report.py` |
| `tools/verify_same_as_dataset.py` | The identity proof above |
| `tools/test_offline.py` | Offline tests |
| `examples/preds_example.jsonl` | A 3-line example input, including one empty description |

Where each file comes from:
- copied unchanged: the prompt, `atoms_v3.json`, `evaluate.py`, and the code of `schema.py`, `parse.py`,
  `postprocess.py`, `client.py` and `runner.py`; only import paths were adjusted;
- new: reading the prediction file, the 300-word cut, the export, the `FROZEN` check and the tools.

**Not in this folder:** the scorer that compares a captioner's claims with the ground-truth claims of the same clip.
This folder produces the captioner side of that comparison, in the ground truth's format.
