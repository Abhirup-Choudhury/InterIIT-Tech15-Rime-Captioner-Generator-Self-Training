# Generator evaluator: setup and running

Scores generated Hindi / Tamil audio the way Rime scores Track 2 (instruction relevance, intelligibility, speaker
diversity, naturalness proxies). Design: `SPEC.md`. Milestones: `TASK.md`. Run every command from this folder
(`generator_eval/`), with the venv active.

## 1. Install

Python 3.11. The Rime projects share one venv, `../venv`.

```bash
python3.11 -m venv ../venv            # only if it does not exist yet
source ../venv/bin/activate
```

**CPU machine:**
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

**GPU machine** (CUDA): install the CUDA builds of torch / torchaudio first (pick the index for your CUDA version
on pytorch.org), then the rest, then swap onnxruntime for its GPU build (otherwise IndicConformer silently runs on
CPU):
```bash
pip install torch==2.11.0 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip uninstall -y onnxruntime && pip install onnxruntime-gpu==1.20.2
```

**Offline machine** (slow internet): on a machine with internet, download the wheels for the target machine, copy
the folder, install from it:
```bash
pip download -r requirements.txt -d wheels/ --extra-index-url https://download.pytorch.org/whl/cpu
# on the target:  pip install --no-index --find-links wheels/ -r requirements.txt
```

Check: `pytest` must pass (110 tests, about 20 s; no network, no models needed).

## 2. Models (`models/`, about 2.9 GB)

All models are stored as plain files in `generator_eval/models/`, at pinned revisions, so the folder can be copied to a
USB stick and to another machine. Nothing is read from the Hugging Face cache.

| Folder | Model | Size | Used for |
|---|---|---|---|
| `models/indic-conformer-600m-multilingual/` | `ai4bharat/indic-conformer-600m-multilingual` | 2.4 GB | CER (ASR) |
| `models/spkrec-ecapa-voxceleb/` | `speechbrain/spkrec-ecapa-voxceleb` | 86 MB | speaker diversity |
| `models/mHuBERT-147/` | `utter-project/mHuBERT-147` (3 files only) | 361 MB | naturalness features |
| `models/Qwen2.5-Omni-7B/` | `Qwen/Qwen2.5-Omni-7B` (thinker used; ~9B params, ~18 GB on the GPU in bf16) | ~22 GB | **local judge + convert LLM** (replaces OpenRouter) |

Download once, on a machine with internet:
```bash
python -m scripts.fetch_models                 # all three
python -m scripts.fetch_models --only ecapa    # or one: indicconformer | ecapa | mhubert | judge
```
IndicConformer is gated: log in on huggingface.co, accept its terms on the model page, and make sure this machine
has your token (`hf auth login`, or the token file `~/.cache/huggingface/token`). The other two are public.

On the evaluation machine, copy `models/` into `generator_eval/` (or anywhere, and set `GENEVAL_MODELS_DIR`). Then add
`HF_HUB_OFFLINE=1` to the environment so nothing tries the network. The model code picks CUDA when available, else
CPU. `proxy_v1.npz` (round vs round) is read from `../dune/artifacts/models/`.

## 3. Paths and keys

Paths are constants in `core/settings.py`, each overridable by an environment variable:

| Setting | Environment variable | What | Default |
|---|---|---|---|
| `DB_PATH` | `GENEVAL_DB` | `training_dataset.sqlite` (read-only) | not set |
| `DATASET_DIR` | `GENEVAL_DATASET_DIR` | root holding `part*/rime_nb*/parts/*.parquet` (ground-truth audio) | not set |
| `RUN_DIR` | `GENEVAL_RUN_DIR` | root of generated runs (informational; commands take `--run-dir`) | not set |
| `CACHE_DIR` | `GENEVAL_CACHE_DIR` | caches, claims store, self-check, references, pilot | `generator_eval/cache` |
| `MODELS_DIR` | `GENEVAL_MODELS_DIR` | the models of section 2 | `generator_eval/models` |
| `DUNE_DIR` | `GENEVAL_DUNE_DIR` | `../dune` (pinned proxy code and `proxy_v1.npz`) | `../dune` |

```bash
export GENEVAL_DB=/data/rime/training_dataset.sqlite
export GENEVAL_DATASET_DIR=/data/rime/dataset
```

**Local LLM (default).** The judge and convert calls run on this machine (`core/local_llm.py`): no key, no network,
no cost. Choose the model with `GENEVAL_LOCAL_LLM` (`Qwen/Qwen2.5-Omni-7B`, default, or `Qwen/Qwen2-Audio-7B-Instruct`),
pin it with `GENEVAL_LOCAL_LLM_REVISION=<commit>`, and switch back to the hosted calls with `GENEVAL_LLM_BACKEND=openrouter`.
It needs about 18 GB of GPU memory, so run it on a card that is not training the generator at the same time.
Because the judge is a different, smaller model than the one in the old results, **re-run `scripts.pilot` before
trusting any number** (HOW_IT_WORKS.md §11.4, §13); cached replies of the other model are never reused (the model id is in the cache key).

**OpenRouter key** (hosted backend only): put it in `generator_eval/.env`
```
OPENROUTER_API_KEY=sk-or-v1-...
```
or export `OPENROUTER_API_KEY`. Keep `.env` out of git.

Every command first checks the SHA-256 pins of the reused code (`vendors/describe_clip.py`, `proxy/*.py`,
`proxy_v1.npz`) and refuses to run if one changed.

## 4. What to run, in order

### 4.1 Ground-truth self-check (no generator, no LLM, free)
Checks every clip's own claims against its stored measurements (run A) and after a 16 → 24 → 16 kHz round trip
(run B). Shows which tolerances are too tight and which claims the descriptions get wrong.
```bash
python cli.py selfcheck --language hindi --n 500      # --skip-b: run A only (no audio needed)
python cli.py selfcheck --language tamil --n 500
```
Output: `cache/selfcheck/selfcheck_{claims,atomic,clips}.csv`. In `selfcheck_atomic.csv`, a low `met_rate_a`
means the descriptions misreport that atomic; a high `pass_a_fail_b` means its tolerance is too tight. Tolerances
are in `core/settings.py` (`TOL`).

### 4.2 Judge pilot (LLM, about $0.15)
25 ground-truth clips judged twice. Prints cost and tokens per call, failures, agreement between the two passes,
and the judge's answers on the clips' own claims. Changes nothing.
```bash
python -m scripts.pilot --language hindi            # --clips N to change the number of clips
```
Its cost per call is what `estimate` uses afterwards. Budget: `PILOT_BUDGET_USD` in `core/settings.py`.

### 4.3 Naturalness references (models, no LLM)
One frozen reference per language: real clips' DSP features, mHuBERT embeddings and tags. Build it on the same device
type (CPU or GPU) you will evaluate on; the mHuBERT column is skipped when they differ.
```bash
python cli.py reference --language hindi --n 1000 --include eval_set.txt
python cli.py reference --language tamil --n 1000 --include eval_set.txt
```
`--include` puts the eval clips into the reference (one clip_id per line). Rebuilding needs `--force` (every round
must be scored against the same reference; its hash is in every report).

### 4.4 Generated audio: the run folder
The generator team writes:
```
runs/<run_id>/<clip_id>/0.wav … <K-1>.wav       K = 1 (train mode) or 10 (eval mode); 24 kHz or more
```
Items are the clip folders (database clips), or a list (`--items eval_set.txt`), or, for descriptions without a
database row, `--jsonl items.jsonl` with one `{"item_id", "language", "text", "description"}` per line (their
folders are named by `item_id`). Samples below 24 kHz are rejected (recorded, not scored); over 30 s is a warning.

### 4.5 Estimate (free), then run
```bash
python cli.py estimate --run-dir runs/r1 --profile dev
python cli.py run      --run-dir runs/r1 --mode eval --profile dev --ckpt-hash <generator checkpoint hash>
```

| Option | Meaning |
|---|---|
| `--mode train` / `eval` | K = 1 / K ≥ 2 (checked against the folder); diversity only in eval |
| `--profile smoke` | first 20 items, 1 sample per item judged, LLM budget $0.05 |
| `--profile dev` | all items, 2 samples per item judged (same positions every round; the others take their judge checks from these, see HOW_IT_WORKS.md §4.5), $1 (≈ $0.40 expected for 500 items) |
| `--profile full` | all items, every sample judged, no cap (set one after the pilot) |
| `--budget USD` | LLM budget for this run instead of the profile's |
| `--limit N` | score at most N items (`--limit 1`: one item end to end). Default: `ITEM_LIMIT` in `core/settings.py` (`None` = all) |
| `--items FILE` / `--jsonl FILE` | which items (default: every clip folder in the run) |

Profiles are in `core/settings.py` (`PROFILES`). Only judge (and convert) calls cost money; measurements, CER,
embeddings and naturalness are free. Everything expensive is cached in `CACHE_DIR`, so re-running is cheap: paid
replies are never requested twice.

**If the LLM budget runs out** (or the OpenRouter account has no credits): the LLM is switched off for the rest of
the run, everything else is still computed and stored, the unsent judge checks are `met = null` ("budget
exhausted"), and the run is marked `"status": "incomplete"`. Re-run with a larger `--budget`: cached replies are
free, only the missing calls are sent.

### 4.6 Re-score and compare (free, no audio or models)
```bash
python cli.py rescore --run runs/r1                    # scores and reports again from the stored tables
python cli.py compare --run runs/r2 --against runs/r1  # round vs round (proxy_v1) and per-item differences
```
`rescore` after changing a scoring setting (pass rules, headline diversity) needs no audio, model or LLM.

## 5. Outputs: `runs/<run_id>/results/`

The record of the run (SPEC 12.1); scores are computed from it alone.

| File | What |
|---|---|
| `run_report.json` | status, points, headline numbers (relevance pess / opt with and without fixed checks, CER, all diversity variants), LLM usage, pins, reference hashes |
| `manifest.json` | git commit, pins, model revisions, prompt versions, library versions, every setting, device, timings |
| `checks.parquet` | one row per check: met (true / false / null), target, measured, route, note (judge's reason), cached |
| `samples.parquet` / `items.parquet` / `inputs.parquet` | per sample (transcript, CER, shares, passes), per item (tags, mean CER, diversity), per wav (SHA-256, rate) |
| `measurements.jsonl` / `features.npz` / `llm_raw.jsonl` | full `analyse()` dicts; DSP, mHuBERT and ECAPA vectors; every LLM call |
| `weak_areas.csv` | per atomic claim type: checks, failed, met rate, example clips, most failed first: what to fix next |
| `per_atomic.csv`, `naturalness_by_tag.csv`, `rejected.csv` | per-atomic rates; naturalness distance vs the real-vs-real floor per tag; rejected samples |
| `compare_<run>/` | after `compare`: `round_vs_round.csv`, `compare_items.csv`, `compare.json` |

Open the tables with pandas: `pd.read_parquet("runs/r1/results/checks.parquet")`.

## 6. Parallelism

Set in `core/settings.py`; results never depend on them (a test runs 1 worker against many and compares every
table):

| Setting | Default | What runs in parallel |
|---|---|---|
| `LLM_WORKERS` | 16 | judge calls (threads; each has its own OpenRouter session). They start as soon as a sample's CER is known and overlap the model work. Raise towards 30–50 once the pilot shows no rate limiting (`describe_clip` backs off on HTTP 429). |
| `CPU_WORKERS` | cores − 1 | `analyse()` measurements (processes) in `run` and the self-check's run B; naturalness floor draws |
| `FLOOR_CHUNKS` | 16 | the floor's 200 draws are split into this many seeded chunks, so they are the same for any worker count |

The LLM budget is safe in parallel: each call reserves its estimated cost before it is sent, and waits rather than
overshoots. The models (IndicConformer, ECAPA, mHuBERT) run one clip at a time on the main thread. The naturalness
floor is cached in `cache/floors/`: a later round with the same reference, eval set and sample count pays nothing.
Process pools use fork (Linux).

## 7. Notes

- Naturalness points are `null` by design (Rime's CMOS needs listeners); the proxies are in `naturalness_by_tag.csv`
  and `compare`.
- `describe_clip.py` prints every LLM request and reply to the terminal; that is its own logging.
- The first ASR call loads IndicConformer (about 25 s on CPU); later clips take about 0.2 s per second of audio on
  CPU.
