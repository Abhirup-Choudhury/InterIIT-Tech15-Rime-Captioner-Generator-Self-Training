# Generator Evaluator: how it works, and how far to trust it

## 1. What Rime scores and what we copy

Track 2, generation part of the PS. The generator gets *text + a free-form English description* and returns audio
at ≥ 24 kHz. Rime makes 10 samples per description and scores them:

| Measure | Points | How Rime does it | How we approximate it | How close |
| --- | --- | --- | --- | --- |
| Instruction relevance | 5 | Rime turns the description into checks. 3 listeners mark each check met or not met, majority decides. Points = 5 × share met. | The description becomes **atomic claims**. Each claim is decided by **DSP measurement** (≈ 66 %), an **audio-LLM judge** (≈ 30 %) or **ASR** (≈ 4 %). Points = 5 × share met. | Medium. The DSP part is solid (§11). The judge part is not validated yet. |
| Naturalness (CMOS) | 2 | Blind CMOS against other teams' outputs. | **No points.** Two diagnostics: DSP + mHuBERT Wasserstein distance to real speech per tag (generated vs real), and `proxy_v1` for round vs round (generated vs generated). | Not comparable to Rime's points. The diagnostics show direction (§7). |
| Speaker diversity | 2 | Count distinct speakers among the samples that **pass relevance**, with a fixed SV model at its standard threshold. Points = 2 × mean count ÷ 10. | ECAPA-TDNN (SpeechBrain) at threshold 0.25, clustered. Only samples that pass relevance count. | Medium. Rime's SV model and its pass rule are not published. |
| Intelligibility | 1 | IndicConformer CER against native-script text. Points = 1 − CER, floored at 0. | **The same model** (`ai4bharat/indic-conformer-600m-multilingual`), CTC decoding. | High. Only the text normalisation may differ. |

Rime also runs "fixed checks for natural speech" on every output: no artefacts, one consistent voice, natural
timing, events that sound real. We compute them too, and every headline number is reported **with and without**
them, because the PS does not say whether they count in the 5 relevance points.

---

## 2. Inputs

### 2.1 The dataset

93,927 clips (46,236 Hindi, 47,691 Tamil, 199 h), all `status = 'done'`. Tables: `training_clips`, `segments`,
`pauses`. The evaluator reads only `training_clips`. The columns it uses:

| Column | Used for |
| --- | --- |
| `clip_id`, `language`, `part` | identity; `part` locates the parquet audio |
| `transcript` | the text to say. Bracket tags are removed (`data.reference_text`). It is the CER reference. |
| `description` | the instruction (cut at 300 words, as the PS says) |
| `claims_json` | the description already split into atomic claims, so no LLM call is needed |
| `measure_json` | the stored `describe_clip.analyse()` output for the real clip (self-check, §11) |
| `gender`, `age_group`, `scenario`, `channel`, `background`, `room`, `clipped` | **tags** for per-group reports |

How a row was made (by `vendors/describe_clip.py`, which we reuse and never edit):

```text
real audio ──analyse()──► measure_json ──► facts_text ──describe LLM (Qwen3.8 Omni Flash, hears the audio)──► description
                                                                                                              │
                                                       claims_json ◄──convert LLM (Qwen3.7 Flash, text only)──┘
```

Example (`hi_indicvoices_02ecfe2b66667865`, 5.4 s):

> *Read sentence, Hindi, 5.4 s. A woman in her fifties reading a prompt aloud, median pitch about 214 Hz with a
> narrow range of 2.9 semitones, clear modal voice, relaxed and steady. One continuous breath group from 0.0–5.4 s
> with no pauses of 200 ms or more; the contour is level throughout, pace about 6.3 syllables a second, abrupt
> onset at 0.0 s. Wideband channel with mixed background noise clearly audible under the voice …*

becomes 17 atomics, for example:

```text
speaker  speech_mode       "read sentence"
speaker  speaker_age_range "fifties"         value 50-59  years
source   voice_quality     "clear modal"
pitch    median_f0         "median pitch"    value 214    Hz
pitch    pitch_range       "narrow range"    value 2.9    st
timing   speaking_rate     "pace"            value 6.3    syll_per_s
morph.   onset_type        "abrupt onset"    @0.0
```

Each atomic has `item_type` (one of the 13 PS item types) and `atomic_id` (one of about 130 ids in
`describe_clip.ATOMIC_REGISTRY`), plus `label`, `value`, `unit`, `start`, `end`. On average a description has
≈ 24 atomics (median 21–22).

### 2.2 The generated audio (the run folder)

The evaluator **does not run the generator**. It scores a folder that the generator team writes:

```text
runs/<run_id>/<clip_id>/0.wav, 1.wav, … (K-1).wav
```

- `--mode train`: K = 1 (cheap, used while training). `--mode eval`: K ≥ 2 (use 10, as Rime does).
- Every item must have the same K, or the run refuses to start.
- Samples below 24 kHz are **rejected**: recorded in `rejected.csv`, not scored. Samples over 30 s get a warning.
- Audio is read at its native rate, downmixed to mono and resampled to a 16 kHz copy for all measurements.

### 2.3 Which items

- Default: every `<clip_id>` folder in the run, looked up in the database.
- `--items eval_set.txt`: a list of clip_ids.
- `--jsonl items.jsonl`: descriptions **without a database row**, such as the 30 descriptions per language that
  other teams write for the final evaluation. One `{"item_id", "language", "text", "description"}` per line. These
  items have no `claims_json`, so one **convert** LLM call splits the description into claims. The result is stored
  and never requested twice.

---

## 3. The pipeline, end to end

`python cli.py run --run-dir runs/r1 --mode eval --profile dev` → `scoring/report.py: run()`:

```text
0. check_pins()           SHA-256 of describe_clip.py, proxy/*.py and proxy_v1.npz. Any change: refuse to run.
1. items  (sequential)    claims: claims_json, else claims store, else 1 convert call  → flatten to atomics
                          tags: from the DB row, or from the claims for JSONL items
                          inputs: every k.wav, its SHA-256, sample rate, duration; reject < 24 kHz
2. measure (CPU_WORKERS processes)
                          describe_clip.analyse(y16k, native_sr, text) per wav, cached on disk
                          → pitch, segments, pauses, rate, loudness, channel, noise, room, clipping …
3. models  (main thread, one clip at a time; judge calls in LLM_WORKERS threads, overlapping)
          per sample:     IndicConformer transcript → CER → broken?
                          every atomic → check(): dsp decided now / asr from CER / judge → queued
                          judge call submitted (if the sample is not broken and the profile judges this k)
                          mHuBERT + DSP naturalness features, ECAPA embedding
          then:           wait for each judge reply → fill judge checks → 4 fixed checks
4. write tables           inputs / checks / samples / items .parquet, measurements.jsonl, features.npz,
                          naturalness_by_tag.csv, manifest.json
5. rescore()              computes every score from the stored tables only → run_report.json, CSVs
```

Step 5 needs no audio, models or LLM. `python cli.py rescore --run runs/r1` repeats it after a change to a scoring
setting (pass rule, diversity variant), free.

Results never depend on the number of workers. A test runs with 1 worker and with many and compares every table.

---

## 4. Instruction relevance (5 points)

### 4.1 Claims → atomics (`relevance/claims.py`)

`flatten(claims_json)` gives one dict per atomic. Exact duplicates (same `atomic_id`, label, value, start, end) are
merged. Nothing else is merged. Each atomic gets a `check_id` such as `007.median_f0`.

### 4.2 Routing (`relevance/checks.py: ROUTE`)

Each `atomic_id` has a fixed route:

| Route | Decided by | Examples |
| --- | --- | --- |
| **dsp** | a Python checker on the `analyse()` measurements | median_f0, pitch_range, pitch_rise/fall, contour, phrase-end intonation, onset type, speaking rate, rate change, pauses (presence, location, duration, count), breath groups, duration, loudness level/stability, channel/bandwidth/cut-off, noise floor, hiss, clipping, muffling, reverb presence/strength/decay, room size, steady hum/hiss, silence |
| **judge** | the audio LLM | gender, age, accent, speaker count, speech mode, voice quality (breathy, creaky, falsetto …), glottal cut, staccato, pitch jump/variability, rhythm, events (laughs …), environmental sounds, mic type, codec, distortion, room type, distance, **all** coupling / addressee / subtext / change |
| **asr** | the CER | `language` (met unless the sample is broken) |
| **fixed** | flags + judge | the four natural-speech checks (§4.6) |

Measured share of atomics per route on 3,000 clips per language:

| | dsp | judge | asr |
| --- | --- | --- | --- |
| Hindi | 66.3 % | 29.6 % | 4.0 % |
| Tamil | 65.4 % | 30.4 % | 4.2 % |

By item type: timing, pitch, morphology, channel and space are almost 100 % DSP. Speaker is 75 % judge. Source is
about half and half. Other sounds is 92 % judge. Addressee, subtext, coupling, change and event are 100 % judge.

### 4.3 DSP checkers

A checker reads the atomic's label, value and unit and compares them to a measurement within a tolerance from
`core/settings.py: TOL`. Main rules:

- **Timed claims** (`start`/`end`) are matched to the analysed segment or pause that overlaps the span **widened by
  0.25 s on each side**, the PS rule. If nothing is there: not met ("no speech at that time").
- **Numbers** must fall within a tolerance: f0 ± 10 %, pitch range ± 1.5 st, rate ± 20 %, pause ± max(100 ms,
  25 %), duration ± 10 %, cut-off ± 0.4 kHz, noise floor ± 6 dB, reverb decay ± 40 %, counts ± 1.
- **Directions** come from label words: "rise" / "fall" / "level", "quieter" / "louder", "abrupt" / "soft".
  A rise or fall must move at least 1 st.
- **Negations** ("no pauses", "without reverb") flip the result.
- **Known faults of the converter** are corrected here, not in `describe_clip.py`. Pitch moves written in "Hz" below
  24 are read as semitones. A `rate_change` in "pct" between 1 and 15 is read as syllables per second. A cut-off of
  "4.2" Hz means 4.2 kHz.
- `analyse()` keeps only the first 10 segments and pauses. A claim beyond them is **undecided**.
- If a claim cannot be decided (unknown label wording, missing measurement, unusable unit), the result is
  `met = None`, with the reason in `note`. **It never guesses.**
- Two dsp ids hand over to the judge when the measurement cannot decide them: a steady background that is neither
  hum nor hiss, and timed silence.

### 4.4 The judge (`relevance/judge.py`, `prompts/judge_v1.txt`)

**One call per judged sample**, not one per check. The call carries:

- the system prompt: a static "careful listener" prompt with the 13 item types, the 10 PS terms, the 0.25 s
  widening rule, and "absence statements are met when absent";
- the 16 kHz audio (base64 WAV);
- the text and the judge-routed checks of that sample as JSON (`id, item_type, atomic_id, label, value, unit,
  start, end`). **Never** our measurements, so the judge cannot copy the DSP;
- the four fixed questions.

Reply: `{"checks": [{"id", "answer": "yes"|"no"|"cannot_tell", "why"}]}`. yes → met, no → not met, cannot_tell
→ `None`. A missing or unreadable answer, or a failed call, → `None` with a note.

**Local backend (default now).** `settings.LLM_BACKEND = "local"`: the call goes to `core/local_llm.py`, which runs
`Qwen/Qwen2.5-Omni-7B` (thinker only, bf16, greedy) on this machine. Same prompt, same JSON reply, same cache and
parsing; cost 0, so there is no budget and `status` is never `incomplete` because of money. A truncated reply keeps
its complete entries and the rest become `judge gave no answer` (undecided, never a guess). Everything below about
Qwen3.8 Omni Flash describes the old hosted judge. **The 8B judge is weaker and its accuracy is unmeasured: run the
pilot and compare its answers on real clips before trusting the judge-routed ~30 % of checks.** Pass-to-pass
agreement in the pilot is trivially ~100 % locally (greedy decoding), so read the "judge on the clips' own claims"
yes-rate instead (real clips should be mostly "yes").

*Hosted backend only:* the model is whatever `describe_clip.REQUEST` says. `"judge"` has no entry there, so `call()` falls back to the
`describe` settings: **`qwen/qwen3.8-omni-flash`** via OpenRouter, Alibaba provider only, reasoning off. That is the
**same model that wrote the dataset's descriptions**, which matters in §11 and §12.

**Broken samples** (§5) are not sent. Their judge checks are *not met*. **Profiles** decide how many samples of
each description are judged: `smoke` 1 (first 20 items), `dev` **2**, `full` all. Which ones is fixed by a hash of
the item id (`report.judged_samples`), so every round judges the same sample positions and rounds compare
like for like. In `checks.parquet`, the judge checks of an unjudged sample stay `None` ("not judged (profile)").
The scores then fill them in from the judged siblings (§4.5).

### 4.5 The shares: estimated, pessimistic, optimistic (`scoring/score.py`)

Judging all 10 samples of 500 descriptions is 5,000 calls per run. The budget does not allow that every time, so
`dev` judges 2 per description and estimates the rest:

- **share_est** (behind the points, and behind the diversity pass rule). Every measured check (DSP, ASR, the
  artefact and pause flags) is decided on the sample's **own** audio. A judge check, or a fixed check that waits on
  the judge, of an **unjudged** sample takes the **mean result of the same check in the judged samples of the same
  description**. Same description, so the same checks. If that description has no usable judged sample (rejected or
  broken), it takes the mean of that atomic_id over the run's judged samples. Anything else undecided counts as a
  fail. When every sample is judged (`full`), share_est = share_pess exactly.
- **share_pess** = met ÷ all checks, undecided = fail, with no filling in. Under `dev` it is pulled down by the
  unjudged samples. This is the old headline: a perfect generator got ≈ 3.9 / 5 under the old `dev`.
- **share_opt** = met ÷ decided checks.

What filling in assumes: the 8 unjudged siblings get the judge's perceptual checks right about as often as the 2
judged ones. The weak spot is speaker-identity checks (gender, age, voice quality) when the voice varies from sample
to sample. The measured pitch checks (median f0, pitch level and range are present in nearly every description) still
catch a sibling far off in pitch on its own audio. **`sibling_agreement`** in `run_report.json` measures the
assumption on every `dev` run: how often the 2 judged siblings agree check by check. Near 1: copying is safe. Low:
judge more samples, or use `full` for that round. `judged_fraction` says how much was actually judged. Relevance is **pooled over
all checks of all samples**, so one long description weighs more than a short one. The PS says "share of checks
met", which reads the same way.

### 4.6 Fixed natural-speech checks (`relevance/fixed.py`)

| Check | Tool flags (fire = fail) | Judge question |
| --- | --- | --- |
| `no_artefacts` | clipping (not requested), an exact-zero run > 300 ms inside speech, truncation (CER of the last 2 words > 0.5) | glitches, robotic sound, garbled or repeated words, cut-off? |
| `one_voice` | none (dropped if the description asks for more than 1 speaker) | same person throughout? |
| `natural_timing` | an internal pause > 2 s that no claim asks for | natural timing? |
| `events_real` | none (only when the description asks for an event or sound) | events sound real? |

A check is not met if any flag fires or the judge says no. It is met only if every flag is clear **and** the judge
says yes. Otherwise it is `None`. **Something the description asks for is never an artefact.** A clipping claim
turns the clipping flag off, a requested pause the long-pause flag, and so on.

---

## 5. Intelligibility (1 point)

`metrics/cer.py`:

1. IndicConformer-600M multilingual, loaded from `models/` with its pinned `model_onnx.py`, language `hi`/`ta`,
   **CTC** decoding. Transcripts are cached by audio + language + revision.
2. Normalisation, applied to both texts: Unicode NFC, every Unicode punctuation character removed, whitespace
   collapsed, Latin letters lowercased.
3. `jiwer.cer`. An empty hypothesis gives CER 1.0. An empty reference gives `None`.
4. **Broken sample**: CER > 0.6, or less than 0.3 s of speech. Broken samples are not judged (§4.4).
5. Item CER = mean over its samples. Headline = mean over items. Points = max(0, 1 − CER).

Possible differences from Rime: CTC vs RNNT decoding, and Rime's own normalisation. Run IndicConformer on real
clips once (§12) to get our CER floor: the CER that perfect speech would still get.

---

## 6. Speaker diversity (2 points)

`metrics/diversity.py`, eval mode only:

1. One ECAPA-TDNN embedding per sample (`speechbrain/spkrec-ecapa-voxceleb`, whole clip, not normalised, as
   SpeechBrain's `verify_batch` uses it).
2. Keep the samples that **pass relevance**. Two pass rules are computed: `strict` (share_est = 1.0) and `0.8`
   (share_est ≥ 0.8). share_est is §4.5: each sample's own measured checks, plus judge results from its judged
   siblings.
3. Cluster the kept embeddings with cosine distance cut at 1 − 0.25 (SpeechBrain's default same-speaker
   threshold), with two linkages: **single** (connected components, the fewest speakers) and **complete** (the
   most speakers).
4. Points = 2 × count ÷ 10 (the PS formula). A `_minus1` variant, 2 × (count − 1) ÷ (K − 1), shows "one voice
   = 0" directly.

Headline = (complete, 0.8), set in `HEADLINE_DIVERSITY` (it was (single, 0.8) until 2026-11-28). All 8 variants are
in `run_report.json`.

Why complete: the PS ("count the distinct speakers … at the standard same-speaker threshold") does not say how the
pairwise same/different decisions become a count. On 500 real eval_500 clips, different speakers pass ECAPA's 0.25
threshold in 49 % of pairs, so single linkage chains 10 genuinely different speakers into 1.43 on average. Complete
linkage gives 4.67 (WavLM-SV at 0.86: 1.80 vs 4.32). Single linkage would make diversity nearly unreachable even for
real people. Run reports written before the switch still carry single-linkage points until `cli.py rescore`, but
every paired bootstrap computed from the tables after it uses complete.

All 10 samples count towards diversity under every profile. (Before the §4.5 change, `dev` dropped the unjudged
samples and capped the count at 3.) A test checks that `dev` and `full` give the same points when the judge answers
alike for all samples.

---

## 7. Naturalness (2 points, not scored: diagnostics only)

Rime's CMOS compares us with the other teams' outputs for the same description. We do not have those outputs, and
no proxy we have converts reliably into that CMOS, so `points.naturalness` is `null` **by decision**. Each proxy is
used only where it was shown to work, and writes its own file:

| Question | Proxy | Why this one | Output |
|---|---|---|---|
| Generated speech vs **real** speech (how far is round N from real speech?) | DSP + mHuBERT Wasserstein against a frozen real reference, per tag (§7.1) | No learned judgment involved. It is a distance to real data, with a real-vs-real floor at the same n. | `naturalness_by_tag.csv` in every run |
| Generated vs **generated** (is a later round better than an earlier one?) | `proxy_v1.npz` (§7.2) | Validated on synthetic-vs-synthetic pairs (MANGO). | `compare_<run>/` after `cli.py compare` |

**Do not use `proxy_v1` against real speech, or to make points.** On synthetic-vs-real pairs it scored about **15 %
accuracy**, worse than chance: it systematically prefers TTS over real speech (the Hindi anchors in
`dune/runs/mango_report/alpha_fits.csv` show the same). Its absolute CMOS calibration (`alpha`, 7 anchors,
"exploratory") is weak too. Turning it into points against round 0 was tried and reverted on 2026-11-07.

**7.1 Distance to real speech, per tag** (`naturalness_by_tag.csv`). Done once per language:
`python cli.py reference --language hindi --n 1000` freezes about 1,000 real clips (30 DSP features + mHuBERT-147
embeddings + tags) into `cache/reference_<lang>.npz`. Per run, for each tag (`gender=female`, `channel=narrowband`,
`room=reverberant` …):

- Wasserstein distance between the generated clips and the real clips with that tag (z-scored, from
  `dune/proxy/distance.py`);
- a **floor**: the same distance for *n real clips* drawn 200 times against the rest. `ratio = distance / floor
  median`. ≈ 1 means indistinguishable from real speech at this sample size. `p_floor` is the share of real draws
  at least as far away;
- the top 3 DSP features that differ most, with direction ("pitch range: lower").

Needs at least 20 samples per tag (`N_MIN`). The run's own clips are kept out of the floor draws.

**7.2 Round vs round** (`python cli.py compare --run runs/r2 --against runs/r1`). `dune/artifacts/models/proxy_v1.npz`
is a linear preference model trained on public human naturalness judgments (SpeechArenaBench, MANGO). It gives
P(round B beats round A) per description and per tag, and a predicted CMOS. Its own validation
(`dune/runs/mango_report`): leave-one-system-out pairwise accuracy is **61 % (hi) / 68 % (ta)**, and **system
ranking Spearman is 0.96**. Use it to rank whole rounds against each other. Do not use it on single clips, and never
against real speech (≈ 15 % accuracy there; see above).

---

## 8. Scores and output files

`runs/<run_id>/results/`:

| File | Read it for |
| --- | --- |
| `run_report.json` | the four points (naturalness `null`), every headline (relevance est / pess / opt × with/without fixed, judged_fraction, sibling_agreement, CER, 8 diversity variants), LLM usage, status |
| `weak_areas.csv` | **start here.** Per atomic type: checks, failed, met rate, 3 example clips, most failed first. This is the list of what the generator should fix next. |
| `per_atomic.csv` | met rate pess/opt and undecided rate per (item_type, atomic_id, route) |
| `checks.parquet` | one row per check: met, target, measured, route, note (the judge's "why"), cached |
| `samples.parquet` / `items.parquet` | per sample: transcript, CER, shares, passes. Per item: tags, CER, diversity |
| `naturalness_by_tag.csv` | §7.1 |
| `manifest.json` | git commit, dirty flag, pins, model revisions, prompt versions, library versions, every setting, device, timings |
| `llm_raw.jsonl` | every LLM reply, without audio |
| `compare_<run>/` | after `compare`: round vs round + per-item relevance and CER differences |

`status: "incomplete"` means the LLM budget ran out. Everything else was still computed, and the unsent checks are
`None` ("budget exhausted"). Re-run with a larger `--budget`. Cached replies cost nothing.

---

## 9. Money, caching, reproducibility

- **All LLM traffic goes through `core/llm.py`**, which wraps `describe_clip.call` / `convert`. Every reply is
  cached in `cache/llm_cache.sqlite`, keyed by model + prompt version + audio SHA + payload. A cache hit sends
  nothing. Converted claims are stored in `cache/claims.sqlite`, keyed by description SHA + convert prompt version.
- **Budget**: each call reserves its estimated cost before it is sent, so parallel calls cannot overshoot. When the
  budget is used up, or OpenRouter says the account is out of credits, the LLM is switched off for the rest of the
  run. `cli.py estimate` prints the worst-case number of calls and their cost and spends nothing.
- Cost per judge call, from OpenRouter's prices (2026-11-07: omni-flash $0.15 / $0.47 per M tokens in / out) and
  our prompt sizes (~1.8k in, ~300 out): **about $0.0004**. Until a real call is cached, `estimate` uses $0.001: an
  upper bound, because a guess below the real cost would let parallel calls overshoot the budget. After that it
  uses the mean of the real calls.

  | Run (500 descriptions × 10 samples) | Judge calls | Expected cost | Runs on $10 |
  | --- | --- | --- | --- |
  | `dev` (2 judged per description) | 1,000 | ≈ $0.40 | ≈ 25 |
  | `full` (all judged) | 5,000 | ≈ $2.00 | ≈ 5 |

  Everything else (measurements, ASR, ECAPA, naturalness) is free: GPU time only.
- **Pins**: the reused code and `proxy_v1.npz` are pinned by SHA-256. Models are pinned by revision, and
  IndicConformer's loader code by SHA-256. `analyse()`, ASR, ECAPA and naturalness results are cached on disk, keyed
  by audio + pins/revisions, so a re-run is fast and gives the same result.

---

## 10. Keys and paths

**OpenRouter key** → `generator_eval/.env` (copy `.env.example`):

```text
OPENROUTER_API_KEY=sk-or-v1-...
```

Only `run` (judge, convert) and `scripts.pilot` need it. Tests, selfcheck, reference, estimate, rescore and compare
do not. An exported variable wins over the file.

**HF token**: needed only to *download* IndicConformer (gated) on a fresh machine with
`python -m scripts.fetch_models`. All three models are already in `generator_eval/models/`. Use `hf auth login` or
`export HF_TOKEN=...`. **It is not read from `.env`.**

**Paths**: export them in the shell. They are **not** read from `.env`, because settings are read at import time,
before `.env` is loaded:

```bash
export GENEVAL_DB=/path/to/training_dataset.sqlite   # every command except tests
export GENEVAL_DATASET_DIR=/path/to/parquet/root         # selfcheck run B, reference, pilot (real audio)
```

---

## 11. Is it any good? Evidence so far

What it needs to do: **rank generator checkpoints the way Rime would, and show where they fail.** It does not need
to hit Rime's absolute numbers. These are the facts we have. Everything below was measured on 2026-11-07 from the
database alone, no audio and no LLM, on 3,000 random clips per language (self-check) and 1,500 per language
(negative control).

### 11.1 Tests: 114 passed (≈ 20 s, no network, no models)

They cover every checker, the judge parsing (recorded replies), budget and cache, store and rescore round trip,
diversity counting, CER, pins, CLI, and that results are the same for any worker count.

### 11.2 Self-check: do real clips pass their own claims?

`python cli.py selfcheck --language … --n 3000 --skip-b` checks each real clip's DSP claims against its own stored
measurements.

| | DSP claims | undecided | met (of decided) | clip median share |
| --- | --- | --- | --- | --- |
| Hindi | 49,522 | 3.2 % | **98.2 %** | 1.00 (10th pct 0.91) |
| Tamil | 46,823 | 2.7 % | **98.1 %** | 1.00 (10th pct 0.90) |

(These numbers are after the `loudness_level` fix below. Before it, the met rates were 95.9 % / 96.8 %.)

So the claim parser, the routing and the tolerances agree with the facts the descriptions were written from.
**This is a consistency check, not a validity check.** The descriptions came from these same measurements, so high
agreement is expected. It shows that the checkers read claims correctly. It does not show that Praat measured
the audio correctly.

Atomics that fail on real audio, and would therefore punish a perfect generator:

| atomic | met on own audio (hi / ta) | Cause |
| --- | --- | --- |
| `loudness_level` | **fixed: 41 % / 44 % → 96 % / 91 %** (undecided 31 % → 20 %) | The checker used its own definition of "quieter" (≥ 3 dB below the median of the other phrases). It now uses the dataset's definition (`describe_clip.py:620`: below −8 dB vs the clip's loudest frames), with 1 dB of slack: `TOL["loudness_quieter_vs_loudest_db"] = -7`. A stated dB value is still not checked, because the facts never give one, so it has no defined reference. The remaining undecided claims are labels that are not about loudness ("relaxed", "no emphasis"). |
| `pitch_contour` | 85 % / 82 % | The "≥ half the segments move that way" rule is too strict for untimed contour claims. |
| `rate_change` | 88 % / 88 % (+25 % undecided) | Label wording is not understood, or the claim is untimed. |
| `pitch_rise` | 94 % / 93 % | Small value or tolerance mismatches. |

All other DSP atomics are at 97–100 %.

### 11.3 Negative control: can the checks tell audio apart?

This is the test that matters. Check clip A's claims against **clip B's** measurements. A good checker must fail
most of them.

| | own clip | random other clip | other clip with same gender + channel | clip-level AUC (own vs hard) |
| --- | --- | --- | --- | --- |
| Hindi | 98.1 % | 35.7 % | 39.1 % | **0.998** |
| Tamil | 98.2 % | 37.9 % | 42.2 % | **0.994** |

The DSP checks are strongly discriminative. The best separators are pause duration/location, pitch level / median
f0, pitch rise/fall, steady background, noise floor and onset. The weakest are `bandwidth_limitation` (same-channel
negatives pass 100 %, as expected), `phone_channel`, `loudness_stability` (71–77 % pass on a random clip), speaking
rate (68 %) and breath groups (63–71 %). Those checks are loose: a generator gets them almost free.

### 11.4 What is NOT validated (the honest list)

1. **The judge (≈ 30 % of checks, and part of all four fixed checks).** It has never been run on real audio: no
   key, and no parquet audio on the dev machine. We do not know its accuracy, its `cannot_tell` rate, or how much it
   agrees with itself between passes. `scripts/pilot.py` (25 clips judged twice, about $0.15) exists to measure
   this. It is the biggest unknown.
2. **Self-preference bias.** The judge is the same Qwen Omni model that wrote the descriptions. On real clips it
   will tend to agree with its own wording. On generated audio this bias matters less, but it remains.
3. **DSP measurements on synthetic audio.** Praat, the channel and room classifiers and the pause detector were
   built for real recordings. TTS artefacts (vocoder buzz, flat noise floors, digital silence between phrases) can
   push them into categories no real clip shows. Run B (16 → 24 → 16 kHz round trip) tests only resampling. No
   generated audio was available to test the rest.
4. **Tolerances against humans.** Every `TOL` value is a starting value. Nobody has checked whether "± 10 % f0"
   matches what Rime's listeners accept "by ear".
5. **Check granularity and balance.** Rime writes its own checks. Ours come from our converter: pitch + timing +
   morphology make up ≈ 48 % of all atomics, nearly all DSP. If Rime's rubric spreads checks more evenly across the
   13 types, our share is dominated by the easy, measurable types and will **over-estimate** relevance for a
   generator that gets prosody right but misses intent and events. Read `per_atomic.csv` by item type, not only the
   pooled share.
6. **Human-written eval descriptions.** The final items are other teams' descriptions, with rich prose, maybe
   fantastical. The convert prompt was built for our own dataset descriptions. How much it drops or misroutes on
   prose like the PS Appendix examples is unknown. Convert the 3 PS Appendix descriptions and read the claims once
   (§14).
7. **Diversity model.** Rime's "fixed SV model" is not named. If it is WavLM-base-plus-sv (as in Track 1), its
   threshold behaves differently from ECAPA at 0.25. Treat diversity as relative (round vs round), not absolute.
8. **No confidence intervals.** Rime reports bootstrap CIs over items. With ≈ 30–60 descriptions, a 0.2-point
   difference between rounds may be noise. (Bootstrap CIs were deliberately left out of scope; see §13.)

### 11.5 Verdict

- **Ranking checkpoints on the measurable part** (pitch, timing, channel, space, intelligibility): **yes, trust it.**
  This is ≈ 70 % of the checks. It discriminates (AUC 0.99) and it is deterministic and free to re-run.
- **Absolute relevance points**: an estimate with an unknown bias, probably optimistic (point 5 above). Report both
  pess and opt, and per item type.
- **The judge part**: unvalidated until the $0.15 pilot runs. Until then, compare checkpoints on the DSP + ASR
  share. `share_*_nofixed` and the dsp-route rows of `per_atomic.csv` give you this.
- **Diversity**: relative only. Under `dev`, read it next to `sibling_agreement`.
- **Naturalness**: no points. Wasserstein per tag for "how far from real speech", `compare` (proxy_v1) for "a later round
  vs round 1". Never proxy_v1 against real speech.

It is a sound B+ system: well engineered, reproducible, honest about what it cannot decide. It becomes A-grade
once the judge has numbers behind it and there is per-type reporting plus CIs (`loudness_level` is already fixed).

---

## 12. Using it to benchmark our own dataset

"Benchmark the dataset" can mean two different things. The evaluator covers them differently.

**A. Real audio as the ceiling for the generator (an "oracle generator").** Score the real clips through the same
pipeline. That gives the best relevance, CER and naturalness ratio a generator could get on these descriptions.
Every generator number should then be read as a fraction of this ceiling, the way Track 1 divides by the reference
value.

- The CER floor and DSP ceiling come almost for free. For the full pipeline (with the judge), write the real clips
  as a run folder: `<clip_id>/0.wav`, **upsampled to 24 kHz**, because 16 kHz wavs are rejected. No script for this
  exists yet (about 20 lines with `data.load_gt_audio` and `describe_clip._resample`). It needs `GENEVAL_DATASET_DIR`.
- Expect the DSP share near 96 % (§11.2). The judge share on real audio is unknown and is exactly what the pilot
  measures.

**B. How good are the dataset's descriptions (training-data quality)?** Here the evaluator is weaker:

- The DSP self-check is circular (§11.2). It can only catch descriptions that **contradict their own facts**, which
  is still useful: clips with a low `share_opt_a` in `selfcheck_clips.csv` are candidates to drop from training.
- The judge cannot fairly audit descriptions written by the same model (self-preference). For a real audit of the
  dataset you need a *different* listener: a second audio LLM, or a small human check of about 50 clips. Both are
  out of the current scope.
- `problems` and `describe_flags` in the DB (98.5 % of rows have at least one problem logged, mostly harmless:
  dropped code-written gender, long labels) are another free signal.

---

## 13. Should we add LLM triage or confidence scores?

Your captioner teammates want to ask the LLM 3 times and compute confidence. For **this** evaluator:

**Don't build it blind.** It only touches the ≈ 30 % judge-routed checks. Without a key and real audio you cannot
test whether it helps, and untested complexity a day before the deadline is a net loss.

**Decide with the pilot, the moment you have a key** (`python -m scripts.pilot --language hindi`, ≈ $0.15). It
already judges each clip twice and prints agreement between the two passes:

| Pass-to-pass agreement | Do |
| --- | --- |
| ≥ 90 % | Nothing. One call is enough. Variance is not your problem; bias (§11.4) is. |
| 75–90 % | Majority of 3 on judge checks only. This copies Rime's "3 listeners, majority". It is cheap to add: `judge_sample` already has a `repeat` argument that bypasses the cache, so it is 3 calls and a vote (≈ 15 lines). Cost × 3: a `dev` run goes from ≈ $0.40 to ≈ $1.20. |
| < 75 % | The judge is unreliable on those atomics. Re-route them to `None` (undecided) rather than vote noise. Look at which atomic_ids disagree in the pilot output. |

**Do not use verbalised confidence** ("how sure are you, 0–1"). Audio LLMs give poorly calibrated numbers. If you
need a confidence, use vote agreement across the 3 calls (3/3 vs 2/3).

Why the captioner side is different: the 10 description points are graded by a *fixed grader model*, an LLM, so
imitating it with LLM triage is close to what Rime does. The generation points are graded by *human listeners*, and
two-thirds of our checks are already deterministic DSP, so triage buys much less here.

Bootstrap CIs over items, on the other hand, are cheap (≈ 20 lines in `scoring/score.py`, no LLM) and directly
useful for "is a later round really better than an earlier one". They are currently on the "not to build" list. Worth reversing
if you have an hour.
