# INTEGRATION - optional converter backend and layout notes

In this package the frozen converter (../converter) converts descriptions BEFORE scoring, so
predictions arrive as claims and no converter backend is needed here. The notes below only matter if you want the
rubric to convert plain text itself (an external `converter_api` package), each behind one function. Run `python -m tests.run_all` after every step.

## 1. Merge layout
The layout mirrors the old one (`configs/ scoring/ data/ scripts/ tests/ diagnostics/`).
Module names that also exist in v2.0.1 (`scoring/matchers.py`, `rubric.py`, `judge.py`,
`pred_format.py`, `report.py`, `normalize.py`, `data/planted.py`, `scripts/build_gt.py`,
`score_all.py`, `check_preds.py`, `make_report.py`, `preflight.py`) are **v3 replacements**.
Older v2.0.1 versions are not included.
`prompts/extractor_prompt.py` (old fallback extractor) is retired: the calibrated converter replaces it.

## 2. Registry
Replace `schema/atoms_v3.json` with the team's registry (or point `BENCH_ATOMS_FILE` at it).
Required keys used by the code: `schema_version`, `api_schema_version`, `groups`, `claim_fields`,
`polarity_values`, `level_values`, `atoms.{name}.{group, values, unit, filled_by}`.
Then:
- `python -m scripts.gen_atoms_md` (ATOMS.md is generated; `test_config` fails if stale);
- check where 3.2 `emphasis` and `relaxed` live. If `emphasis` is not its own atom or has other
  values, change `ATOM_TYPE`/`OLD_LABEL_MAP` in `configs/rubric_config.py` only;
- `test_config.test_every_atom_has_a_type` tells you if a new atom has no parent type.

## 3. Truth data adapter
Implement `data/sources.adapt_team_rows()` (and a `--from-team` path in `scripts/build_gt.py` if you
prefer) mapping into the canonical clip format documented at the top of `data/sources.py`:
- A = stored Praat measurement (dataset `measure_json`, `segments`, `pauses`),
- B = `evaldata/dsp.jsonl` (team second pass),
- C = `diagnostics/dsp_measure.py` output (our pass from the wav),
- metadata: gender, age range, scenario (extempore/read/conversation), language,
- teacher: description text + converted claims per teacher run (`runs`), optional `second_model`.
Do not edit `gt.jsonl`/`dsp.jsonl`; write the canonical file to a new folder and set `BENCH_DATA_ROOT`.

## 4. Converter
`scoring/converter._call_converter_api()` looks for
`converter_api.run.convert_group(description, transcript, group, prompt_version) -> {"schema_version", "claims"}`
(also `converter_api.convert_group`, `converter_api.common.run.convert_group`). Point it at the real
entry point; nothing else changes. Validation uses `converter_api.common.schema.validate_claims` and
`json_schema` automatically when importable (built-in mirror otherwise).
Cache key = prompt version + API schema version + model + group + cut description + transcript.
For offline re-scores set `CONVERTER["backend"] = "cache_only"` after one full conversion run.
The prompt version comes from `CONVERTER["prompt_version"]` (default `v7`; OPEN item 6).

## 5. Judge
Optional model judge: `BENCH_JUDGE_BACKEND=hf`, `BENCH_JUDGE_MODEL=<local qwen3-8b folder>` (default judge: lexical, no model).
The `lexical` backend is a deterministic proxy for CI only; the report stamps which one ran.
Judge outputs are cached under `artifacts/cache/judge/<backend>/`.

## 6. Verifiers (false `other`)
- Run the team's `diagnostics/make_transforms.py`, write a manifest in the format of
  `diagnostics/make_synthetic_transforms.py` (claim + known truth), then `scripts.calibrate_verifiers`.
  A check type with false-alarm rate > 5% (or uncalibrated) is forced inconclusive automatically.
- Do NOT ship the synthetic calibration for real runs; it only proves the pipeline works.
- `event_tag`: implement `get_event_tagger()` in `scoring/router.py` with offline weights
  (audio tagger or a constrained yes/no audio-model question), set `CHECK_TYPES["event_tag"]["backend"]`,
  then calibrate. Until then it is inconclusive (OPEN item 5).

## 7. Captioner runs
Prediction lines are described in `scoring/pred_format.py` and `examples/pred_line_template.json`.
Zero-shot captioners write `description` only; failures write `"status": "oom"`/`"failed"`.

## 8. Report (section 10)
`scripts.score_all` writes `report_v3.md` with controls, per-type table, policy comparison,
diagnostics and truth stats.
