# RUBRIC_V3_PLAN - rubric v3.0.0 (claims schema v3.x)

## Status
Implemented standalone and tested (63 tests, `python -m tests.run_all`). The team repo was
**not available** while writing this package, so step 1 of the work plan ("read the repo and
converter_api/") could not be done against the real files. Everything that depends on them is
isolated behind one function each (INTEGRATION.md).

- Registry found: none. A placeholder `schema/atoms_v3.json` (schema **3.2**, API schema `api-3`)
  was built from the v3.1 snapshot in the task prompt plus the two 3.2 additions.
- `emphasis`: placed as its own D_intent atom -> **subtext** (values `none, word, phrase` are placeholders).
- `relaxed`: placed as a `voice_quality` value -> **source**.

## Files (v3 replacements of the v2.0.1 modules, plus new ones)
| file | role |
|---|---|
| configs/rubric_config.py | every rule/number/list; `config_hash()` includes registry version, registry sha256, API schema version |
| schema/atoms_v3.json | registry (placeholder) |
| scoring/registry.py | registry access; `CODE_ATOMICS` derived from `filled_by` |
| scoring/claims.py | flat claim validation (mirrors converter_api schema; uses it when importable), clean/full defaults, json_schema |
| scoring/typemap.py | atom/value -> type/family (`ATOM_TYPE`, `VALUE_TYPE_OVERRIDES`, unmapped via note) |
| scoring/matchers.py | 7.1: enums, ordinals, near pairs, numbers, counts, level, time, polarity, hedged |
| scoring/truth.py | 5.1/5.2: metadata, DSP resolution R1-R6, teacher consistency R7, overlay rows, 3 policies |
| scoring/other.py | 7.2: quality gate, judged s with unplaced/mistimed factors |
| scoring/router.py, translit.py | 7.3: deterministic router, transcript/dsp verifiers, event_tag interface, calibration gate |
| scoring/rubric.py | 7.4/7.5: families, formula, absence rules, penalties, floors, golden claims |
| scoring/judge.py | Qwen3-8B (hf) or lexical fallback, cached |
| scoring/converter.py | wiring + cache for the calibrated converter (not a re-implementation) |
| scoring/pred_format.py | v3 lines, native-JSON claims, old-format shim, failed models |
| scoring/runner.py, stats.py, report.py | orchestration, bootstrap/Wilcoxon/Holm/Kendall, section-10 report |
| dsp/ | WAV I/O and the small measurements used by verifiers and the sound-in-silence penalty |
| data/sources.py, data/planted.py | canonical clip format + adapter stub; planted items on v3 atoms |

## Decisions taken where the prompt left room (all in config, all listed in the report)
1. **One-to-one greedy assignment** of candidate claims to facts inside a family (best label first).
   A claim with `count = k` can cover k timed facts; a claim used on a count fact is consumed.
2. A candidate value that equals **another true fact of the same family** is not used as a
   contradiction (e.g. "breathy" does not contradict "modal" when truth has both).
3. Claims that matched a true fact are exempt from: contrary evidence for item-level absence,
   the sound-in-silence and pause-in-speech penalties, and planted penalties.
4. Untimed facts only match untimed claims (a whole-clip span counts as untimed); timed facts
   accept placed claims (inside span +-0.25 s, else mistimed) or unplaced ones (cap 0.5).
5. Word-only / direction-only claims on numeric atoms cap at near, except class atoms
   (`WORD_FULL_CREDIT_ATOMS`: noise, reverb, bandwidth), which are compared by class.
6. DSP **lists** (pauses, breath groups, phrases, onsets) come from the first source in
   `TRUTH.dsp_source_order` (A, B, C); an item corroborated by another source within +-0.25 s gets
   c = 1, uncorroborated c = 0.5 (rule 2 analogue); single source c = 1. Scalars use rules 1-3 exactly.
7. Reverb: rule 2 whenever the sources' classes differ (as specified). Noise: class sets with the
   6 dB boundary; agreement = class sets intersect.
8. DSP vs teacher (rule 4): DSP always wins for code atoms; the teacher value is logged as an
   alternative (`R4_dsp_beats_teacher`) and **not credited** (`TRUTH.credit_teacher_alternative = False`).
9. Policies: strict = c 0 on any conflict (and heard facts not in every run); default = rules above;
   lenient = any-of value sets with c = 1 whenever sources differ.
10. Overlay hash is computed **without timestamps**, so a rebuild with a new timestamp is identical.
11. Router is the fixed rule router (`ROUTER.backend = "rules"`, deterministic; an LLM router can be
    added behind the same interface). "Contradicted by the reference text" is not implemented
    (only metadata, DSP-backed guarded absence and gender words).
12. An invented sound in a "nothing else happens" clip costs twice: the absence fact goes to -1
    (contrary claim) and, if it is an `other` claim, the 7.3 penalty applies. Both are in the
    prompt; flag it if the team wants only one.
13. A type that has only penalties (no families) uses u = w_type for penalty size.
14. `control:generic` text is converted like any candidate; with no converter it has zero claims (0.00).
15. Bootstrap = numpy `default_rng(12345)`, 10,000 resamples over clips (old v2 seed), not the
    Track 1 hash bootstrap.

## ASSUMED values (verify against v2.0.1 config)
`RATE_CLASS_THRESHOLDS` (slow < 3.5, fast > 5.5 syll/s) · `METADATA_DSP_CONFLICT` (male > 220 Hz,
female < 120 Hz) · `CONSISTENCY_TIERS` cut-offs (0.66 / 0.34) · `TEACHER_MATCH_TIME_TOL_S` 0.5 ·
`EXISTING_PENALTIES` magnitudes (second speaker 1.0, pause in speech 0.5, sound in silence 0.5,
planted 1.0, all x unit family weight) · `PLANTED` kinds and count · `ITEM_ABSENCE` contrary lists ·
`DSP_CHECK` thresholds · `TRANSCRIPT_CHECK` · `ROUTER` keyword lists · `OLD_LABEL_MAP` (partial) ·
`SALIENCE.min_breath_groups_for_count` 2 · `STOPWORDS`/`TEMPLATE_LABELS`.

## Mismatches with the prompt / things not done
- Repo, `converter_api/`, 20 dev clips, real registry: not available -> placeholders and adapters.
- `control:golden_converted` and zero-shot captioners need `converter_api`: they report "not run" until wired.
- v2.0.1 vs v3.0.0 regression: `scripts/compare_v2_v3.py` is ready but needs the v2 scores.
- `event_tag` verifier: interface only (OPEN 5).
- Kaggle runs (judge on GPU, real converter) were not executed here.
- Pareto plots (`make_pareto`) were not touched.
