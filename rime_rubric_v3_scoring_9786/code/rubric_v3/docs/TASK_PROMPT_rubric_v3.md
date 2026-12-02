# Task for Claude Code: upgrade the captioner benchmark to rubric v3.0.0 (claims schema v3.x)

Paste this whole file as the first message of the session. It is self-contained. Where it says "read the repo", do that before writing code. Where it says "ASSUMPTION", verify it against the repo and tell me if it is wrong instead of guessing.

---

## 0. Ground rules (apply to everything you write)

- Team code 9786. Never write any person's name, personal information, or any college/institute name in code, comments, reports, file names or commit messages.
- NO human step anywhere in the pipeline. Every check must run automatically. If something seems to need a person, make it a rule, a threshold or a logged flag instead.
- All rules, numbers, weights, thresholds and word lists live in `configs/rubric_config.py` (or a config module it imports). Never hard-code them in scoring code. `config_hash()` is stamped on every output; a changed config means old rubrics must be rebuilt.
- One fixed scoring scheme for every model. No per-model tweaks.
- Greedy decoding and fixed prompts everywhere. Cache judge/converter outputs so a re-score gives identical numbers.
- Runs happen on Kaggle (4x L4, internet OFF): weights come from `/kaggle/input`, no pip installs mid-run. Code is edited locally on Windows PowerShell; always run as `python -m ...` from the repo root.
- A model that fails or runs out of memory is reported "not run", never as 0.
- Tests must pass after every step: `python -m tests.test_matchers`, `test_rubric`, `test_pred_format`, `test_runner`, `test_determinism`. Add tests for everything new.
- Do not edit source data rows (`evaldata/gt.jsonl`, `dsp.jsonl`, any dataset table). Corrections go in a generated, versioned overlay file (section 5).
- When something is undecided (section 12), implement the stated default behind a config flag and list it in the final report. Do not invent other behaviour.

## 1. Goal

Update the existing benchmark (rubric v2.0.1, free-text atomic labels, ~93 atoms) to **rubric v3.0.0** so it scores captioners on the **new flat claims schema v3.x** (about 28 atoms, closed vocabularies, typed fields). The 13 PS item types, their weights, the credit table and the planted-penalty idea stay. What changes: the vocabulary, how candidate text becomes claims, how truth is built and conflicts resolved, how `other` is scored and how false `other` claims are penalised.

Final report: one score out of 10 per captioner with a 95% bootstrap CI, per-type view, variants, controls, and the new diagnostics listed in section 10.

## 2. What exists today (read the repo first)

Read `CLAUDE.md`, `README.md`, `PROJECT_OVERVIEW.md`, `ATOMS.md`, `configs/rubric_config.py`, `scoring/*.py`, `scripts/*.py`, `tests/*`. Facts already established:

- Layout: `configs/` (rubric_config, judge_config, run_config, paths) | `prompts/` (caption_prompt, judge_prompts, extractor_prompt) | `data/` (gt_builder, planted) | `scoring/` (normalize, matchers, rubric, judge, extractor, report, pred_format) | `captioners/` | `scripts/` (build_gt, preflight, run_captioner, check_preds, score_all, make_report, make_pareto) | `tests/` | `evaldata/` (20 dev clips: `gt.jsonl`, `dsp.jsonl`, `registry.json`, `wavs/`) | `diagnostics/` (DSP cross-check, `dsp_measure.py`, transform clips, schema audit).
- Old rubric rules (v2.0.1) you keep: credits stated +1, near +0.5, unplaced +0.5, missed 0, hedged 0, mistimed 0, contradicted -1 (strict variant: near and unplaced earn 0); weights Speaker 2, Source 2, Morphology 3, Pitch 2, Timing 3, Event 3, Channel 2, Space 2, Other sounds 3, Coupling 2, Addressee 2, Subtext 2, Change 2; a type's weight is shared equally among its families present in the clip; types absent from a clip are not in the denominator; clip score = max(0, (sum family weight x family credit + penalties) / sum weights); model score = 10 x mean over clips; span pad 0.25 s; 300-word description cut; DSP-beats-golden margin 0.3; bootstrap 10,000 / seed 12345; Wilcoxon + Holm; MIN_CLIPS_PER_TYPE 3 ("not exercised").
- Controls: `control:empty` and `control:generic` must score 0.00; `control:golden` is the ceiling.
- Old atoms and their tolerance table are in `configs/rubric_config.py` (`TOLERANCES`, `BANDS`, `FAMILY`, absence atom sets, `SALIENCE`). Old registry: `configs/atom_registry.json`.
- The zero-shot captioners write plain text; a converter turns it into claims. Today `prompts/extractor_prompt.py` holds a fallback prompt (Qwen3-8B, `bench-1503a3f4751a`, one long call).
- NOT SEEN by the author of this prompt, so inspect them yourself: a `converter_api/` package (with `common/paths.py`, `common/postprocess.py`, `common/schema.py`, versioned `prompts/v1..v7`, leaderboards). `schema.py` there is the pydantic model of the schema (section 3). In calibration runs prompt v7 scored best (Score 96.33 of 100 on 20 descriptions, API model), but its lead over v3/v4/v6 is within noise. ASSUMPTION: the converter problem is fixed and the chosen prompt is in `converter_api/prompts/<best>/`. Reuse that code; do not rewrite the converter.

## 3. The claims schema (source of truth: the registry file + `converter_api/common/schema.py`)

The registry `schema/atoms_v3.json` (path via `paths.ATOMS_FILE`) is the single source of truth. Read it; do not copy value lists into code. The snapshot below is v3.1, for orientation. The `schema.py` comment says API schema `api-3` is **schema 3.2 (adds "emphasis" and "relaxed")**: read the registry to see exactly where they live. ASSUMPTION: `emphasis` belongs to the subtext type (old `rhetorical_emphasis`) and `relaxed` is a value of a source-type voice atom (old `strain` label "relaxed"); follow the registry if it says otherwise, and flag it.

### 3.1 One claim (flat object)

| Field | Rule |
|---|---|
| `atom` | required; one atom name; the union is discriminated on it |
| `value` | one of the atom's `values` or `"other"` (for `unmapped` only `"other"`). Required when the atom has values and no unit; optional (nullable) when the atom has a unit |
| `number` | only on atoms with a unit; float or null |
| `start`, `end` | seconds (float) or null; null means the whole clip |
| `polarity` | `"present"` (default) or `"absent"` (the description says the thing is NOT there) |
| `level` | `"slight"`, `"clear"` or null |
| `hedged` | bool, default false (uncertainty words: seems, perhaps, possibly, likely, may, might, suggests, apparently; "about 185 Hz" is NOT hedged) |
| `count` | int >= 1 or null (repeated items: "five groups") |
| `note` | free text, short (detail the value cannot hold). Used by the judge only |
| `evidence` | required, min length 1: verbatim quote from the description supporting the claim |
| extra keys | forbidden (`extra="forbid"`) |

### 3.2 Output and validation behaviour you must respect

- One converter call per group returns `{"schema_version": "<registry version>", "claims": [...]}`. Groups: `A1_prosody`, `A2_speaker_channel`, `B_voice`, `C_sounds`, `D_intent`; each group's model accepts that group's atoms + `unmapped`. An atom from another group is rejected.
- `validate_claims(obj, group)` returns `(good, bad, error)` claim by claim; one bad claim does not drop the call. **Cleaned claims omit defaults and nulls**: `polarity` is missing when present, `hedged` missing when false, `None` fields are missing. The scorer must read missing as the default.
- `json_schema(group)` is what the API is forced to write: every key required (null allowed), key order `evidence, atom, value, number, start, end, polarity, level, hedged, count, note` so the model quotes before it classifies. It is stamped as `API_SCHEMA_VERSION` ("api-3"); a changed API schema invalidates cached converter runs.
- Time/number rules: numbers are in the atom's fixed unit; times are seconds copied from the description.

### 3.3 Atoms (v3.1 snapshot; `filled_by` is in the registry)

| Group | Atom | Values | Unit | filled_by |
|---|---|---|---|---|
| A2_speaker_channel | language | hi, ta | | metadata |
| | gender | male, female | | metadata |
| | age_group | 18-30, 30-45, 45-60, 60+ | | metadata |
| | speech_mode | read, spontaneous, conversation | | metadata |
| | bandwidth | wideband, narrowband | kHz | code |
| | noise | digital_silence, well_below_voice, clearly_audible, close_to_voice | dB | code |
| | reverb | none, short, audible | ms | code |
| B_voice | accent | standard, regional | | converter |
| | voice_quality | modal, breathy, creaky, tense, nasal, rough | | converter |
| | timbre | bright, dark, neutral | | converter |
| | articulation | lengthened, cut_off | | converter |
| A1_prosody | median_f0 | | Hz | code |
| | pitch_range | | st | code |
| | phrase_pitch | highest, lowest | Hz | code |
| | phrase_ending | rise, fall, level | st (falls negative) | code |
| | speaking_rate | slow, average, fast | syll_per_s | code |
| | pause | | ms | code |
| | breath_group | | (count or start/end) | code |
| | onset | abrupt, soft | | code |
| | loudness | quieter, louder, stable | dB | code |
| C_sounds | event | breath, laugh, throat_or_cough, filled_pause, tone, any | | converter |
| | background | hum, hiss, traffic, voices, music, noise | | converter |
| | artifact | codec, clipping, muffled, distortion | | converter |
| | room | small, large, outdoor | | converter |
| | reaction_to_noise | none, louder, slower, pauses | | converter |
| D_intent | addressee | none, individual, group | | converter |
| | purpose | corpus_reading, explaining, describing_narrating, asking_requesting, conversational, reflecting, reassuring (PROVISIONAL) | | converter |
| | affect | neutral, positive, negative | | converter |
| | change | rate, loudness, pitch, voice_quality, emotion, intent | | converter |
| all | unmapped | other | | converter |

Every enumerated atom also accepts `"other"` (+ `note`). `unmapped` means "fits no atom"; its axis name goes in `note`.

Conventions the converter follows (the scorer must interpret them the same way): "nothing else happens" = `event` value `any` with polarity `absent`; "no pauses of 200 ms or more" = `pause` with polarity `absent` (and no number); onsets: `soft` for the whole clip plus `abrupt` with start = end at each abrupt onset; per-phrase pace "slowing to 5.0" = `speaking_rate` slow, number 5.0, with the phrase span; a fall is a negative `number` on `phrase_ending`; "an octave" = 12 st; "modal with slight breathiness" = `voice_quality` modal + `voice_quality` breathy with `level: slight`; "almost no breath noise" = breathy with polarity absent.

## 4. Atom to parent item type (rubric v3.0.0 map)

Decided with the team (do not change): `phrase_ending` goes to **morphology**, not pitch. `articulation` splits by value. `event` with polarity absent goes to other_sounds.

| Parent type (weight) | Atoms |
|---|---|
| speaker (2) | language, gender, age_group, speech_mode, accent |
| source (2) | voice_quality, timbre, loudness, (3.2: the `relaxed` voice value, see 3) |
| morphology (3) | onset, phrase_ending, articulation = lengthened |
| pitch (2) | median_f0, pitch_range, phrase_pitch |
| timing (3) | pause, breath_group, speaking_rate, articulation = cut_off |
| event (3) | event (polarity present) |
| other_sounds (3) | background, event = any with polarity absent ("nothing else happens") |
| channel (2) | bandwidth, noise, artifact |
| space (2) | reverb, room |
| coupling (2) | reaction_to_noise |
| addressee (2) | addressee |
| subtext (2) | purpose, affect, (3.2: emphasis, ASSUMPTION) |
| change (2) | change |
| any | unmapped: no atom; scored only through the `other` mechanism of the type named in its `note`, else ignored and counted |

Consequence to log in the report: weight shifts from pitch (2) to morphology (3) for phrase-end facts. Put this map in `configs/rubric_config.py` as data (`ATOM_TYPE`, plus `VALUE_TYPE_OVERRIDES` for the two splits). Families: with this schema one atom is one family, except that the two splits above create their own families; the old `FAMILY` merge table (about 50 entries) is retired. Facts inside one family are averaged (e.g. each `voice_quality` value, each pause, each breath group is a fact).

## 5. Truth side: how the rubric items are built

### 5.1 Where each atom's truth comes from
- `filled_by: metadata` (language, gender, age_group, speech_mode): dataset fields. Priority order: dataset fields > stored measurements > teacher claims. `speech_mode` comes from the dataset scenario (extempore -> spontaneous, read -> read, conversation -> conversation), never from the teacher.
- `filled_by: code`: measurements (stored `measure_json`, `segments`, `pauses`, and for the 20 dev clips `evaldata/gt.jsonl` + `dsp.jsonl`). Keep the `SALIENCE` rules: a measured fact becomes an item only if it clears them (quiet phrase >= 9 dB below the loudest; phrase-final move >= 1 st else level; rate change >= 1 syll/s from the overall rate; loudness "stable" below 3 dB).
- `filled_by: converter`: the teacher's description converted by the same calibrated converter (v3.x claims). Use these only for what code cannot measure (voice, sounds, intent).
- Age: the dataset age range is mapped to a bucket (18-30, 30-45, 45-60, 60+). ASSUMPTION: if a range straddles two buckets, use the bucket containing the larger share of the range; ties take the lower one. The old interval-overlap rule is retired.
- GT facts with `hedged: true`: DEFAULT not scored (an uncertain truth is not a fair item); keep them in the log. Flag `TRUTH_SKIP_HEDGED = True`.

### 5.2 Conflicts between measurements (automatic; build `scoring/truth.py`)
Up to three DSP values per quantity: **A** stored measurement (Praat-based, dataset), **B** the team's second DSP pass (`dsp.jsonl`), **C** our independent pass (`diagnostics/dsp_measure.py`, computed from the wav). All three are measurements; the teacher text **T** and metadata **M** are separate.

1. Two DSP values *agree* if they differ by no more than the item's tolerance (from config). The largest group of agreeing values with at least 2 members wins (2 of 3, 3 of 3, or both of 2). Truth = median of that group, fact weight multiplier c = 1. Values outside the group are ignored.
2. If no group of 2 exists (all differ): set-valued truth. A candidate is credited if within tolerance of ANY source value (the closest one is used) and contradicted only if outside all of them. c = 0.5.
3. Only one DSP value exists: use it, c = 1.
4. DSP vs teacher: DSP wins when its margin is clear (`DSP_MARGIN` 0.3, existing rule); the teacher value is kept only as an alternative.
5. Metadata wins for the four metadata atoms. If a clearly separable DSP estimate contradicts metadata by a large margin (for example gender vs F0), drop that item for that clip (c = 0).
6. **Noise is compared by class, not dB.** Map each noise measurement to its class with the thresholds (voice-to-background dB): digital_silence >= 60, well_below_voice 36-60, clearly_audible 18-36, close_to_voice < 18. Two values agree if they fall in the same class. A value within 6 dB of a class boundary (`NOISE_BOUNDARY_DB = 6.0`) counts as both neighbouring classes. 6 dB is also the tolerance for a candidate that states an explicit dB number. (Measured on the 20 dev clips, A and B differ by a median of about 6.9 dB, so a plain 6 dB agreement test would call half the clips conflicts.) Reverb and room are treated the same way (use rule 2 whenever sources differ); pitch, pauses and bandwidth use rules 1-3 with their tolerances.
7. Heard atoms (voice, sounds, intent) have no DSP. Item multiplier c from teacher consistency: share of the teacher's repeated runs containing the claim (tiers 1.0 / 0.5 / 0) plus agreement of a second audio model when available. If only one run exists, c = 1 and the fact is marked "unverified" in the log. Never block on missing runs.
8. The scorer reads **resolved truth** from a generated, versioned overlay `truth_overrides.jsonl` (columns: clip_id, atom, sources and values, rule id, resolved value, c, timestamp). Build it by code in `scripts/build_gt`. Nothing is edited in the source rows. The overlay hash joins `config_hash` in every output.
9. Item weight is `w' = w x c`; items with c = 0 are not in the denominator.
10. Report scores under three resolution policies: strict (c = 0 whenever any conflict), default (above), lenient (any-of whenever sources differ). The captioner ranking must not change across them; if it does, say so in the report.

## 6. The candidate side

Plain-text description -> (calibrated converter, 5 group calls, same for every model and for the golden control) -> validated claims (section 3.2) -> score. A model that writes JSON natively must follow the schema; accept only schema-valid claims and report the rate of invalid ones per model. Keep a shim for the old `{item_type, atomics}` format so existing prediction files still load. Update `scoring/pred_format.py`, `ATOMS.md` (generate it from the registry), `examples/pred_line_template.json` and `scripts/check_preds` (it must list every unknown atom or value it dropped). The converter cache key must include prompt version, API schema version, description and transcript.

## 7. Scoring rules for v3.0.0

### 7.1 Matching a candidate claim to a truth fact
Match by atom (and for split atoms, by value-derived type), then by time for timed facts, then compare value or number.

- **Closed enums** (everything except `other`): equal value = stated; ordinal neighbours = near (+0.5); two or more steps = contradicted (-1); non-ordinal different = contradicted unless the pair is a near pair.
  - Ordinal atoms (order low to high): `noise` digital_silence < well_below_voice < clearly_audible < close_to_voice; `reverb` none < short < audible; `speaking_rate` slow < average < fast; `timbre` dark < neutral < bright; `loudness` quieter < stable < louder; `level` slight < clear (for voice_quality/background claims); `age_group` the four buckets in order (adjacent = near).
  - Near pairs (non-ordinal): `speech_mode` spontaneous~conversation; `phrase_ending` fall~level. No others unless the registry/config adds them.
  - `purpose`: a mismatch scores 0 (not -1), subjective intent; near pairs for `purpose` are NOT defined yet (see 12); until then none.
- **Numbers** (claims with `number` and a unit): within tolerance +1, up to 2x tolerance +0.5, beyond -1; sign compared only for `phrase_ending` (direction). Tolerances (move into config, keyed by v3 atom): `median_f0` 12% (min 10 Hz); `phrase_pitch` 12% (min 10 Hz); `pitch_range` 2 st; `phrase_ending` 2 st with direction; `speaking_rate` 1.0 syll/s; `pause` 25% (min 150 ms); `noise` explicit dB 6.0; `loudness` 6 dB; `reverb` decay 25% (min 150 ms per 20 dB) or class thresholds dry < 60, short < 250, longer = audible; `bandwidth` 12% of the cut-off kHz; **narrowband only for a cut-off below about 4 kHz** (fixes the old "band-limited counts as phone" bug); counts: `COUNT_RULE` rel 0.15, abs_min 0.5 (one off = near).
- **Direction-only / word-only claims** (no number): at most near (`DIRECTION_ONLY_CREDIT`, `WORD_ONLY_CREDIT`), as today.
- **Time** for timed facts (pause, breath_group, phrase-level facts, onset abrupt at a time, event, per-phrase rate, `change`): inside the true span +- 0.25 s = full; right content with `start`/`end` null = unplaced (+0.5); right content outside the span = mistimed (0).
- **hedged** claim in a candidate: hedged credit 0 (as before).
- **polarity**: a candidate `absent` claim matches a truth `absent` fact, or a truth axis that is empty. Absence rules (keep the old logic, re-keyed): item-level absence ("nothing else happens" = `event any absent`, no change, no addressee, no subtext) earns +1 only if the candidate also made a claim on the same axis and no contrary claim (use `ABSENCE_GUARD_TYPES`); a contrary claim = -1; else 0. Feature-level absence ("no creak" = `voice_quality creaky absent`) is scored only if the candidate speaks about that feature, otherwise the fact is left out of the clip. State dimensions every clip has (wideband, no reverb) are ordinary facts: silence = 0.
- Open text (`note` on `other`, `purpose` detail, addressee role, `change` detail) goes to the judge (Qwen3-8B, bf16, temperature 0, thinking off; relation + exact quote; the quote must be in the first 300 words). Closed enums, numbers, ages and times never go to the judge.

### 7.2 Scoring the `other` facts (decided)
- A truth fact with value `other` (plus note) belongs to the parent type of its atom. All `other` facts of one parent type form ONE family `<type>:other`, so many `other` facts do not inflate the weight; the family gets the same share as any other family of that type.
- Each `other` fact gets a judged match score `s` in [0, 1] from the judge relation on the note: same or compatible 1.0; vaguer or near 0.5; different, not stated or hedged 0. Timed facts: unplaced x 0.5, mistimed 0.
- Family credit `h = 0.5 x mean(s)` over its facts, so it ranges from 0 to **0.5** per `other` fact. No negative credit for `other` (open vocabulary).
- The `other` family counts at its maximum, 0.5, in the denominator, so a perfect captioner can still reach 10/10.
- Quality gate on truth `other` facts: the note has at least 2 content words, is grounded in the teacher text, and is not a template label (`TEMPLATE_LABELS`). Facts failing the gate are dropped and counted. Report the `other` rate (target <= 10%) and the list of frequent notes (candidates for promotion into the enums).
- The strict (PS-style) variant: an `other` fact earns 0.5 only when `s == 1`, else 0.

### 7.3 Penalising false `other` claims (decided; automatic)
A candidate `other` claim that states something not in the audio costs points, but only when we have evidence. Classify every candidate `other` claim with a fixed router (temperature 0, cached), then verify:

| Class | How we know | Result |
|---|---|---|
| supported | matches a truth fact | credit as in 7.2 |
| contradicted | conflicts with deterministic truth (metadata, DSP, a guarded absence such as "nothing else happens") or the reference text | penalty |
| unsupported, checkable | concrete claim for which a check type exists | run the check; confirmed false -> penalty |
| unsupported, uncheckable | vague or subjective ("warm", "pleasant", "reflective") | no penalty; counted in an "unverified" rate |

Checkable means concrete (a named sound or event, a quoted word, a number, a measurable property) AND a check type exists:
- `transcript`: spoken words, names, loanwords -> compare with the native transcript (deterministic; implement fully).
- `dsp`: hum, clipping, bandwidth, level, silence, pulse rate -> measure at the stated window with the existing DSP code (implement).
- `event_tag`: named sounds (door, horn, clap, bell, music, cough, laugh) -> audio tagger or a constrained yes/no audio-model question on the stated window, returning a calibrated `p_false`. Behind an interface; the weights must be available offline. If no verifier is configured, treat the result as inconclusive (no penalty) and log it.
- `none`: not checkable.

Penalty (numerator only) = `-0.5 x u x p_false`, where `u` is the type's unit family weight (`w_type / number of families`, counting the `other` family), applied only when `p_false >= 0.8` (else 0, inconclusive). Deterministic checks use `p_false = 1.0`. A check type may be used for penalties only if its false-alarm rate is <= 5% measured on the transform clips (`diagnostics/make_transforms.py`, known inserted events); otherwise force inconclusive for that type and say so in the report. Per-type floor: the type's net credit cannot go below `-1 x` its weight. Clip score is still floored at 0. Report confirmed-false count and unverified rate per captioner.

### 7.4 Existing penalties kept
Second speaker claimed, pause placed inside continuous speech, sound placed in silence (needs `dsp/`; build it if missing, using `diagnostics/dsp_measure.py`). Re-key them to the v3 atoms (`pause`, `event`). Planted false items (`data/planted.py`) are regenerated against v3 atoms; they are numerator-only penalties as today.

### 7.5 Formula (implement exactly)
For clip `i`: for each type `t` present, families `F_t` (each with >= 1 fact), `u_t = w_t / |F_t|`.
- Fact `j` has credit `h_j` (7.1/7.2) and multiplier `c_j` (5.2, 5.1).
- Family `f`: `h_f = sum(c_j h_j) / sum(c_j)`; effective weight `u_f = u_t x mean(c_j)`; maximum credit `hmax_f = 1` (0.5 for `<type>:other`). Families with `sum(c_j) = 0` are dropped.
- `numerator = sum(u_f h_f) + penalties` ; `denominator = sum(u_f hmax_f)`.
- `clip_score = max(0, numerator / denominator)` (keep the raw un-floored value too). `model_score = 10 x mean over clips`, 95% bootstrap CI.

Worked check (put it in `tests/test_rubric.py`): type subtext, weight 2, families `purpose`, `affect`, `subtext:other` (2 facts). `u = 2/3`. Candidate: purpose stated, affect stated, one `other` fact matched (s = 1), one missed. `h_other = 0.5 x (1 + 0)/2 = 0.25`. numerator = (2/3)(1 + 1 + 0.25) = 1.5; denominator = (2/3)(1 + 1 + 0.5) = 1.667; type credit 0.90.

## 8. Config layout (`configs/rubric_config.py`)
`RUBRIC_VERSION = "3.0.0"`. New/changed keys: `ATOM_TYPE`, `VALUE_TYPE_OVERRIDES`, `ORDINALS`, `NEAR_PAIRS`, `TOLERANCES` (re-keyed), `NOISE_CLASS_THRESHOLDS`, `NOISE_BOUNDARY_DB`, `AGE_BUCKETS`, `OTHER` (`cap = 0.5`, relation scores, quality gate), `FALSE_OTHER` (`penalty_per_unit = 0.5`, `p_false_min = 0.8`, `max_false_alarm = 0.05`, `type_floor = -1`), `CHECK_TYPES`, `TRUTH` (agreement rule, set-valued c = 0.5, policies strict/default/lenient, `SKIP_HEDGED`), `CONSISTENCY_TIERS`. Derive `CODE_ATOMICS` from the registry `filled_by`; do not hard-code it. Include the registry version and `API_SCHEMA_VERSION` in `as_dict()` so they enter `config_hash()`.

## 9. Work plan (do in order; run the tests after each step; commit per step)
1. Read the repo and `converter_api/`; write a short `RUBRIC_V3_PLAN.md` listing files to change, the registry version found, where `emphasis`/`relaxed` live, and any mismatch with this prompt.
2. Config: add all section 8 keys and the atom map; bump the version; regenerate `ATOMS.md` from the registry.
3. `scoring/pred_format.py` + `scripts/check_preds`: accept schema claims, keep the old-format shim, report dropped claims.
4. `scoring/truth.py` + `scripts/build_gt`: build items per 5.1, resolve conflicts per 5.2, write `truth_overrides.jsonl`; support the three policies.
5. `scoring/matchers.py` / `rubric.py`: implement 7.1 and 7.5 for enums, numbers, time, absence, hedged, age buckets. Retire `BANDS` synonym tables from the scorer (synonyms live in the converter prompt only).
6. `other` family (7.2).
7. Router and verifiers (7.3): transcript and dsp checks fully; `event_tag` behind an interface; false-alarm calibration script on the transform clips; unverified and confirmed-false counters.
8. Converter wiring: replace the fallback extractor with the calibrated 5-group converter; same converter for golden control, candidates and teacher claims; caching per section 6.
9. Planted items and the existing penalties re-keyed; `dsp/` sound-in-silence penalty.
10. Report: per-type table, controls, strict/default/lenient comparison, diagnostics (section 10). Update `README.md`, `CLAUDE.md` (new rubric, commands, expected control numbers).
11. Tests for every rule above, the worked example, determinism (two runs identical), and a regression comparison against v2.0.1 on the same predictions.

## 10. Acceptance criteria and diagnostics (the run is not valid unless these hold)
- All tests pass, including determinism. `config_hash` and overlay hash printed in every output; the scorer refuses mismatched rubrics.
- `control:empty` = 0.00 and `control:generic` = 0.00. `control:golden` (stored claims) is clearly above the old ceiling region (old: about 8.0 of 10) or you explain why; `control:golden_converted` is within 0.5 of the stored-claims golden. If golden averages below 6 the run fails as today.
- Re-score the 20 dev clips under v2.0.1 and v3.0.0: report the ranking of the captioners under both; the order should be stable even though numbers move. Report any rank change with its cause.
- Ranking under strict / default / lenient truth resolution; the number of overrides by rule id; the number of items dropped (c = 0) and halved (c = 0.5).
- Per captioner: invalid-claim rate, `other` rate, confirmed-false `other` count, unverified rate, unplaced rate, hedged rate, per-type scores ("not exercised" where a type has fewer than 3 clips).
- Confirm no per-model code path exists (`grep` the scorer for model names).

## 11. Do not
- Do not hard-code value lists, weights or thresholds in scoring code.
- Do not give credit to `other` above 0.5 per fact, and do not give `other` negative credit except through the 7.3 penalty.
- Do not penalise vague or subjective claims.
- Do not edit source rows; do not drop a conflict silently (log every rule use).
- Do not put any name, personal data or college name anywhere.
- Do not run anything needing the internet inside the Kaggle notebooks.

## 12. Open items (implement the default, expose a flag, list in the final report)
1. `purpose` value list is provisional: it is being re-clustered from all labels of the full training set, then the schema becomes the next version. Mismatch scores 0; no near pairs yet. When the new list lands, only the registry, the converter prompt and `NEAR_PAIRS` change.
2. Where `emphasis` and `relaxed` (schema 3.2) sit in the parent map: default as in section 4.
3. Age bucket for straddling ranges: default in 5.1.
4. Teacher consistency (several teacher runs) and the second audio model may not exist yet: default c = 1 with an "unverified" mark.
5. The `event_tag` verifier needs offline weights; until configured it is inconclusive.
6. Which converter prompt version is final (v7 led within noise): read it from config, do not hard-code.

## 13. Deliverables
Updated code and config, tests, `RUBRIC_V3_PLAN.md`, regenerated `ATOMS.md`, a `CHANGELOG` entry for rubric 3.0.0 (what changed vs 2.0.1 and why), the report from section 10, and a short list of anything in this prompt that did not match the repo.
