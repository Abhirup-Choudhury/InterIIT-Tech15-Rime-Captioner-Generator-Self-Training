# Captioner benchmark report - rubric v3.0.0

| stamp | value |
|---|---|
| api_schema_version | `api-3` |
| calibration_hash | `959c0b866572` |
| config_hash | `v3-207a22ae1717` |
| converter_backend | `cache_or_fallback` |
| converter_prompt | `v7` |
| judge_backend | `lexical` |
| judge_prompt | `judge-v3.0` |
| overlay_hash | `dd34d8bf1cd0` |
| registry_version | `3.2` |
| rubric_version | `3.0.0` |

## Scores (out of 10, 95% bootstrap CI over clips)

| model | score | CI | strict variant | truth: strict | truth: lenient | clips |
|---|---|---|---|---|---|---|
| control:empty | 0.00 | [0.00, 0.00] | 0.00 | 0.00 | 0.00 | 4 |
| control:generic | 0.00 | [0.00, 0.00] | 0.00 | 0.00 | 0.00 | 4 |
| control:golden | 10.00 | [10.00, 10.00] | 10.00 | 10.00 | 10.00 | 4 |
| control:golden_converted | not run | not run: converter unavailable (converter_api not found or has no convert_group(); see INTEGRATION.md step 4) | | | | |
| demo_failed | not run | not run: model failed / no outputs | | | | |
| demo_good | 4.68 | [3.45, 6.26] | 4.44 | 4.73 | 4.63 | 4 |
| demo_mid | 0.00 | [0.00, 0.00] | 0.00 | 0.00 | 0.00 | 4 |
| demo_oldformat | 1.19 | [1.19, 1.19] | 1.19 | 1.19 | 1.19 | 1 |
| demo_textonly | not run | not run: converter unavailable (converter_api not found or has no convert_group(); see INTEGRATION.md step 4) | | | | |

## Controls

- PASS: control:empty == 0.00
- PASS: control:generic == 0.00
- PASS: control:golden >= 6.0
- NOT RUN: golden_converted within 0.5 of golden

## Per-type scores (default truth policy; 'not exercised' = fewer than 3 clips)

| model | speaker (2) | source (2) | morphology (3) | pitch (2) | timing (3) | event (3) | other_sounds (3) | channel (2) | space (2) | coupling (2) | addressee (2) | subtext (2) | change (2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control:empty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/e | 0.00 | 0.00 | n/e |
| control:generic | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/e | 0.00 | 0.00 | n/e |
| control:golden | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | n/e | 10.00 | 10.00 | n/e |
| demo_good | 4.25 | 5.56 | 0.83 | 1.67 | 3.19 | 10.00 | 10.00 | 3.75 | 4.17 | n/e | 10.00 | 3.33 | n/e |
| demo_mid | 0.50 | -4.17 | 0.00 | 0.42 | 0.21 | -1.67 | -2.22 | -1.25 | 0.00 | n/e | -3.33 | 0.00 | n/e |
| demo_oldformat | n/e | n/e | n/e | n/e | n/e | n/e | n/e | n/e | n/e | n/e | n/e | n/e | n/e |

## Diagnostics per captioner (default policy)

| model | invalid-claim rate | other rate | confirmed-false other | unverified rate | unplaced rate | hedged rate | penalties |
|---|---|---|---|---|---|---|---|
| control:empty | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | {} |
| control:generic | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | {} |
| control:golden | 0.000 | 0.031 | 0 | 0.000 | 0.000 | 0.000 | {} |
| demo_good | 0.000 | 0.086 | 0 | 0.000 | 0.000 | 0.000 | {} |
| demo_mid | 0.105 | 0.235 | 1 | 0.250 | 0.143 | 0.059 | {'false_other': 1, 'pause_in_speech': 1} |
| demo_oldformat | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | {} |

## Ranking stability across truth-resolution policies

- default: demo_good > demo_oldformat > demo_mid
- default_strict: demo_good > demo_oldformat > demo_mid
- lenient: demo_good > demo_oldformat > demo_mid
- strict: demo_good > demo_oldformat > demo_mid
- No ranking change across policies.

### Paired Wilcoxon + Holm (default policy)

| pair | p | p (Holm) | significant |
|---|---|---|---|
| demo_good vs demo_mid | 0.1003 | 0.3010 | False |
| demo_good vs demo_oldformat | 1.0000 | 1.0000 | False |
| demo_mid vs demo_oldformat | 1.0000 | 1.0000 | False |

## Truth diagnostics

- overrides by rule id: {'M_age_bucket': 4, 'R1_all_agree': 6, 'R1_list_corroborated': 2, 'R1_majority': 1, 'R2_set_valued': 2, 'R3_single': 10, 'R6_class_agree': 6, 'R6_class_majority': 1, 'R7_single_run_unverified': 20, 'R7_teacher_consistency': 7, 'SKIP_HEDGED': 1}
- items dropped (c = 0) by policy: {'default': 0, 'lenient': 0, 'strict': 9}
- items halved (c = 0.5) by policy: {'default': 6, 'lenient': 0, 'strict': 0}
- truth `other` rate: 0.031 (target <= 0.1)
- `other` facts dropped by the quality gate: 0
- unmapped truth claims ignored (no type in note): 0
- hedged teacher facts skipped: 1; unverified heard facts: 20
- frequent `other` notes (promotion candidates): ['faint periodic fan whoosh under the voice', 'subtext: the laugh is self-mocking, aimed at himself not the listener', 'dry alveolar click transient']

## Notes

- Weight shift: `phrase_ending` now scores under morphology (3) instead of pitch (2).
- Judge backend `lexical`; with `lexical` the `other` scores are a deterministic proxy, not the model judge (configs/judge_config.py).
- Prediction claims dropped as invalid or unknown: 3 (see scripts.check_preds).
- Converter unavailable: converter_api not found or has no convert_group(); see INTEGRATION.md step 4

## Open items (defaults implemented behind flags)

- 1. `purpose` value list is provisional; mismatch scores 0 and no near pairs (NEAR_PAIRS['purpose'] = []).
- 2. schema 3.2 `emphasis` -> subtext (own D_intent atom, placeholder values); `relaxed` -> voice_quality value (source).
- 3. Age range straddling two buckets -> bucket with the larger share, ties take the lower (AGE_STRADDLE_RULE).
- 4. Teacher consistency / second audio model: single run -> c = 1 and marked unverified.
- 5. `event_tag` verifier: no offline backend configured -> inconclusive (no penalty), logged.
- 6. Converter prompt version read from CONVERTER['prompt_version'] (currently v7).
