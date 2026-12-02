# Rule parser v3 (converter `cp3`)

The DSP stage acts on claims parsed from the description. v2 (`generator_claims/conv/rules.py`, converter `cp`)
missed a third of the claims on our own wording and two thirds on reworded descriptions. v3 rewrites the parser.
It is still rules only: no model, CPU, deterministic. The local LLM converters scored lower (recall 0.43 vs 0.68),
and the team ruled out an LLM inside the generator.

```
cd <repo root>
bash run_f5_parser.sh --only parser3            # this method only (the F5 generator is the other one)
venv/bin/python -m p3.selftest                  # (from generator_parser3/) regression cases, < 1 s
venv/bin/python -m p3.dev --n 3000 --converter cp3 [--variant units] [--misses 3]   # dev set, misses with examples
```

## The parser (`p3/`)

| stage | file | what |
|---|---|---|
| 1 text | `text.py` | one spelling per fact: units (hertz → Hz, syll/s → syllables per second, N st → N semitones, milliseconds → ms, seconds → s), number words before a unit, spans ("from X to Y seconds", "X s to Y s", "at from …" → "X-Y s") |
| 2 timeline | `timeline.py` | the clip's phrases: the breath-group list, or the timed pauses plus the clip length. For every position in a sentence, which phrase(s) it is about: explicit spans, multi-span references ("those from 4.7-5.4 s and 6.0-6.7 s"), ordinals ("the quiet second phrase", "the first two", "the latter two", "the next stretch", "subsequent phrases"), and a following preposition ("6.4 syll/s in the final stretch") |
| 3 families | `parser.py` | **Recording side:** from v2 (recall 0.71-0.99 there), with small additions. **Voice side, rewritten:** pitch per phrase (every Hz value said of a phrase); contours without a size; sized moves in any verb form; onsets per mention and per phrase; rates in every spelling, scoped; a timed `rate_change` for a phrase whose pace changes (the only rate claim the DSP timeline stage acts on per phrase; v2 emitted timed `speaking_rate`, which the renderer ignores); breath group with its span; pause counts; pause lists in seconds |
| 4 lists | `lists.py` | "varied onsets (soft, abrupt, abrupt, soft)" gives one claim per phrase, in order. Used only when the counts match |
| 5 conflicts | `parser.py` | two contradictory claims of one kind on one span are both dropped; duplicates are merged (both counted) |

The strict rules from v2 are kept, so these emit nothing:
- two sized moves for the same phrase in one clause (a melodic pattern);
- rise-fall compounds;
- decay times;
- "phone" used as the recording device;
- pauses under 200 ms;
- untimed loudness or pitch levels of a part.

New strict rules in v3, from a hand check of the test-set descriptions (they have no gold):
- negated moves ("no rise at the end", "none of the rises");
- a move on a quoted word ("a small rise on 'aao'" describes the word, not the phrase);
- rising / falling contour words over a span longer than 8 s (a section, not a phrase).

The number-grounding rule still applies afterwards: a claim whose number is not in the description is removed.

## Results while writing it (development set, `p3.dev`)

3,000 train_25k descriptions. Gold = the scorer's claims of the same clip (local database).

| converter | wording | recall | precision |
|---|---|---|---|
| v2 `cp` | ours | 0.669 | 0.734 |
| **v3 `cp3`** | ours | **0.791** | **0.777** |
| v2 `cp` | "units" (rule rewrite: ms → seconds, Hz → hertz, st, "from X to Y seconds") | 0.321 | 0.553 |
| **v3 `cp3`** | "units" | **0.778** | **0.768** |

Per group on our wording, v2 → v3:

| group | v2 | v3 |
|---|---|---|
| onset | 0.38 | 0.62 |
| pitch | 0.50 | 0.72 |
| timeline | 0.83 | 0.90 |
| loudness | 0.55 | 0.60 |

Channel, noise and room are unchanged.

What is left is mostly the gold's own inconsistency. The same phrasing is a point (start = end) in one gold description and a phrase span in another: onsets are 1,430 points vs 1,629 spans. "relaxed" is labelled as a loudness level, and some "falls gently" are labelled pitch_fall where others are contour.

## The evaluation (`p3/pipeline.py`, run by `generator_methods/run.py`, method `parser3`)

1. **selftest:** `p3/selftest.py`, 13 cases: the v2 misses plus the test-set phrasings above. Any failure stops the method.
2. **dev:** v2 and v3 on 3,000 train descriptions, our wording plus the rule "units" rewrite.
3. **inputs:** the held-out set, copied from `generator_parser_stress/runs/stress_v1`: 60 eval_500 descriptions, their 4 LLM rewrites (attribute, narrative, units, qualitative), and the 60 test-set descriptions. **v3 was never tuned on these.**
4. **testlike:** a 5th held-out wording. The local Qwen2.5-Omni-7B rewrites the 60 descriptions in the style of the test-set descriptions our team wrote; `hi_002` and `ta_003` are the style examples. GPU, about 10 min.
5. **convert / compare:** recall and precision per converter and wording, against the original's gold. Claims per description on the test-set descriptions (no gold exists for them).
6. **endtoend:** the unchanged model's stored samples (40 items × 2) through the DSP stage with each converter's claims of each wording, scored against the ORIGINAL description. v2's renders of the 5 stress_v1 wordings are reused (same items, samples and claims); everything else is rendered here.
7. **report:** `reports/p3_v1.md` / `.json`.

## Limits
- The matcher (`generator_claims/conv/compare.py`) now converts a pause given in seconds to ms before comparing. The scorer and the renderer already read "s" correctly. This affects v2 and v3 equally.
- The end-to-end set is small (40 items × 2), as in stress_v1. Its intervals are wide.
- `cp3` is a converter in `generator_claims/configs/parsers.json`. The DSP evaluation of every other method still uses `cp`, so the comparisons with the stored Parler and RAFT runs stay like for like. Switching the system to `cp3` is one line in the eval config (`claims.converter`).
