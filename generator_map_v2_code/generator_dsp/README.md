# DSP rendering for the generator (Stage A)

```
description → claims → Parler → measure → fix only the failing DSP-checkable claims (capped) → verify → output
```

Stage A uses the **gold claims** of eval_500 items and the **existing base_v2 samples** (no new generation). So every
variant is the same Parler audio with and without DSP, scored by the real evaluator, paired item by item.
Stage B will replace the gold claims with a local converter.

## Run

```
cd <repo root>
venv/bin/python generator_dsp/run_stage_a.py --smoke                    # 2 items x 2 samples, every stage, ~2 min
venv/bin/python generator_dsp/run_stage_a.py                            # 100 items x 10 samples, 8 variants
venv/bin/python generator_dsp/run_stage_a.py --stages eval report --variants all pitch
```

| stage | what | cost |
|---|---|---|
| render | base_v2 samples → `runs/<run>/<variant>/<clip>/<k>.wav`, log per sample | CPU, ~1 min for all 8 variants |
| eval | generator_eval `run` per variant: the benchmark's environment, local judge, profile dev (as base_v2) | GPU, ~10 min per variant |
| report | `reports/<run>.md` + `reports/<run>_listening/` (blind A/B, raw vs `all`) | ~5 min |

## The actions (`dsp/`, in signal order)

| group | claims | edit | limits (default / `max`) |
|---|---|---|---|
| timeline | pauses (where, how long, how many), breath groups, pace, pace changes | split at real gaps (or deep valleys between words) matched to the described pauses; phrases stretched with Praat PSOLA; pauses filled with the clip's own room tone | stretch 0.8–1.25 / 0.6–1.6 |
| pitch | median, range, per-phrase level, phrase-final rise/fall/level, contour | Praat pitch-tier manipulation + overlap-add resynthesis | shift ±4 / ±8 st; range ×0.5–2 / ×0.33–3; final move ±4 / ±7 st |
| onset | soft/abrupt phrase starts | soft: 90 ms fade-in; abrupt: gate the slow rise | gate ≤ 0.15 / 0.3 s |
| loudness | quieter/louder phrase, steady/drop/rise | phrase gain / half-clip gain step | ±12 / ±20 dB |
| room | dry/short room/reverberant, decay ms | synthetic impulse response, size retried until the scorer's class matches | — |
| noise | hiss / hum / mixed at a level, digital silence | synthetic noise iterated to the scorer's voice-to-floor ratio | — |
| channel | phone band (+codec), band-limit at X kHz, muffled, clipping | 8 kHz band-pass + μ-law, sharp FIR low-pass, gentle low-pass, hard clip | — |

**Rules:**
- **Measure first.** Only claims the sample fails are acted on, using generator_eval's own `analyse()` and `check()`.
- **Every limit hit is counted.**
- **Keep or revert.** An edit is kept only if the sample then meets more DSP claims in total; otherwise it is reverted, and the report says how often.
- **Impossible edits are counted, never faked:** removing a room, removing noise, un-limiting a band.

## Caveat

The evaluator checks these claims with the same DSP the renderer uses, so DSP relevance will look very good by
construction. Rime's relevance is decided by listeners, and it also has natural-speech checks and a blind CMOS.
Before trusting a variant, read the naturalness proxy and fixed-check columns, and fill in the listening sheet.

## Render-only result (100 items × 10, before scoring)

DSP claims met, by the evaluator's own checks:

| variant | met before | met after |
|---|---|---|
| `all` | 6,484 | 12,749 (+97%) |
| `all_max` | 6,484 | 13,418 (+107%) |
| timeline alone | 6,484 | +41% |
| pitch alone | 6,484 | +34% |

0 errors. Scoring decides what that is worth in points, and listening decides whether it's acceptable.
