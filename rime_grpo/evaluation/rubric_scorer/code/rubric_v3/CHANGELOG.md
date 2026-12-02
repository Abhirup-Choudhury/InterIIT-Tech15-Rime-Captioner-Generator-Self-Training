# CHANGELOG

## rubric 3.0.0 (claims schema v3.x)
What changed vs 2.0.1 and why.

**Kept:** 13 item types and weights; credit table (stated +1, near/unplaced +0.5, missed/hedged/mistimed 0,
contradicted -1; strict variant near/unplaced 0); weight shared equally among a type's families;
absent types not in the denominator; clip floor at 0; model score = 10 x mean; span pad 0.25 s;
300-word cut; DSP margin 0.3; bootstrap 10,000 / seed 12345; Wilcoxon + Holm; MIN_CLIPS_PER_TYPE 3;
planted false items; controls empty/generic = 0, golden = ceiling.

**Changed:**
- Vocabulary: ~93 free-text atoms -> ~28 closed-vocabulary atoms with typed fields (registry is the
  single source of truth). Why: comparable claims across captioners; no synonym tables in the scorer.
- Families: one atom = one family; `articulation` splits by value (lengthened -> morphology,
  cut_off -> timing); `event any absent` -> other_sounds. The ~50-entry `FAMILY` merge table and the
  `BANDS` synonym tables are retired (synonyms live in the converter prompt only).
- `phrase_ending` moved from pitch (2) to **morphology (3)**: weight shift for phrase-end facts.
- Candidate side: plain text -> calibrated 5-group converter -> validated claims; same converter
  for candidates, golden control and teacher claims; old `{item_type, atomics}` files load via a shim.
- Truth side: automatic conflict resolution between DSP passes (majority, set-valued c = 0.5, single
  source), noise compared by class with a 6 dB boundary band, metadata wins for metadata atoms,
  teacher consistency c for heard atoms; everything logged in a versioned overlay
  (`truth_overrides.jsonl`) whose hash joins the config hash. Three policies strict/default/lenient.
- Age: interval-overlap rule retired; buckets 18-30/30-45/45-60/60+ (larger share, tie lower).
- Bandwidth: narrowband only for a cut-off below ~4 kHz (fixes "band-limited counted as phone").
- `other`: all `other` facts of a type form one family `<type>:other`, credit 0.5 x judged match,
  never negative; counted at 0.5 in the denominator so 10/10 stays reachable; quality gate on notes.
- New: penalties for false `other` claims only with evidence (deterministic contradiction, or a
  calibrated check with false-alarm <= 5%): -0.5 x unit weight x p_false, per-type floor -1 x weight.
- Hedged truth facts are not scored (`TRUTH_SKIP_HEDGED`).
- Purpose mismatch scores 0 (subjective intent).
