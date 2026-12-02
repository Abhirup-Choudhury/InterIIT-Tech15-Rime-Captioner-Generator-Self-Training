# Training-example manifest

`training_examples.csv` records the **source** and the **labeler** of every training example of the released models.
It is built by `repro/manifest/build_training_manifest.py` (inputs and the exact rules are in its docstring).
The same file is also at the top of the repository (`training_examples.csv`, identical, sha256 `81650d1d…`). After a
rebuild, copy it there again.

## Rounds

| Round / stage | Trains | Rows |
|---|---|---|
| round 0 | nothing (zero-shot public models) | none |
| round 1, stage 1: independent training | generator map v2 (g1); captioner SFT then GRPO (c1) | 24,530 generator; 6,000 GRPO + 1 aggregate SFT row |
| round 1, stage 2: combined RL (`loop/`, run `alt6k_v2`) | captioner and generator, each with the other's evaluation in its reward (c2, g2) | 672 captioner, 640 generator |
| round 1, stage 3: upsampling | nothing in round 1: it writes the next round's training list, with its own manifest (`repro/upsample/`, `next_round_manifest.csv`) | none |

## Columns

| Column | Meaning |
|---|---|
| `example_id` | `<run>:<clip_id>` (loop rows also carry the half-step) |
| `model`, `round`, `stage`, `training_run` | which model, round and stage the example trained |
| `half_step` | combined loop: the half-step that used the clip; GRPO: `step N` |
| `clip_id`, `language` | the clip |
| `audio_source` | the dataset the recording comes from, or the generator's own rollouts (combined loop, generator side) |
| `transcript_labeler` | who produced the text the audio says |
| `description_labeler` | who wrote the reference description |
| `target_or_reward_labeler` | what produced the training target or the reward |
| `in_released_models` | which released models contain this example's update (`c1`, `c2`, `g1`, `g2`, or `none` when it came after the released checkpoint) |

## How each stage's rows were derived and checked

- **Generator, stage 1:** every clip of `train_25k` in the training split of the F5 data cache (2% of clips, chosen by
  hash, were held out for validation and are not listed). The same split trained the description model, the duration
  predictor and both map stages.
- **Captioner GRPO, stage 1:** the run did not log clip ids, so the selection is re-done with the trainer's own rule
  (`rime_grpo/rime_grpo/train/data.py: select()` and `loop.py: plan_steps()`, seed 1234). Check: all 60 clips in the
  run's saved samples (`runs/run6k/samples/step_*.jsonl`) sit at exactly the step this manifest gives them. c1 merges
  the step-200 adapter, so only steps 1–200 are marked as in c1 / c2.
- **Combined loop, stage 2:** the exact clip ids of every half-step, from the run's own log
  (`loop/runs/alt6k_v2/train_log.jsonl`). c2 is the step-40 checkpoint (captioner half-steps 1–39); g2 is the step-20
  checkpoint (generator half-steps 2–20). Later half-steps are listed with `in_released_models = none`.

## Limit

**Captioner SFT (stage 1) is one aggregate row:** 46,540 training examples (39,082 short + 7,458 full) on 7,581 clips
from 3,150 speakers. The per-clip list is the SFT set `train_tx/truth.jsonl` (sha256 `a362d00e…`), which is not in this
repository, so its clips cannot be listed one by one here.
