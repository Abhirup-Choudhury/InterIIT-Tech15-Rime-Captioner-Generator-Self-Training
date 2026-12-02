# zs_code: round-1 captioner code (read-only)

**Used by the submitted captioner and its evaluation:**
- `zs_common.py`: `round0_system()`, the captioner's system prompt, and the chat template.
- `describe_clip.py`: `build_describe_prompt()`, the user turn with LANGUAGE, DURATION and the MEASURED block, and
  `analyse()`, which measures a clip (Praat / parselmouth) to fill that block.

`rime_grpo/rime_grpo/data/prompts.py` imports both read-only; nothing is copied or changed. The prompt version is
recorded as `3efe1a6eb229` (top-level `README.md` §4).

**Round-1 development tools, NOT the evaluation:** `score_tx.py`, `score2.py`, `probe_score.py`, `add_probe.py`,
`weak_points.py`, `compare2.py`, `consensus.py` and the other scripts here prepared and checked the round-1 SFT data
and dev sets. None of them scores any reported result.

**The captioner evaluation is rubric v3:** `rime_grpo/evaluation/evaluate.py` with
`rime_grpo/evaluation/rubric_scorer/` (converter + rubric_v3), run by `repro/eval_captioner.sh`. It gives credit +1 for
a stated true item, +0.5 for a near or unplaced one, 0 for a missed or hedged one, −1 for a contradiction, and
penalises planted false items, weighted by item type.
