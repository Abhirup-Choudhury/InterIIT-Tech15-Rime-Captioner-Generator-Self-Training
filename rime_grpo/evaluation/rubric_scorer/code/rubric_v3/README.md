# Captioner benchmark - rubric v3.0.0 (team 9786)

Scores speech captioners (Hindi, Tamil) on free-text descriptions against hidden rubric items,
using the flat claims schema v3.x. One score out of 10 per captioner with a 95% bootstrap CI,
per-type view, strict variant, three truth-resolution policies, controls and diagnostics.

**New here?** Read `RUBRIC_V3_PLAN.md` and `INTEGRATION.md` first.

## Quick start (Python 3.10+, numpy; scipy not needed)
```
pip install -r requirements.txt          # locally only; on Kaggle use the image as is
python -m tests.run_all
python -m scripts.build_gt
python -m scripts.score_all              # -> artifacts/results/report_v3.md
```
The shipped data in `examples/` is SYNTHETIC (4 clips) and only demonstrates the pipeline.

## How a clip is scored
1. Truth facts per clip (`scripts.build_gt`): metadata, resolved DSP measurements, converted
   teacher claims; each fact has a weight multiplier c (1, 0.5 or 0) per policy.
2. Candidate claims: native schema claims, or plain text through the calibrated converter.
3. Each fact gets a credit: +1 stated, +0.5 near/unplaced, 0 missed/hedged/mistimed, -1 contradicted;
   `other` facts 0..0.5 from the judge; absences by the absence rules.
4. Clip score = max(0, (sum u_f h_f + penalties) / sum u_f hmax_f); model = 10 x mean over clips.

## Data formats
- Clips: `data/sources.py` (canonical format). Predictions: `scoring/pred_format.py`,
  `examples/pred_line_template.json`. Atoms: `ATOMS.md` (generated from the registry).
