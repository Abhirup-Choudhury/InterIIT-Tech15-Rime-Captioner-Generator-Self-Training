# Description → claims converters (for the DSP stage)

The DSP stage needs the description as claims (pause at 3.0–3.4 s, median pitch 210 Hz, quieter phrase, …). Three
converters produce the claims JSON the scorer and the renderer already read, so only the extractor changes:

| | converter | how |
|---|---|---|
| `c7` | Qwen2.5-Omni-7B (local, its text part) | generator_eval's own convert prompt + validator, greedy, batched |
| `c3` | Qwen2.5-3B-Instruct (downloaded to `models/`) | the same prompt and validator, so the comparison is only about the model |
| `cp` | rules (CPU) | regular expressions for the DSP-checkable claims of our captioner's wording (`conv/rules.py`) |

## Run

```
cd <repo root>
venv/bin/python generator_claims/run_parsers.py --smoke      # 2 items x 2 samples (~5 min)
venv/bin/python generator_claims/run_parsers.py              # configs/parsers.json (~1.5-2 h)
```

Report: `reports/parsers_v1.md`: speed, validator problems, claim accuracy vs the gold claims (recall / precision per
DSP group), and end to end: the 100 Stage A items' base_v2 samples rendered with each converter's claims (variants
`all` and `safe`), scored by the real evaluator, next to the same renders driven by the gold claims.

## Rules (no hidden limits)

- Descriptions are used in full: no word or character cut (`max_words` is null; the report counts how many are longer
  than the PS's 300 words).
- Token budget: 3000 new tokens (generator_eval's convert setting); a reply that is not readable JSON gets one retry with
  twice the budget; a row that still fails counts as a conversion failure (no claims). Retries and failures are counted.
- Number-grounding (`ground_numbers`): before rendering, a DSP claim whose value, start or end has a number that is
  not in the description is removed (it would make the renderer act on a number nobody wrote). Removals are counted per
  converter in the report.
- Out of GPU memory: the batch is split in two, and later batches use the smaller size. Splits are counted.
- Every validator problem (unknown id, value not in the description, …) is kept per row and counted.

## Files

`conv/inputs.py` converter inputs · `conv/llm.py` LLM converters · `conv/rules.py` rule converter ·
`conv/schema.py` validation + grounding · `conv/convert.py` CLI (resumable) · `conv/compare.py` accuracy vs gold ·
`conv/dsp_io.py` render a folder / score a folder (shared with `generator_raft_dsp`) · `conv/report.py` ·
`conv/download.py` · `run_parsers.py` orchestration.
