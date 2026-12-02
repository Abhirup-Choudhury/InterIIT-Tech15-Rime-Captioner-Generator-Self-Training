# RAFT + DSP and DPO + DSP

Fine-tune Parler for the system it runs in: **Parler → DSP render driven by the converter's claims**. The samples are
the verdict run's own (`generator_raft/data/raft_quick`: 600 prompts × 8 from the unchanged model, exact token grids),
nothing is sampled again. Every sample is rendered by the DSP stage first, and the reward, the RAFT selection, the DPO
pairs, the probes and the final eval all see the rendered audio. The training targets stay Parler's own tokens, so the
model learns to make the samples that come out best after the DSP stage.

## Run

```
cd <repo root>
venv/bin/python generator_raft_dsp/run_pipeline.py --smoke     # every stage on tiny data
bash run_round1_dsp.sh                                         # the real run (configs/raft_dsp.json)
```

Set first, in `configs/raft_dsp.json`:
- `converter`: `cp`, `c3` or `c7`, from `generator_claims/reports/parsers_v1.md`
- `dsp_groups`: `all` or `safe`

## Stages

| stage | what |
|---|---|
| prepare | `generator_raft/data/<name>`: the source run's prompts, sample rows, speakers; code grids hard-linked |
| claims | the converter on every description needed (600 training prompts, 30 probe items, 200 eval items), cached per converter in `claims/` |
| render_train | the 4,800 training samples rendered (CPU processes) |
| score / select | `raft.score` (judge off) and `raft.select` on the rendered samples: RAFT arm A and the DPO pairs |
| probe_base | the unchanged model's probe samples (reused), rendered and scored |
| baselines | the existing raw eval runs (unchanged, RAFT-A, DPO-C) rendered on the same 200 items: what DSP adds with no training |
| arms | RAFT-A on post-DSP rewards: segments, a system probe after each, broken-audio stop rule, strength probes, pick, final eval raw + with DSP |
| dpo_arm | DPO on post-DSP pairs: `dpo.reference`, segments, system probes, pick, final eval raw + with DSP |
| report | `reports/<name>.md`: every system on the same items, raw and with DSP, with generator_raft's pre-registered verdict |

Reused unchanged: `raft.score/select/train/merge`, `dpo.reference/train/merge`, `generator_dsp`'s renderer,
`generator_eval`, `generator_benchmark`. The run's data and checkpoints therefore sit where those modules keep them:
`generator_raft/data/<name>`, `generator_raft/checkpoints/<name>`, `generator_dpo/data/<name>_pairs`,
`generator_dpo/checkpoints/<name>_dpo`. Renders, scores, logs and reports are in this folder.

Not wired: voice-token arms (E) in the final eval; the pipeline stops with a message if one is configured.
