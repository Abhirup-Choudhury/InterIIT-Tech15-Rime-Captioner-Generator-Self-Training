# generator_ablations: generator ablations of round 1, stage 1 (run on the night of 1–2 Dec)

Part of round 1, stage 1 (independent training of the generator); not a separate round. It covers the no-training sampler sweep and three training
tests, run in parallel. Starting point: the v2 breath-map model (`generator_f5_ctrl/checkpoints/ctrl_v2/b/final`).
Its pauses are the only ones in the real range (−44.8 dB vs real −37 to −51; v1 is at −65 to −81 dB).

```
bash run_ablations.sh --smoke        # every stage of every job on tiny data (~30-40 min)
bash run_ablations.sh                # the night: 4 jobs in parallel (GPU 1: sweep + grow, GPU 2: supb + growffn)
bash run_ablations.sh --gpus 1 2     # GPU A and GPU B
bash run_ablations.sh --only grow    # one job; resumable: run it again after a stop
bash run_ablations.sh --report       # only reports/night.md
venv/bin/python generator_methods/run.py --config generator_methods/configs/r2_grow.json --force r2:grow_probe   # redo a stage
```

| job | what | GPU | time (est.) | report |
|---|---|---|---|---|
| sweep | no training: the v2 model under guidance interval (t_lo 0.15 / 0.25 / 0.35, unguided below), APG (eta 0), CFG-Zero\* (1 zero step), matched references, the best option + references, and v1 for reference; 30 val_400 × 4 each; top 3 (pause texture inside −55 to −35 dB) → shared eval | A | ~2–3 h | `reports/r2_sweep.md` |
| grow | **test A1, GROW-RL** (`r2/grow/`): 240 updates × 16 descriptions × 8 rollouts, rewards from the scorer's own measurement code (measured pitch / timing / onset / loudness checks, soft pitch, voice spread), CER as a gate, dead-pause penalty, W2 anchor on the conditional and unconditional branches; LoRA r32 + cross-attention + map layers; checkpoints every 20; online stop rules | A | ~6 h + probes | `reports/r2_grow.md` |
| supb | **test B**: a same-speaker clip as F5's audio prompt in training (`r2/refbatch.py`, `data/pairs.json`) | B | ~1.5 h + probes | `reports/r2_supb_job.md` |
| growffn | **test C, Grow-FFN** (G-Freeze): description stage from SPRING_F5 with 8 grown FFN blocks (`generator_f5/f5desc/growffn.py`), then map stages a + b | B | ~3 h + probes | `reports/r2_growffn_job.md` |

B and C both add the teammate's loss changes and the audit's oversampling:
- the pitch consistency loss applies from t ≥ 0.35, weighted by t²;
- range and move terms are weighted ×2;
- clips with a kept rise or a range ≥ 6 st are copied ×3.

So B vs C compares the mechanism, and each vs v2 includes the loss change.

**Scoring at night.** Probes and evals use the scorer's `nojudge` profile, because the LLM judge needs about 29 GB and cannot share a GPU with training. `r2/report.py` ranks candidates on:
- the measured checks (DSP + ASR) × 5;
- intelligibility;
- voices counted among samples whose measured share is ≥ 0.8.

Stored dev-profile runs give the same numbers for the measured part, so `reports/night.md` compares candidates fairly with v1, v2, F5 + DSP and RAFT-A + DSP.

**Ignore `generator_methods/reports/r2_*.md`.** The shared runner writes them automatically, but they set our judge-free totals against judge-scored baselines, so their "NO" verdicts mean nothing. The night's comparison is `reports/night.md` (and `reports/<job>.md`).

**GROW-RL learning rates:** LoRA 2e-5 and cross-attention/map 2e-6, with a 10-update linear warm-up. In the smoke run, 2 updates at 3e-5 already moved the samples noticeably; the save/load round trip was checked exact.

**After the night:**
1. Listen (`generator_naturalness/listening/`, a set built from the finalists): the naturalness veto.
2. Run dev-profile (judge on) paired bootstraps on the finalists.

## Files

| file | what |
|---|---|
| `r2/pipeline.py` | the stages of the four jobs (generator_methods runner) |
| `r2/grow/train.py`, `reward_worker.py`, `lora.py` | GROW-RL: rollouts + update (F5 env), rewards (main venv, scorer code), LoRA with merge-on-save |
| `r2/refbatch.py`, `r2/pairs.py` | test B: prompts in training, same-speaker pairs |
| `r2/audit_maps.py` | the teammate's Phase B audit, and the oversampling weights |
| `r2/select_blocks.py` | test C block selection (FFN weight shift from SPRING_F5 to the description fine-tune) |
| `r2/report.py`, `r2/night.py` | the judge-free summaries and the night report |
| `configs/` | the job configs, the trainer configs (`grow_a1`, `ctrl_supb`, `ctrl_growffn`, `f5_growffn`), and smoke variants |

**Hooks added elsewhere** (all default-off, so existing runs compute exactly what they did):
- `f5ctrl/sampler.py`: `gi`, `apg`, `cfg_zero`, `refs`;
- the `f5-ctrl` adapter: `F5_GI`, `F5_APG`, `F5_CFGZ`, `F5_CTRL_REFS`;
- `f5ctrl/train.py`: `train.oversample`, `refs_train`, G-Freeze;
- `f5ctrl/consistency.py`: `t_weight: t2`;
- `f5desc/train.py` and `model.py`: `grow_ffn`;
- `generator_eval` settings: the `nojudge` profile.

Backups of the edited files are `*.bak_20261201`.

## Audit result (Phase B, `runs/audit/audit.json`)

Share of pitch-claim frames that survive the audio check in the training maps:

| claim | survival |
|---|---|
| rise | **0.34** |
| fall | 0.74 |
| level | 0.85 |
| stated move size | 0.64 |
| range | 0.91 |
| pitch level | 0.96 |

The model hardly ever saw a "known" rise, which fits the 59 % of requested rises that come out as falls. 8,150 clips are oversampled ×3.

## Limits (counted, never silent)

- GROW-RL prompts: train clips ≤ 12 s only (19,060 of 24,530; the 5,470 longer ones are left out).
- Test B pairs: 14,384 of 24,530 clips have a same-speaker partner of 2–6 s. 5,505 have no speaker id and 4,641 have no partner in range; those clips train with no prompt.
- The sweep's reference arms run one sample per pass. F5 is not padding-invariant, so this is slower, not different.
