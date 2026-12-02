# Generator "map v2": code (architecture, training, inference, DSP, evaluation, ablations)

**What this generator is:** Hindi and Tamil text plus a free-text English description go in, and K samples of speech come out at 24 kHz. The model is SPRING_F5 (a flow-matching DiT trained on Indian speech), conditioned by:
- Indic Parler-TTS's frozen Flan-T5 description encoder;
- an MLP duration predictor;
- a 19-channel per-frame "control map" (pauses, pitch, rate, loudness, onsets, breaths) drawn from the description by a rule parser.

A DSP stage then adds the recording conditions (room, noise, channel, onset, loudness).

Every module resolves its paths relative to its own folder. **No weights are in this repository:** the trained generators are downloaded as release bundles (`generator_g1_mapv2` = round 1, stage 1; `generator_g2_combined` = round 1, final) and the public models with `repro/gen/fetch_public_models.py` (top-level `README.md`). `infer.py` is byte-identical in output to the benchmark adapter (max |difference| 0.0).

---

## 1. Architecture

```
description (English, free text) ──► Flan-T5-large encoder (Indic Parler-TTS's text_encoder weights, FROZEN)
                                         │ states (m tokens × 1024)            │ pooled
                                         │                                     ▼
                                         │                       duration MLP (DurNet) ─► clip length
                                         │                       (the stated length when the description gives one)
description ──► rule parser p3 ──► control map (n frames × 19 channels, 93.75 frames/s)
                                         │                      │
text (hi/ta) ──► F5 char ids ──► ConvNeXt-V2 text encoder      │
                                         ▼                      ▼
noise x0 ~ N(0, I) ──► DiT, 22 blocks (SPRING_F5, F5-TTS v1 Base, 336M, dim 1024, 16 heads)
                         input:  x_t + text emb + Linear_in(map)                        (zero-init)
                         before block i:  h ← h·(1 + scale_i(map)) + shift_i(map)        (FiLM, zero-init)
                         after block i:   h ← h + CrossAttn_i(h, [null; description])    (zero-init out-proj)
                       ──► velocity v_θ(x_t, t | text, description, map)
Euler, 32 steps (sway −1); CFG: v = v_c + 2·(v_c − v_u), the map KEPT in the unconditional branch,
guidance rescale 0.7  ──► log-mel (100 bins, 24 kHz, hop 256) ──► Vocos ──► waveform
──► [shipped system] DSP recording groups: onset, loudness, room, noise, channel ("safe")
```

**Code**

| part | file |
|---|---|
| SPRING_F5 loading, vocabulary, mel, Vocos, text prep (digits to words) | `generator_f5/f5desc/f5base.py` |
| `DescF5`: the DiT + 22 cross-attention layers + null token; F5's audio prompt (`cond`) is supported but unused by v2 | `generator_f5/f5desc/model.py` |
| frozen Flan-T5 encoder loaded from Parler's `model.safetensors` (text_encoder.*) | `generator_f5/f5desc/desc_encoder.py` |
| `DurNet` (log-length regression on pooled description + numeric features); the stated length wins | `generator_f5/f5desc/duration.py` |
| `CtrlF5`: the map layers (input linear + 22 FiLM) around `DescF5` | `generator_f5_ctrl/f5ctrl/model.py` |
| the map: channels, `from_description` (inference) / `build` + `verify` (training) | `generator_f5_ctrl/f5ctrl/maps.py` |
| the description parser (claims, phrase timeline) used by the map | `generator_parser3/p3/` |
| the sampler (CFG, map guidance, `uncond_map`, rescale; also guidance interval / APG / CFG-Zero\* / references, off by default) | `generator_f5_ctrl/f5ctrl/sampler.py` |
| ControlNet++-style consistency loss (pause / speech energy, pitch level / range / moves via PitchNet, loudness, version 2: pause floor + breath band) | `generator_f5_ctrl/f5ctrl/consistency.py` |
| PitchNet: frozen pitch reader on (noisy) mel, used only by the loss | `generator_f5_ctrl/f5ctrl/pitchnet.py` |
| benchmark adapter (`f5-ctrl`), the reference implementation of inference | `generator_benchmark/bench/adapters/f5.py` |

**Map v2 channels** (`maps.CHANNELS_V2`): pause, speech, phrase_pos, pitch, pitch_k, range, range_k, move, move_k, rise, fall, level, rate, rate_k, loud, loud_k, onset_abrupt, onset_soft, **breath**. Every value channel has a "known" flag; all zeros means nothing is known, which is also the dropped map.

**Parameters**
- DiT: 336M (frozen in RL).
- Cross-attention + null token: about 46M.
- Map layers: about 0.9M.
- LoRA r32 on the DiT for RL: 10.1M.

---

## 2. How the weights were trained (the recipe that produced `ctrl_v2/b/final`)

Data: `data/train_25k`, 25,000 clips (12.5k Hindi + 12.5k Tamil, 57.5 h, 24 kHz FLAC). Each clip has a gold description and a transcript; the manifest and the scorer's sqlite DB hold the claims. 2 % of the clips (fixed by hash) are validation.

| step | command (F5 env unless noted) | what | result |
|---|---|---|---|
| 1. mel cache | `python -m f5desc.data --config configs/f5_v1.json` (in `generator_f5/`) | log-mel, char ids, pooled descriptions | `generator_f5/data/f5_v1/` |
| 2. duration | `python -m f5desc.durfit --config configs/f5_v1.json` | DurNet, 3,000 steps | `checkpoints/f5_v1/duration.pt` (0.81 s error vs 1.66 s for a chars rule when no length is stated) |
| 3. stage xattn | `python -m f5desc.train --config configs/f5_v1.json --stage xattn` | cross-attention only, SPRING_F5 frozen, 1,500 steps, lr 3e-4 | `checkpoints/f5_v1/xattn/final` |
| 4. stage full | `python -m f5desc.train --config configs/f5_v1.json --stage full` | everything, 3,000 steps (picked s1500 by probe) | `checkpoints/f5_v1/full/s1500` |
| 5. maps v1 | `venv/bin/python -m f5ctrl.prepare --config configs/ctrl_v1.json` (main venv, in `generator_f5_ctrl/`) | map from each clip's own description, **checked against its own audio** (scorer's measurement + Praat); disagreeing parts set to unknown | `generator_f5_ctrl/data/ctrl_v1/` |
| 6. PitchNet | `python -m f5ctrl.pitchnet --config configs/ctrl_v1.json` | pitch reader on noisy mel | `checkpoints/ctrl_v1/pitchnet.pt` (median error 0.14 st) |
| 7. stage a | `python -m f5ctrl.train --config configs/ctrl_v1.json --stage a` | map layers only, 1,500 steps | |
| 8. stage b (v1) | `... --stage b` | everything, flow + 0.1 × consistency, 3,000 steps | `checkpoints/ctrl_v1/b/s1500` (v1) |
| 9. maps v2 | `venv/bin/python -m f5ctrl.prepare --config configs/ctrl_v2.json` | + breath channel, soft 50 ms pause edges | `data/ctrl_v2/`, `runs/ctrl_v2/maps.json` (breath rule for inference) |
| 10. stage b (v2) | `python -m f5ctrl.train --config configs/ctrl_v2.json --stage b` | warm start from v1 b/s1500 (breath column zero-init), flow + 0.2 × consistency (+ pause floor, breath band, range / move ×1), map kept in the unconditional drop half the time, 2,000 steps | **`checkpoints/ctrl_v2/b/final`** |

**Orchestrated version** (resumable stages, probes, evals): `bash run_f5_parser.sh` (steps 1–4) and `bash run_f5_ctrl.sh --v2` (steps 5–10). Both go through `generator_methods/run.py` (the shared runner and evaluation).

**Training details** (`f5ctrl/train.py`):
- **Loss:** rectified-flow MSE on the velocity, with x_t = (1 − t)·x0 + t·x1 and t ~ U(0, 1).
- **Dropout for guidance:** text + description dropped together with p 0.2, description alone 0.15, the whole map 0.2, each map channel group 0.15.
- **Optimiser:** AdamW (0.9, 0.98), EMA 0.999, bf16 autocast, activation checkpointing, 24,000 frames per batch.
- **Peak memory:** about 17 GB.

---

## 3. Inference

```bash
generator_benchmark/envs/f5/bin/python infer.py --text "<Hindi text>" --description "<description>" --lang hi --k 10 --out out/
```

```python
from infer import MapV2Generator
g = MapV2Generator()                          # loads ctrl_v2/b/final, DurNet, Flan-T5, Vocos
wavs = g.generate(text, description, "hi", k=10, seed=0)   # 10 × float32 @ 24 kHz
```

- **Speed:** 32 steps × 2 passes (CFG).
- **Batching:** the K samples of a description form one batch. F5 is not padding-invariant, so never batch different lengths together.
- **Recording DSP (part of the shipped generator, included):** `apply_dsp.py` runs it on a folder of samples:
  ```bash
  venv/bin/python apply_dsp.py --src out_raw --items items.jsonl --out out_dsp --k 10   # main venv, CPU
  ```
  It needs no model: rule-based claims, then Praat and numpy rendering, seeded per sample. Tested to reproduce the stored v2 "+ rec DSP" renders byte for byte. Groups "safe" (onset, loudness, room, noise, channel) are the ones every "+ rec DSP" number used; "all" adds DSP pause cutting and pitch shifting (the unnatural ones, not used with the map model).
- **How the DSP works:** the shipped system renders the "safe" DSP groups after generation, driven by the description's claims from the rule converter. The code path is `generator_methods/methods/evalset.py: dsp()` → `generator_raft_dsp/rdsp/system.py: render_eval` → `generator_claims/conv/dsp_io.py` → `generator_dsp/dsp/`.

---

## 4. Weights (not in this repository)

- **Ours:** the release bundles `generator_g1_mapv2` (round 1, stage 1: this map-v2 model, `ctrl_v2/b/final`) and `generator_g2_combined` (round 1, final: after the combined loop), each with `SHA256SUMS` and `MODEL_CARD.json`. Download and checks: top-level `README.md`; `repro/lib/gen_bundle.py` loads a bundle.
- **Public** (pinned revisions, sha256 per file in `repro/gen/public_models.json`; `repro/gen/fetch_public_models.py`): SPRING_F5 (code + vocab; its weights are replaced by ours), Vocos, Indic Parler-TTS (only the frozen Flan-T5 description encoder is used), the Flan-T5 tokenizer, and the scorer's IndicConformer-600M, ECAPA, mHuBERT-147 and the local judge Qwen2.5-Omni-7B.
- **Bundle contents:** `ema.pt` (the whole network), `meta.json`, `f5_base/meta.json` (architecture only), `duration.pt`. The training-only files of the stage-1 recipe, the PitchNet (`ctrl_v2/pitchnet.pt`) and the breath rule (`runs/ctrl_v2/maps.json`), are **not** in the bundles: section 2's recipe produces them (`f5ctrl.pitchnet`, `f5ctrl.prepare`).
- `meta.json` files store absolute paths from the training machine; `relocate()` (`f5desc/paths.py`, `methods/common.py`) re-roots any missing absolute path at its first `generator_*` folder.

## 4b. Continue training from v2 (e.g. on the upsampled list of round 1, stage 3)

To continue training the map model from `ctrl_v2/b/final` (g1) on new data, for example the training list that round 1's upsampling stage writes. Everything below is in this bundle except that data.
1. **Mel cache** for the round's clips (F5 env, in `generator_f5/`): `python -m f5desc.data --config <copy of configs/f5_v1.json with a new name and the round's data>`. `f5ctrl.train` reads the cache named by the config's `f5_run`.
2. **Training maps v2** (main venv, in `generator_f5_ctrl/`): `python -m f5ctrl.prepare --config configs/ctrl_from_v2.json`. Each clip's map is checked against its own audio with the scorer's measurement code, which is included.
3. **PitchNet:** copy `checkpoints/ctrl_v2/pitchnet.pt` to `checkpoints/ctrl_from_v2/pitchnet.pt`. Copy `runs/ctrl_v2/maps.json` to `runs/ctrl_from_v2/maps.json`, unless step 2 wrote a new one.
4. **Train** (F5 env, in `generator_f5_ctrl/`): `python -m f5ctrl.train --config configs/ctrl_from_v2.json --stage b`. It warm-starts every weight from `ctrl_v2/b/final` (the log says "architecture from …/meta.json; all weights from …ctrl_v2/b/final"). Before training, the warm-started model was checked equal to v2: max parameter difference 0.0.
5. **Not the round's RL step:** round 1's combined RL (captioner ⇄ generator) is `loop/` at the repository root. `generator_ablations/r2/grow/train.py` is GROW-RL, a generator-only ablation of round 1, stage 1 (section 6).

## 5. Environments

- **F5 env** (model, training, inference): Python 3.12, torch 2.11 + cu128, transformers 5.24, vocos 0.1, x-transformers 2.17, torchdiffeq, indic_numtowords. Full list: `requirements_f5_env.txt`.
- **Main venv** (scorer, DSP, runner, reward worker): `requirements_main_venv.txt`. Needs parselmouth, pyarrow, speechbrain (ECAPA), onnxruntime (IndicConformer ASR).
- **Scorer models** (`generator_eval/models/`): IndicConformer-600M, ECAPA, mHuBERT. The Qwen2.5-Omni-7B judge is needed only for the `dev` profile; `nojudge` skips it.

## 6. GROW-RL: a generator-only RL ablation (round 1, stage 1)

Round 1's combined RL, where each model's reward includes the other model's evaluation, is `loop/` at the repository root. The GROW-RL code here is a separate, generator-only ablation run during stage 1.

`generator_ablations/r2/grow/` is GROW-RL (arXiv 2608.03215): advantage-weighted flow matching, with no SDE and no log-probabilities.

**How it works:**
- `train.py` (F5 env) draws G = 8 rollouts per description with the shipped sampler (16 steps).
- `reward_worker.py` (main venv) scores every rollout with the scorer's own measurement code.
- The update is Σ_k w_k·‖v_θ − (x1 − x0)‖² + β‖v_θ − v_ref‖² on the conditional velocity, plus the same anchor on the unconditional branch. w_k is the per-group z-scored sum of the reward streams; β = 0.025.
- Trainable: LoRA r32 + cross-attention + map layers.
- On save, the LoRA is merged, so checkpoints load like any map model.

**Plugging in the captioner's evaluation:**
1. In `reward_worker.py`, compute a per-sample `cap` value. For example: caption the rollout, parse the caption with `generator_parser3/p3`, and take the share of target claims the caption agrees with, on the attributes the captioner can actually distinguish.
2. Return `cap` in each sample dict.
3. In `train.py: group_weights`, add `"cap": np.array([...])` to `streams`, and give it a weight in the config (`grow.weights.cap`).

Group normalisation and the CER gate apply to it automatically.

**Status:**
- Run once (1–2 Dec): it stopped itself at update 15 of 240 when Tamil CER rose past its guard; the checkpoint scores like v2 (`generator_ablations/README.md`).
- The online stop rules (CER, broken audio, dead pauses, voice similarity) are part of `train.py`.
- Test B (same-speaker reference prompts in training, `r2/refbatch.py`) and test C (Grow-FFN, `generator_f5/f5desc/growffn.py`) are in the same folder.

## 7. Known numbers and limits (for the report)

On the shared evaluation (100 eval_500 descriptions × 4, our scorer, dev profile):

| system | total / 8 |
|---|---|
| **v2 + recording DSP** | **4.742** |
| v2 raw | 4.514 |
| v1 + recording DSP (pauses near digital silence, −57 to −81 dB) | 4.801–4.810 |
| F5 + full DSP | 4.738 |
| Parler RAFT-A + full DSP | 4.672 |

**Why v2 despite the lower total:**
- Its pauses are the only ones in the real-speech range: −44.8 dB, with breaths and 32 dB onsets, against −37 to −51 / 29–40 dB in real clips.
- It has the best intelligibility: CER 0.021 / 0.054, better than the real recordings at 0.042 / 0.091.

**What v2 loses** (`generator_analysis/reports/loss_breakdown.md`):
- pitch checks: 0.44 met;
- measured pause durations: 0.70, because breaths shorten the measured gaps;
- voices: about 1.3 among 4 samples.

**Where the pitch problem comes from:** the training-map audit (`generator_ablations/runs/audit/audit.json`) finds only 34 % of rise frames survive the audio check, against 74 % of falls. This explains rises coming out as falls.

**Naturalness** has blind listening sets (`generator_naturalness/listening/map_v2/`) but no completed ratings yet. Rate them before quoting naturalness in the report.

## 8. Not in this bundle

- Data: train_25k audio, eval sets, the scorer's DB, mel and map caches.
- Public weights (section 4) and the scorer's public models.
- Runs, logs and reports.
- Kaggle and API keys: none are used. `generator_eval/.env.example` is a template only.

The public SPRING_F5 repository (its `f5_tts` code and checkpoint) is not vendored here: `repro/gen/fetch_public_models.py --only spring_f5` downloads it at the pinned revision to `generator_f5/models/SPRING_F5`, where the code expects it.
