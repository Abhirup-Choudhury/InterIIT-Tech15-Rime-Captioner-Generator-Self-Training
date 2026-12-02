# Reproducing team 9786's Track 2 work (captioner ⇄ generator, Hindi + Tamil)

This page lists every command needed to rebuild the models and to rerun the evaluations: environments, data checks,
round 0 and round 1, and evaluation.

**The rounds.** There are two: **round 0** (zero-shot public models, the baseline) and **round 1**, the only training
round. Round 1 has three stages, all inside the one round:

| Round 1 stage | What happens | Models / output |
|---|---|---|
| stage 1: independent training | captioner SFT then GRPO; generator map v2 | c1, g1 (intermediate checkpoints of round 1) |
| stage 2: combined RL (`loop/`) | each model trains with a reward that includes the other model's evaluation | **c2, g2: the final round-1 models** |
| stage 3: upsampling | per model: weakest 5% ×2, easiest 5% removed | the training list for the next round |
 Every command was run on this
machine (2× RTX 6000 Ada 48 GB) unless it is marked **not re-run** and comes with the reason.

## 0. What you get, and what you must bring

**Released models** are merged, standalone folders, with no adapters. Each folder holds `SHA256SUMS` and a
`MODEL_CARD.json` that states its lineage. Keep them anywhere and pass their paths to the scripts.

**Distributed:** one captioner, `captioner_c2_combined` (the final round-1 captioner, after stage 2), and the two
generators. The independent captioner c1 and every captioner adapter (SFT, GRPO, combined-loop LoRA) are **not
distributed**. c1 is listed below because it is c2's parent and the reference in the §7.1 comparison. Its recorded
results are in `reports/captioner_eval_c1_vs_c2_n64/`.

| Round / stage | Folder | What it is | Lineage |
|---|---|---|---|
| round 0 | (public, not trained) | captioner baseline | `OpenMOSS-Team/MOSS-Audio-8B-Instruct` @ `d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d`, zero-shot |
| round 0 | (public, not trained) | generator baseline | `ai4bharat/indic-parler-tts` @ `660bc53c64ae83150613264111708a0465211237`, zero-shot |
| round 1, stage 1 | `captioner_c1_sft_grpo` (*not distributed*) | captioner after independent training | MOSS-Audio-8B-Instruct → SFT (round-1 LoRA, merged) → GRPO run6k step 200 (merged) |
| round 1, stage 1 | `generator_g1_mapv2` (*not distributed*) | generator after independent training | SPRING_F5 → f5_v1 (description cross-attention) → map v1 → **map v2** (`ctrl_v2/b/final`) |
| round 1, stage 2 (final) | `captioner_c2_combined` | **final captioner** | c1 → combined loop run `alt6k_v2`, best held-out checkpoint (step 40), merged |
| round 1, stage 2 (final) | `generator_g2_combined` | **final generator** | g1 → combined loop run `alt6k_v2`, the generator the loop exported as best on its held-out score (step 20; see §5) |

On the build machine they are in `release/`; anywhere else, set their paths (below). `python repro/verify_models.py DIR ...` checks a copy
against its `SHA256SUMS` and prints its lineage.

**Nothing large is in this repository.** You download the data and the models yourself, to any paths, then name
those paths in one file. Every script reads it:

```bash
cp repro/paths.example.env repro/paths.env      # or keep it anywhere: export RIME_PATHS=/my/paths.env
$EDITOR repro/paths.env                         # fill in what you have; leave the rest empty
rime_grpo/.venv/bin/python repro/link_paths.py  # optional: shows what is linked where (every script runs it itself)
```

| Variable | What | Needed for |
|---|---|---|
| `RIME_DATA_ROOT` *or* the 7 variables below | one folder holding all of the following | everything |
| `RIME_DATASET_22K` | `dataset_22k.sqlite`: the 22k reference-claims DB (a ZIP) | evaluation, combined training |
| `RIME_SAMPLE_10K`, `RIME_SAMPLE_20K` | the 10k (training) and 22k clip-id lists | everything |
| `RIME_QA_ANCHORS` | `qa_anchors.zip`, the QA-anchor bank | captioner GRPO |
| `RIME_FEATURES_DB`, `RIME_PIPELINE_DB` | `features.sqlite` (measurements, transcripts), `pipeline.sqlite` (reference descriptions) | everything |
| `RIME_AUDIO_DIR` | folder of `<clip_id>.flac` (16 kHz mono, 22,028 files) | everything |
| `RIME_C2`, `RIME_G2` | the distributed model folders (`repro/download_models.sh`, Google Drive) | evaluation, upsampling |
| `RIME_C1`, `RIME_G1` | only if you rebuilt c1 / g1 (not distributed) | paired comparisons, the combined loop |
| `RIME_C1` | c1, only if you rebuilt it (§3; not distributed) | the c1-vs-c2 comparison; starting the combined loop |
| `RIME_MOSS_BASE` | MOSS-Audio-8B-Instruct, if already downloaded | captioner SFT |
| `RIME_SFT_TRAIN_TX` | `train_tx/truth.jsonl` of the round-1 data notebook 07 | captioner SFT |
| `RIME_GEN_TRAIN_DATA` | generator training set (`manifest.csv` + `audio/`) | generator training |
| `RIME_PUBLIC_MODELS` | public generator/scorer models, if fetched with `repro/gen/fetch_public_models.py --dest DIR` | generator, generator evaluation |
| `RIME_RELEASE_DIR` | where training writes merged release folders (default `release/`) | training |

`repro/link_paths.py` checks that each given path exists. It then puts a **symlink** at the place in the repository
where the team's code reads it from (for example `rime_grpo/data/audio`, `rime_grpo/dataset/features.sqlite` and
`dataset_22k.sqlite`). It copies nothing and never touches your folders. If a place already holds other real data, it
stops rather than replacing it. Environment variables override the file.

Model paths can also be given per command (`--model c1=DIR`, `--generator g1=DIR`, `--captioner DIR`). When they are
left out, the scripts take `RIME_C1` / `RIME_C2` / `RIME_G1` / `RIME_G2`.

**Keys.** Put them in `rime_grpo/.env` and never commit or print them:
- `OPENROUTER_API_KEY`, used by the rubric converter (captioner evaluation), the GRPO examiner and the loop converter
  (training). The generator evaluation uses no API: its judge is the local `Qwen/Qwen2.5-Omni-7B`.
- `HF_TOKEN`, used for the downloads (Indic Parler-TTS is gated).

## 1. Environments

```bash
repro/setup_envs.sh core               # rime_grpo/.venv (py3.11, vllm 0.34.0, torch 2.14 cu130, transformers 5.22.2,
                                       # peft 0.22.0) + loop/.deps (pinned extras); runs rime_grpo's 36 unit tests
repro/setup_envs.sh generator-models   # public generator + scorer weights at pinned revisions (sha256-checked)
repro/setup_envs.sh sft                # only to re-run SFT: transformers 4.57.1 / peft 0.17.1 stack + local wheels
repro/setup_envs.sh generator-train    # only to retrain the generator: its main venv + F5 env (py3.12, torch 2.11 cu128)
```

Every evaluation, the combined loop and the resampling run in `rime_grpo/.venv`. Never use NCCL or tensor parallelism
across the two cards: a TP=2 run hung and the GPU needed a reset. The trainers exchange gradients over a Unix socket.

## 2. Data check

```bash
rime_grpo/.venv/bin/python repro/check_data.py     # every file present; sha256 of the id lists / QA bank / 22k DB
```

The data changed while the project went on, but it is now fixed to this 22k sample and this QA bank. The checker
compares against the hashes of the data the released models used, and prints `DATA OK`.

## 3. Round 1, stage 1 (independent training): captioner SFT, then GRPO → c1

```bash
repro/train_captioner.sh base         # MOSS-Audio-8B-Instruct @ d4dc5a6d… -> rime_grpo/models/moss-audio-8b-instruct
repro/train_captioner.sh sft-env sft  # SFT notebook, unchanged, both GPUs  (SFT_TRAIN_TX=/path/train_tx/truth.jsonl)
repro/train_captioner.sh merge-sft    # -> rime_grpo/models/moss_round1
repro/train_captioner.sh grpo         # rime_grpo ./train --check, then run6k
repro/train_captioner.sh merge-grpo   # -> models/moss_r1_grpo200
repro/train_captioner.sh release      # -> release/captioner_c1_sft_grpo (+ c2)
```

**SFT** (round 1) runs `captioner_sft_round1.ipynb` without changes.
- Paths are passed through the notebook's own `TX_ABSOLUTE` / `TX_WORK`. `TX_TEST_CFG` (which the notebook merges
  into its `cfg.json`) puts one replica on each 48 GB card, so ACCUM 8 × 2 replicas = batch 16, as on Kaggle (4× L4),
  and removes the Kaggle session deadline.
- Settings: LoRA r32 / α64 / dropout 0.05 on all LLM projections, `audio_adapter` and the DeepStack mergers (91.3M
  parameters); lr 1e-4, 100 warm-up steps, cosine to 0.1×; 1 epoch = 2,908 steps; seed 1234; 5% of speakers held out.
- Result of the original run: held-out loss 0.12771 (short 0.06798, full 0.18745) at step 2,908.
- The trained adapter is `models/round1_lora/`. `merge_round1.py` checks its sha256 against
  `rime_grpo/results/round1/round1_manifest.json`.

**GRPO** (`rime_grpo/`, see `rime_grpo/TRAINING_GUIDE.md`):
- Run: 375 steps on 6,000 clips of `sample_10k` (16 clips × G=8 per step), lr 6e-5, β_KL 0.06, temperature 0.8.
- Reward: 1.0·ESR + 0.5·ECTR + 0.2·length, scored by the examiner `qwen/qwen3.7-flash` (OpenRouter, prompt v4).
- Cost: 10.3 h, $5.42.
- The held-out reward peaked at step 200 (1.250 against 1.141 at step 0), so `adapter_step200` is the one merged.

**Not re-run here:**
- SFT needs `train_tx/`, which is not on this machine.
- GRPO uses an API examiner and vLLM sampling, so a rerun gives a statistically similar adapter, not a bit-identical one.

The released c1 is the original merge. Its shard hashes are recorded in `merge_info.json`.

## 4. Round 1, stage 1 (independent training): generator → g1 (map v2)

```bash
repro/train_generator.sh envs
repro/train_generator.sh parser ctrl-v1 ctrl-v2     # needs generator_map_v2_code/data/train_25k (provided separately)
repro/train_generator.sh release                    # -> release/generator_g1_mapv2
```

`generator_map_v2_code/README.md` §1–2 gives the architecture and every step. In short:
- SPRING_F5 (F5-TTS v1, 336M) plus Indic Parler-TTS's frozen Flan-T5 description encoder through cross-attention.
- DurNet predicts the length.
- A 19-channel control map, parsed from the description, enters through FiLM.
- Stage b is trained with flow matching plus 0.2 × a consistency loss.

The intermediates of v1 were deleted after v2 was built, so a full rebuild runs all three stages in order (about 16 h
on one GPU). **Not re-run here:** `train_25k` is not on this machine.

## 5. Round 1, stage 2 (combined RL: captioner ⇄ generator loop) → c2, g2, the final models

```bash
repro/train_combined.sh check prepare
repro/train_combined.sh alt6k_v2                    # the run that produced c2
repro/train_combined.sh phased13h phased13h_v2      # the phased runs (generator checkpoints for g2)
repro/train_combined.sh release                     # c2 + g2 release folders
```

c1 is not distributed, so rerunning the loop first needs c1 rebuilt by §3; its SFT step needs the notebook-07 data.
The loop starts from c1 and g1, taken from `RIME_C1` / `RIME_G1` when they are set (a g1 bundle is made loadable in
`repro/_work/start/`), else from the in-repository training outputs. `prepare` also builds the captioner's clip pool.
- **P1** trains the captioner (reward 0.6·claim + 0.4·audio round trip + 0.2·length).
- **P2** trains the generator (GROW-RL: DSP relevance, heard facts, voice spread, CER gate).
- The two phases never use the same batch. Every run lives in `loop/runs/<run>/`. Configuration is in
  `loop/configs/*.yaml`.

What happened in each run:

| Run | Pattern / settings | End |
|---|---|---|
| `alt6k_v2` | P1/P2 alternate each step, 32-clip batches, lr 2e-5 (`run6k_1pass_safe.yaml`) | drift guard at half-step 41. Best captioner: step 40, 7.682/10 (+0.150 [+0.025, +0.279] vs step 0) |
| `phased13h` | 12 P1 steps (generator frozen), then 9 P2 steps (captioner frozen), repeated (`run13h.yaml`) | stopped by hand after step 31 |
| `phased13h_v2` | fork of phased13h at step 24 with a stronger KL and half the learning rate | stopped at step 124: every converter call failed |

None of these runs finished, so no run has a `final/` folder. The released combined models are the checkpoints
each loop exported as best by its own held-out score (64 clips, `loop/data/test64.txt`, `loop/runs/<run>/scores.csv`):

- **c2** = `alt6k_v2/best/captioner_lora` (step 40): 7.682/10, +0.150 [+0.025, +0.279] vs step 0.
- **g2** = `alt6k_v2/best/generator` (step 20): DSP relevance 0.3611 vs 0.3589 at step 0, +0.003 [−0.003, +0.009].
  This gain is **not significant**. It is the only saved generator checkpoint with step > 0 that has a held-out
  score. Training-batch rewards come from a different batch each step, so they cannot rank checkpoints.
  `repro/gen/select_g2.sh` reproduces this choice.
- A screen of 3 checkpoints with the full generator evaluation (64 `calib200` items, k=2) found them identical within
  noise. Relevance /5, diversity /2 and intelligibility /1 were g1 3.673 / 0.075 / 0.959, best@20 3.674 / 0.072 / 0.959
  and step 18 3.669 / 0.059 / 0.960. The screen was stopped there (results: `repro/_work/gen_eval/select64_k2`).

## 6. Round 1, stage 3: upsampling (the training list for the next round)

```bash
# (a) reuse finished evaluations: no inference, seconds (what was run; the 64 clips of §7)
repro/upsample/run_upsample.sh --from-eval rime_grpo/evaluation/results/c1_vs_c2_n64_s2026 --captioner-key c2 \
    --generator-scores reports/generator_eval_cap64/g2_per_item.csv --out runs/upsample/eval64
# (b) score a training pool from scratch (captions + renders), for a real round
repro/upsample/run_upsample.sh --captioner /path/captioner_c2_combined --generator /path/generator_g2_combined \
    --out runs/upsample/pool --n 0             # --n 0 = the whole pool (loop/data/train.txt)
```

For each model the script:
1. takes a per-clip score. For the captioner this is its rubric v3 score. For the generator it is the per-item score
   of its renders of the clip's reference description.
2. upsamples the model's weakest 5% (×2, ceil(0.05·n) clips) and removes its easiest 5%. A clip that one model wants
   upsampled is kept upsampled even when the other model would remove it.

The captioner ranking is `captioner_upsampling/select/select_upsample.py`, run unchanged. The outputs are
`selection/next_round_manifest.csv` (each clip's source and labeler), `next_round_expanded.txt` and `selection_info.json`.

**Run on the 64 evaluation clips, reusing §7's scores** (`runs/upsample/eval64/`; captioner c2, generator g2; no new
inference; seconds):

| model | upsampled ×2 (bottom 5%) | removed (top 5%) |
|---|---|---|
| captioner (rubric /10) | 4 clips at or below 5.59 | 4 clips at or above 8.93 |
| generator (per-item total /8) | 4 clips at or below 4.04 | 4 clips at or above 5.32 |

Combined: 7 clips upsampled (one clip was in both models' bottom 5%), 49 kept and 8 removed, which gives 63 training
copies. `next_round_manifest.csv` gives each clip's action, the reason, both scores and percentiles, and the source and
labeler of its audio, transcript, reference description, claims and scores.

On held-out clips this demonstrates the mechanism. For a real round, command (b) runs it on the training pool.
An earlier captioner-only run on 100 pool clips (`runs/upsample/test100/`) selected 5 to upsample and 5 to remove.

## 7. Evaluation (fixed: 64 items per model)

### 7.1 Captioner

```bash
repro/eval_captioner.sh --model c2=/path/captioner_c2_combined --tag c2_n64                 # the distributed captioner
repro/eval_captioner.sh --model c1=/path/captioner_c1_sft_grpo --model c2=/path/captioner_c2_combined --tag c1_vs_c2
                                                    # the comparison below: needs c1 rebuilt by §3 (not distributed)
```

The c1-vs-c2 run below is recorded in `reports/captioner_eval_c1_vs_c2_n64/`: the comparison, per-clip scores, run
info and the full results tarball (captions, claims, rubric facts), with `SHA256SUMS`. Anyone holding only c2 can
rerun c2's row on the same 64 clips (same seed, same exclusion list) and compare it with the recorded c2 row. c1's row
and the paired difference cannot be rerun without c1.

- **Clips:** 64 held out (seed 2026), drawn from the 22k ground truth minus `rime_grpo/sample_10k.txt`, which holds
  every clip any released model trained on.
- **Captioning:** greedy, `max_new_tokens` 1024, vLLM on one GPU.
- **Scoring:** the frozen converter `deepseek/deepseek-v4-flash-0731` (prompt v7, about $0.0005 per caption), then
  rubric v3.0.0 with the lexical judge. Scores are out of 10, with a paired bootstrap and Wilcoxon-Holm against the
  first model.
- **Before scoring:** the wrapper checks the model folders, then checks that the rubric reproduces its 200-clip
  reference run (`repro/check_rubric.py`).
  - That check compares line endings normalised and floats to 1e-9. The bundled `verify_reproduce.py` asks for byte
    identity, but its reference files were written on Windows, so it fails on Linux even though every score is the same.

**Converter provider.** The frozen converter is pinned to the OpenRouter provider `baidu/fp8`. On 2026-12-02 that
provider rate-limited almost every call (HTTP 429), so the evaluation runs it on `siliconflow/fp8`: same model, prompt,
schema and post-processing; only the provider differs. The evaluator's `--converter-provider` option does this through
a copy of `config.toml` in the results folder, recorded in the run info. `CONVERTER_PROVIDER=` (empty) brings back the
frozen pin. A burst of test calls on 2026-12-02: `baidu/fp8` refused 8 of 8 with HTTP 429; `siliconflow/fp8` and
`alibaba` answered 8 of 8.

**Result** (`rime_grpo/evaluation/results/c1_vs_c2_n64_s2026/comparison.md`; 64 clips: 41 Tamil, 23 Hindi):

| model | rubric score /10 | 95% CI |
|---|---|---|
| c1 (SFT + GRPO) | 7.38 | [7.06, 7.68] |
| c2 (combined) | 7.60 | [7.33, 7.84] |
| reference descriptions (teacher) | 9.04 | [8.92, 9.14] |

c2 − c1 = **+0.22** points [+0.01, +0.43] (paired bootstrap), with 31 wins, 12 ties and 21 losses. The Wilcoxon-Holm
test gives p = 0.079, which is not significant at 0.05. By language: Tamil +0.37, Hindi −0.05. The largest type gains
are space (+1.34), change (+0.69) and subtext (+0.56); addressee falls by 0.21. Only clip sampling enters the interval;
converter randomness does not.

### 7.2 Generator

```bash
rime_grpo/.venv/bin/python repro/gen/make_gen_items.py \
    --clips rime_grpo/evaluation/results/c1_vs_c2_n64_s2026/clips.txt --out reports/items_cap64.jsonl
# g1 is not distributed: rebuild it first (§4)
repro/eval_generator.sh --generator g1=/path/generator_g1_mapv2 --generator g2=/path/generator_g2_combined \
    --items reports/items_cap64.jsonl --out reports/generator_eval_cap64
```

- **Items:** the same 64 held-out clips as §7.1 (23 Hindi, 41 Tamil). Each item is the clip's transcript (the text)
  plus its reference description (the request), so no generator trained on them. Items sha256 `ab1d1dcf…`, recorded in
  `eval_info.json`.
- **Rendering:** k = 10 samples per item, fixed seeds, 32 Euler steps, CFG 2, rescale 0.7, then the DSP post-stage
  (part of the generator system; the run records which samples it edited).
- **Scoring** (`generator_eval`, profile dev): relevance /5 (DSP checks, with the LOCAL audio-LLM judge
  `Qwen/Qwen2.5-Omni-7B` @ `ae9e1690` for the claims DSP cannot measure; no API, fetched by
  `repro/gen/fetch_public_models.py --only qwen_omni_judge`); diversity /2 (distinct ECAPA speakers among
  samples that pass relevance); intelligibility /1 (1 − CER from IndicConformer-600M). Total /8. Naturalness is not
  scored (it is a listening test).
- **Time:** about 40 min per generator on one GPU, plus the local judge (Qwen2.5-Omni-7B, ~22 GB in bf16).

**Recorded result, with the hosted judge used before the switch to the local judge** (`reports/generator_eval_cap64/`).
The submitted code scores with the local judge only; the final numbers are recomputed with it for the report. DSP
checks and CER do not depend on the judge; only the judge-routed checks (about 30%) can move:

| generator | total /8 | relevance /5 | diversity /2 | intelligibility /1 | CER | samples DSP-edited |
|---|---|---|---|---|---|---|
| g1 (map v2, independent) | 4.681 | 3.587 | 0.131 | 0.963 | 0.037 | 377 / 640 |
| g2 (combined loop) | 4.686 | 3.586 | 0.138 | 0.962 | 0.038 | 379 / 640 |

g2 − g1 = **+0.006** [−0.038, +0.051] out of 8 (paired over items), with 29 wins and 34 losses. **The two generators
are the same within noise.** This fits the training record: g2 is g1 after 10 small GROW-RL updates in the combined
loop, and its weights moved by about 1.5e-4 (relative L2).

## 8. Known gaps (stated, not hidden)

- **SFT:** the notebook is here, but its training set `train_tx/` (notebook 07) is not. The SFT adapter is the one
  trained on Kaggle (sha256-pinned).
- **Generator training:** g1 (map v2) was trained on a separate machine and received here as a checkpoint, used
  unchanged (`release/generator_g1_mapv2/ema.pt` is byte-identical to the received `ctrl_v2/b/final/ema.pt`). Its
  training data `train_25k`, its eval sets and the v1 intermediates are not here, so §4 records the commands that
  produced it but was not re-run. The only generator training on this machine is GROW-RL inside the combined loop (§5).
  A standalone GROW-RL run (no captioner in the reward; `generator_map_v2_code/generator_ablations`) was run once on the
  generator-training machine as an ablation of round 1, stage 1; it stopped itself at update 15 and no released model
  comes from it.
- **Distributed models:** only the round-1 final models, c2 and g2 (Google Drive, `repro/download_models.sh`, every
  file checked against `repro/model_hashes/`). c1, g1 and every adapter are not distributed, so c1's and g1's recorded
  scores (§7) and a rerun of the combined loop (which starts from c1 and g1) need them rebuilt via §3 and §4.
- **Origin of some data:** the code that built the QA bank and the reference descriptions is not in this repository.
  Their outputs are the provided data.
- **Non-determinism:** the API examiner and converter, and vLLM sampling, make training runs statistically
  reproducible, not bit-identical. Evaluation is greedy with frozen prompts and pinned providers. The converter is
  not seed-deterministic, so expect differences of a few hundredths of a point.
- **Combined runs:** none reached its planned end (see §5). The loop code changed after `alt6k_v2` ran: the drift
  rollback, adaptive KL strength and advantage floor were added on 2026-12-02. Rerunning its config with today's
  code will not follow the same path.
- **Combined generator:** g2 = the loop's own best export (step 20), +0.003 DSP relevance over step 0 on the loop's
  held-out set, not significant. On §7.2's evaluation it equals g1 within noise.
- **Training-example manifest** (`manifests/training_examples.csv`, built by `repro/manifest/build_training_manifest.py`):
  one row per training example of every released model. The captioner's SFT set is a single aggregate row (46,540
  examples on 7,581 clips): its per-clip list (`train_tx/truth.jsonl`) is not in this repository.
- **Generator judge:** the recorded generator results (§7.2) used a hosted judge; the code now uses the local
  Qwen2.5-Omni-7B only, and the final numbers are recomputed with it.
- **Converter provider:** evaluations here ran the frozen converter on `siliconflow/fp8`, not its pinned `baidu/fp8`,
  which was rate-limiting (§7.1). Model, prompt, schema and post-processing are unchanged.

## 9. What was run from this repository before the freeze (2026-12-02)

Fresh environment (`repro/setup_envs.sh core`, exit 0; rime_grpo's tests: 34 passed, 2 skipped). The data and models
were linked with `repro/link_paths.py`. Every result below is a smoke test (a few items) of the code path. None is a
reported number.

| What | Command | Result |
|---|---|---|
| Data check | `repro/check_data.py` | all OK except `rime_grpo/qa_anchors.zip` (missing on the test machine; only captioner GRPO training reads it) |
| Public models | `repro/gen/fetch_public_models.py --check` | 8 of 8 match the pinned revisions and sha256 (incl. the local judge) |
| Release bundles | `repro/verify_models.py` | g1 (rebuilt with `repro/gen/build_bundle.py`) and g2: every file matches `SHA256SUMS` |
| Generator outputs (final, g2 + DSP) | `repro/outputs/generator_outputs.py`, 2 items, k = 2 | 4 of 4 wavs written |
| Generator evaluation, local judge | `repro/gen/geneval_run.py run --profile dev` on those 4 | complete; 4 judge calls, 0 failures, $0 spent |
| Generator outputs (round 0, Indic Parler-TTS) | `repro/outputs/round0_generator.py`, 2 items, k = 2 | 4 of 4 wavs, no placeholder |
| Generator training (§4b, continue from v2) | `python -m f5ctrl.train --config <ctrl_from_v2 with 6 steps> --stage b` | warm start from g1 (19 = 19 channels), 6 steps, held-out check, checkpoint saved; that checkpoint bundled and rendered |
| Upsampling (round 1, stage 3) | `repro/upsample/run_upsample.sh --from-eval …` | `next_round_manifest.csv` and `next_round_expanded.txt` byte-identical to the recorded run (7 ×2 / 49 kept / 8 removed) |
| Generator eval items | `repro/gen/make_gen_items.py --split test64` | identical (sha256 `f106ff9c…`) with or without `loop/data/records.jsonl` |
| Rubric self-check | `repro/check_rubric.py --example <evaluation.zip>/example_run_c1_200` | 8 / 8 PASS (c1 2.96, teacher 8.91, controls 9.88 / 0 / 0); without `--example` it is skipped with a message |
| Ground truth for the captioner evaluation | `rime_grpo/evaluation/evaluate.py extract-truth` | 21,889 clips, sha256 `52fc99f1…` with or without the reference run; with it, parity 200 / 200 identical |
| Captioner outputs (final c2, round 0) | `repro/outputs/captioner_outputs.py --recipe final` / `--recipe round0`, 2 clips each | 2 / 2 descriptions each, greedy, none cut by `max_new_tokens`; round 0's own language answer right on both. Run with `--enforce-eager` and a lowered `--gpu-mem` because other jobs shared the GPU |
| Generator outputs, 10 samples (defaults) | `repro/outputs/generator_outputs.py`, 1 description, models downloaded from the Drive link | 10 / 10 distinct wavs, 24 kHz, no clipping, no silent gaps |
| Captioner evaluation, 1 clip | `rime_grpo/evaluation/evaluate.py run --model c2=… --clips 1 --enforce-eager` (shared GPU) | every stage ran: c2 6.45, teacher 9.66, golden 10.00 (one clip; not a result) |
| Generator evaluation, 1 sample | `repro/gen/geneval_run.py run --mode train` (eval mode needs at least 2 samples per description) | complete; local judge, 1 call, 0 failures, $0 |
| Captioner prompt from raw audio | `repro/outputs/captioner_outputs.py` measurement path, 40 clips | 35 / 40 prompts identical to the stored-measurement prompts (see `repro/outputs/README.md`) |

Fixed while testing:
- `tokenizer.model` added to the pinned Indic Parler-TTS files (round 0's transformers 4.46.1 needs it).
- The round-0 Parler environment is pinned to the exact set that produced round 0
  (`generator_benchmark/requirements/parler.lock.txt`: parler-tts @ `d108732c`, torch 2.11.0+cu128, transformers
  4.46.1), installed without re-resolving.
- `build_bundle.py` no longer writes an absolute path into a model card.

Not in this repository (data and evaluation evidence, which code.zip does not carry):
- `example_run_c1_200/`, the rubric's 200-clip reference run, is in `evaluation.zip`. Set `RIME_RUBRIC_EXAMPLE`
  to its folder for the two checks above.
- `generator_map_v2_code/generator_eval/tests/fixtures/rows.json` (20 dataset rows) is not shipped. Without it, 9 of
  the scorer's test files are not collected: 49 tests pass instead of 111. With it, the 17 others that fail need the
  external naturalness-proxy file, as `repro/gen/geneval_run.py` documents.
- Build code.zip from the commit (`git archive`), not by zipping a working folder: a working folder also holds the
  environments, the linked data and models, and run products, which `.gitignore` keeps out of the commit.

Notes:
- In the core environment, IndicConformer (the CER model) runs on CPU: onnxruntime-gpu 1.20.2 needs CUDA 12 +
  cuDNN 9, the core environment is CUDA 13. It is the same model and code, only slower.
- The training smoke test ran `f5ctrl.train` in the core environment with `loop/.deps` on `PYTHONPATH` (where
  `x_transformers` is). The documented environment for generator training is the F5 environment (§4,
  `repro/train_generator.sh envs`).
- Not run here: the combined loop (`repro/train_combined.sh check` needs c1, both GPUs and an OpenRouter key) and the
  captioner evaluation (its converter needs an OpenRouter key). The captioner outputs were not run with the default
  settings (CUDA graphs, `--gpu-mem 0.85`): no GPU on the test machine had that much memory free.
