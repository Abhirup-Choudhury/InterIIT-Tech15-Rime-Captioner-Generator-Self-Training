# Team 9786: Track 2; a captioner and a generator that improve each other (Hindi + Tamil)

- **Captioner:** audio of <= 30s → a free-text English description.
- **Generator:** text + description → speech at 24 kHz.

The step-by-step guide for every part is `REPRODUCE.md`.


## Contributors:
1. [@Abhirup-Choudhury](https://github.com/Abhirup-Choudhury)
2. [@priyanshkeshari](https://github.com/priyanshkeshari)
3. [@Jeevesh23](https://github.com/)
4. [@AkshatRai07](https://github.com/AkshatRai07)
5. [@RahulGupta2116](https://github.com/RahulGupta2116)
6. [@CodeitupwithSatya](https://github.com/CodeitupwithSatya)
7. [@shivanshtiwari1911](https://github.com/shivanshtiwari1911)
8. [@Shreyas-Khanra](https://github.com/Shreyas-Khanra)
---
### Technical Presentation: [click here](https://abhirup-choudhury.github.io/InterIIT-Tech15-Rime-Captioner-Generator-Self-Training/presentation.html)
### Technical Report: [click here](https://abhirup-choudhury.github.io/InterIIT-Tech15-Rime-Captioner-Generator-Self-Training/technical_report.pdf)
---
## 1. Systems and weights

There are two rounds: **round 0** (zero-shot baselines) and **round 1**, the only training round. Round 1 has three
stages: (1) independent training, (2) combined RL, where each model's reward includes the other model's evaluation,
and (3) upsampling, which writes the training list for the next round. c1 and g1 are intermediate checkpoints of
round 1; **c2 and g2 are the final round-1 models**.

| Round / stage | Captioner | Generator |
|---|---|---|
| round 0 (baseline) | MOSS-Audio-8B-Instruct, zero-shot (`OpenMOSS-Team/MOSS-Audio-8B-Instruct` @ `d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d`) | Indic Parler-TTS, zero-shot (`ai4bharat/indic-parler-tts` @ `660bc53c64ae83150613264111708a0465211237`) |
| round 1, stage 1: independent training | `captioner_c1_sft_grpo`: round-0 model + SFT LoRA + GRPO (merged); intermediate, not distributed | `generator_g1_mapv2`: SPRING_F5 + description cross-attention + 19-channel control map; intermediate, not distributed |
| round 1, stage 2: combined RL (**final**) | `captioner_c2_combined`: c1 + the combined loop's best captioner (merged) | `generator_g2_combined`: g1 + the combined loop's best generator (LoRA merged) |
| round 1, stage 3: upsampling | the next round's training list (`repro/upsample/`) | (same list: one joint selection) |

Each released folder holds `SHA256SUMS` (every file) and `MODEL_CARD.json` (lineage). Check a download with
`python repro/verify_models.py DIR`.

**Download** (Google Drive; the two released models, round 1 final):

```bash
repro/download_models.sh --dest /path/models    # -> captioner_c2_combined/ generator_g2_combined/
```

| Folder | What | Link |
|---|---|---|
| `captioner_c2_combined` | round 1, stage 2: the final captioner (merged Hugging Face folder, ~18 GB) | [rime_track2_models/captioner_c2_combined](https://drive.google.com/drive/folders/1S-xnqgNoT4o6d6T3wZ6b2z2rpf00OKfz) |
| `generator_g2_combined` | round 1, stage 2: the final generator (bundle, ~1.5 GB) | [rime_track2_models/generator_g2_combined](https://drive.google.com/drive/folders/1S-xnqgNoT4o6d6T3wZ6b2z2rpf00OKfz) |

The link is in `repro/model_links.env`. The script downloads every file with `gdown` (pinned in
`repro/requirements_download.txt`). It then checks that each folder's `SHA256SUMS` equals the frozen copy in
`repro/model_hashes/`, and that every file matches it (`repro/verify_models.py`). The intermediate round-1 checkpoints
c1 and g1 are not distributed: `repro/train_captioner.sh` and `repro/train_generator.sh` rebuild them.

The `MODEL_CARD.json` inside each frozen folder uses older stage names: "independent training 1: SFT" and
"independent training 2: GRPO" are round 1, stage 1, and "combined training" is round 1, stage 2. The files are left
exactly as frozen, so every hash matches.

Public models the generator loads (SPRING_F5 code and vocab, Vocos, the Indic Parler-TTS text encoder, the Flan-T5
tokenizer) and the scorer's models (IndicConformer-600M, ECAPA, mHuBERT-147, and the local judge Qwen2.5-Omni-7B) are fetched at
pinned revisions, with sha256 checks: `python repro/gen/fetch_public_models.py`.

**`HF_TOKEN` (required):** `export HF_TOKEN=<your Hugging Face read token>` before `repro/gen/fetch_public_models.py`.
The token's account must have been granted access to these two gated models (request it on each model page):
- `ai4bharat/indic-parler-tts`: the generator's description encoder, and the round-0 generator
- `ai4bharat/indic-conformer-600m-multilingual`: the generator evaluation's CER model

Every other model downloaded from Hugging Face is open: `SPRINGLab/SPRING_F5`, `charactr/vocos-mel-24khz`,
`google/flan-t5-large`, `speechbrain/spkrec-ecapa-voxceleb`, `utter-project/mHuBERT-147`, `Qwen/Qwen2.5-Omni-7B`,
`OpenMOSS-Team/MOSS-Audio-8B-Instruct`. The released models c2 and g2 come from Google Drive and need no token.

## 2. Setup

```bash
repro/setup_envs.sh core                 # main env: requirements.txt + requirements/loop_extras.txt (Python 3.11, CUDA 13.0)
repro/setup_envs.sh generator-models     # public models above
cp repro/paths.example.env repro/paths.env   # where you put the data and the model folders (REPRODUCE.md §0)
rime_grpo/.venv/bin/python repro/check_data.py   # -> DATA OK
```

- **Keys:** put them in `rime_grpo/.env`. `OPENROUTER_API_KEY` is used only by the captioner's scoring and by training:
  the rubric converter, the training examiner and the loop converter. The submitted systems call no API, and neither does
  the generator evaluation (local judge). `HF_TOKEN` is used only for Hugging Face downloads (see above for the two
  gated models it must have access to).
- **Hardware:** results were produced on 2× RTX 6000 Ada 48 GB. Each evaluation uses one GPU.
- **Other environments**, only for the steps named in them:
  - `requirements/round0_captioner_and_sft.txt`
  - `requirements/generator_train_main.txt`
  - `requirements/generator_train_f5.txt`
- **Data:** the 22k-clip sample and the QA-anchor bank are provided separately (layout and checks: `REPRODUCE.md` §0, §2).
- **Training examples:** the source and the labeler of every training example are in `training_examples.csv` at the top of this folder (an identical copy, same sha256, is in `manifests/` next to its README)
  (31,843 rows; built by `repro/manifest/build_training_manifest.py`; columns and limits: `manifests/README.md`).

## 3. One command per part (headline results)

| Part | Command | Headline result |
|---|---|---|
| Captioner evaluation | `repro/eval_captioner.sh --model c2=DIR/captioner_c2_combined` (add `--model c1=DIR/captioner_c1_sft_grpo` first for the paired comparison) | rubric v3 on 64 held-out clips: c2 **7.60** [7.33, 7.84]; c1 7.38 [7.06, 7.68]; c2 − c1 = +0.22 [+0.01, +0.43] |
| Generator evaluation | `repro/eval_generator.sh --generator g2=DIR/generator_g2_combined --items reports/items_cap64.jsonl --out reports/generator_eval_cap64` (add `--generator g1=DIR/generator_g1_mapv2` first, rebuilt with `repro/train_generator.sh`, for the paired comparison; items: `repro/gen/make_gen_items.py --clips rime_grpo/evaluation/results/c1_vs_c2_n64_s2026/clips.txt --out reports/items_cap64.jsonl`) | total /8 on the same 64 clips, k = 10: g2 **4.686**, g1 4.681; g2 − g1 = +0.006 [−0.038, +0.051] (recorded with a hosted judge; the code uses the local judge only and the final numbers are recomputed with it) |
| Round 1, stage 1: captioner (independent training) | `repro/train_captioner.sh base sft-env sft merge-sft grpo merge-grpo release` | c1 |
| Round 1, stage 1: generator (independent training) | `repro/train_generator.sh envs parser ctrl-v1 ctrl-v2 release` | g1 |
| Round 1, stage 2: combined RL (the loop) | `repro/train_combined.sh check prepare alt6k_v2 release` | c2 (loop step 40) and g2 (loop step 20): the final models |
| Round 1, stage 3: upsampling (next round's training list) | `repro/upsample/run_upsample.sh --from-eval rime_grpo/evaluation/results/c1_vs_c2_n64_s2026 --captioner-key c2 --generator-scores reports/generator_eval_cap64/g2_per_item.csv --out runs/upsample/eval64` | 7 clips upsampled ×2, 49 kept, 8 removed |
| Outputs: final captioner (c2) | `repro/outputs/captioner_outputs.py --recipe final --model DIR/captioner_c2_combined --audio-dir hi=HI_CLIPS_DIR ta=TA_CLIPS_DIR --out outputs/captioner_final` | one description per clip, greedy |
| Outputs: round-0 captioner | `repro/outputs/captioner_outputs.py --recipe round0 --model DIR/MOSS-Audio-8B-Instruct --audio-dir hi=HI_CLIPS_DIR ta=TA_CLIPS_DIR --out outputs/captioner_round0` | one description per clip, greedy |
| Outputs: final generator (g2 + DSP) | `repro/outputs/generator_outputs.py --generator DIR/generator_g2_combined --items hindi_descriptions.csv tamil_descriptions.csv --out outputs/generator_final` | 10 samples per description (`final/<item>/<k>.wav`) |
| Outputs: round-0 generator | `repro/outputs/round0_generator.py --items hindi_descriptions.csv tamil_descriptions.csv --out outputs/generator_round0` | 10 samples per description |

Input formats, seeds and decoding of the four output commands: `repro/outputs/README.md`.

Commands that read `reports/…` or `rime_grpo/evaluation/results/…` folders reuse recorded evaluations; those folders
are in `evaluation.zip`, not in this repository (only the held-out clip lists are).

Recorded results:
- `reports/captioner_eval_c1_vs_c2_n64/`: comparison, per-clip scores, run info and the full results tarball, with `SHA256SUMS`.
- `reports/generator_eval_cap64/`: `comparison.md`, `per_item.csv`, `eval_info.json`.

## 4. Prompts, seeds, batch sizes, data order

| What | Value | Where it is fixed |
|---|---|---|
| Captioner prompt | the round-1 system prompt (`zs_common.round0_system()`), then a user turn with language, duration and the MEASURED block. The MEASURED block holds DSP measurements of the audio (Praat / parselmouth 0.4.7), with no transcript. Prompt version `3efe1a6eb229`. | `rime_grpo/rime_grpo/data/prompts.py`, `rime_grpo/results/round1/zs_code/` (`describe_clip.py`, `zs_common.py`) |
| Captioner decoding | evaluation: greedy, `max_new_tokens` 1024, `max_model_len` 6144 | `repro/eval_captioner.sh` |
| Captioner eval clips | 64 clips: seed 2026, drawn from the 22k ground truth minus `rime_grpo/sample_10k.txt` | `rime_grpo/evaluation/evaluate.py`; list: `rime_grpo/evaluation/results/c1_vs_c2_n64_s2026/clips.txt` |
| Rubric converter | `deepseek/deepseek-v4-flash-0731`, prompt `v7-c2129505`, post-processor `pp-3`, temperature 0. Provider `siliconflow/fp8` (frozen pin: `baidu/fp8`, see `REPRODUCE.md` §7.1). Judge: lexical. | `rime_grpo/evaluation/rubric_scorer/code/converter/config.toml` |
| Generator sampling | Euler, 32 steps, CFG 2 with the map kept in the unconditional branch, rescale 0.7, fp32. Then the DSP post-stage (groups `safe`). | `repro/gen/render.py`, `repro/gen/dsp_stage.py` |
| Generator seeds | item seed = `int(sha256(item_id)[:8], 16) % 2**31`; sample k uses seed + k | `repro/gen/render.py` |
| Generator scoring | profile `dev`: LOCAL judge `Qwen/Qwen2.5-Omni-7B` @ `ae9e1690` (no API), IndicConformer CER, ECAPA speakers (threshold 0.25) | `repro/gen/geneval_run.py`, `generator_map_v2_code/generator_eval/` |
| SFT | 1 epoch, 2,908 steps, lr 1e-4, LoRA r32 / α64, effective batch 16, seed 1234 | `captioner_sft_round1.ipynb` |
| GRPO | G = 8, 16 clips per step, lr 6e-5, β_KL 0.06, temperature 0.8, `max_new_tokens` 1024, seed 1234. Data: the first 6,000 clips of the seeded `sample_10k` pool. | `rime_grpo/configs/train/default.yaml`, `rime_grpo/runs/run6k/config.resolved.yaml` |
| Generator training | seed 0. Batch: 24,000 frames, at most 48 samples. Steps and learning rates per stage are in the configs. | `generator_map_v2_code/generator_f5/configs/f5_v1.json`, `generator_map_v2_code/generator_f5_ctrl/configs/ctrl_v2.json` |
| Combined loop (`alt6k_v2`) | seed 2026, 6,016 training clips in fixed batches of 32 that alternate captioner / generator. Captioner: 4 captions per clip, lr 2e-5. Generator: 32 descriptions × 4 samples per step, LoRA r32. | `loop/configs/default.yaml`, `loop/configs/run6k_1pass_safe.yaml`, `loop/batching.py`, `loop/runs/alt6k_v2/config.resolved.yaml` |
| Loop converter | `qwen/qwen3.7-flash`, prompts v7s | `loop/converter/` |
| Upsampling | per model: bottom 5% ×2, top 5% removed (ceil); a clip one model wants upsampled stays upsampled | `repro/upsample/select_joint.py`, `captioner_upsampling/select/` |

Known gaps and what was not re-run are listed in `REPRODUCE.md` §8.

## Changes after the freeze

On top of the frozen commit, one change, as the organizers allowed once the inputs were released. The full diff is in
`POST_FREEZE_CHANGES.diff` (`git diff 3fca683`). It touches 4 code files, listed below, and the two READMEs that
document the change (this file and `repro/outputs/README.md`). It changes no model, sampling setting, DSP stage or
scoring code.

- **Input reading** (`repro/outputs/inputs.py`):
  - the item id is read from `pooled_id` first (the released CSVs repeat bare `description_id` / `clip_id` across
    teams);
  - `corpus_audio` is accepted as the audio column;
  - a relative audio path is looked up from the CSV's folder upward, so `corpus/track2/...` resolves from
    `captioner/clips.csv` inside the working folder.
- **An explicit `--seed`** (`repro/outputs/generator_outputs.py` → `repro/gen/render.py`, and
  `repro/outputs/captioner_outputs.py`):
  - generator: added to every item seed;
  - captioner: vLLM's engine seed (its decoding is greedy, so outputs do not depend on it).

  `--seed 0` is the frozen behaviour. Checked: the frozen commit and this code with `--seed 0`, run on the same two
  released descriptions (2 samples each), give bit-identical files for the model, the DSP stage and round 0.
  `--seed 1` gives different audio.

**Seed of the submitted outputs: 20261203.** This is the seed released with the evaluation inputs (`SEED.txt` in the
team package). Every output command was run with `--seed 20261203`:
- final generator: each item's seed is (int(sha256(pooled_id)[:8], 16) + 20261203) % 2**31, and sample k uses
  seed + k;
- round-0 generator: seed base 20261203 in `seed_for`;
- captioners: vLLM engine seed 20261203 (greedy decoding).

`--seed 0` reproduces the seeds written in freeze.txt.

Output ids contain a `/` (e.g. `2477/hi_001`), so each generator command is preceded by one `mkdir -p` that creates
the team folders. The commands are in `repro/outputs/README.md`.

### How the submitted outputs were produced

- **Inputs updated on 5 December.** After the first release (300 captioner clips), the organizers added the 60
  captioner clips of team 7882 (30 Hindi + 30 Tamil), so `captioner/clips.csv` now has 360 rows. The 300 earlier rows
  are unchanged, and `generator/descriptions.csv` is unchanged (same file, same 360 descriptions).
- **Captioners (final c2 and round 0):** run on Kaggle L4 GPUs (24 GB) with `--enforce-eager --gpu-mem 0.92` added to
  the command. The default memory setting does not fit a 24 GB GPU; prompts, model, seed and greedy decoding are the
  same. The first 300 clips were captioned in one run, the 60 added clips in a second run with the same code, models,
  seed and settings (its input is the 60 new rows of `clips.csv`, unchanged). The two runs' rows are put together
  unchanged, in `clips.csv` order; each clip was described once.
- **Generators:** the descriptions did not change, so the generator outputs are those of the first run. Final (g2 + DSP):
  all 360 descriptions on the team's GPU. Round 0: 196 descriptions on the team's GPU and 164 on Kaggle L4 GPUs, with
  the same command and seed; every seed depends only on the pooled id, so where an item ran does not change its seeds.
