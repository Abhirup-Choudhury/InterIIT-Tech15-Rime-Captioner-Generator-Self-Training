# Outputs of the frozen systems

All four commands are run with `--seed 20261203`, the seed released with the evaluation inputs; `--seed 0` gives the
seeds written in freeze.txt (see the top-level README, "Changes after the freeze").

These four commands write the submitted outputs: final round (round 1: captioner c2, generator g2 + DSP) and round 0
(public models, unchanged). Run them from the repository root with `rime_grpo/.venv/bin/python` (built by
`repro/setup_envs.sh core`), one GPU each (`CUDA_VISIBLE_DEVICES`). Nothing is selected by hand. No API is called.

| System | Command | Input (JSONL, one per line) | Output |
|---|---|---|---|
| Captioner, final (c2) | `captioner_outputs.py --recipe final --model DIR/captioner_c2_combined --audio-dir hi=HI_CLIPS_DIR ta=TA_CLIPS_DIR --out OUT --seed 20261203` | folders of audio clips (`hi=`/`ta=` give the language; id = file name), or `--items` CSV/JSONL with id, audio [, language] | `OUT/captions.csv` (`clip_id,language,description`) and `OUT/captions.jsonl` |
| Captioner, round 0 | `captioner_outputs.py --recipe round0 --model DIR/MOSS-Audio-8B-Instruct --audio-dir hi=HI_CLIPS_DIR ta=TA_CLIPS_DIR --out OUT --seed 20261203` | the same (a given language is not passed to the model) | `OUT/captions.csv` and `OUT/captions.jsonl` |
| Generator, final (g2 + DSP) | `generator_outputs.py --generator DIR/generator_g2_combined --items hindi_descriptions.csv tamil_descriptions.csv --out OUT --seed 20261203` | the organizers' CSVs: `description_id,language,text,description` (or JSONL) | `OUT/final/<item_id>/<k>.wav`, k = 0..9, 24 kHz |
| Generator, round 0 | `round0_generator.py --items hindi_descriptions.csv tamil_descriptions.csv --out OUT --seed 20261203` | the same | `OUT/run/indic-parler-tts/<item_id>/<k>.wav`, k = 0..9 |

Input files: CSV or JSONL; accepted column names are in `inputs.py` (`description_id` / `item_id` / `clip_id` for the id,
`hi` / `ta` / `hindi` / `tamil` for the language). Several files can be given to one `--items`.

## Captioner

- **Measurements:** both recipes compute each clip's MEASURED block from the audio itself: mono, 16 kHz,
  `describe_clip.analyse` (Praat). This is the code path that measured the training data (audio-only, no transcript).
  Checked on 40 held-out clips (`loop/data/test64.txt`; 14 Hindi + 26 Tamil): the prompt built from a fresh
  measurement of `data/audio/<clip>.flac` is identical to the prompt built from the stored measurements for 35 of 40.
  In the other 5, one or two estimates differ slightly (syllable rate 6.3 vs 5.9, channel cutoff 4.1 vs 3.4 kHz,
  pitch 260 vs 259 Hz). The stored values were measured on the original-rate audio; `data/audio` is a 16 kHz
  re-encoded copy.
- **Final (c2):** run as `rime_grpo/evaluation/evaluate.py` runs it. System prompt `zs_common.round0_system()`, user
  prompt `rime_grpo.data.prompts.user_prompt` with the given language. vLLM greedy decoding, `max_new_tokens` 1024,
  `max_model_len` 6144. The description is the model's text.
- **Round 0:** MOSS-Audio-8B-Instruct @ `d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d`, run with the mid-term round-0
  recipe (audio only, `--lid`, `--describe improved`, run 0):
  - the language is MOSS's own answer to "Which language is spoken in this audio, Hindi or Tamil?";
  - greedy decoding, `max_new_tokens` 1400;
  - the measured sentences are written by code (`zs_measured.compose`).

  The mid-term run used transformers on Kaggle; this uses vLLM, so a few tokens can differ.
- **Shared GPU:** the defaults (CUDA graphs, `--gpu-mem 0.85`) want a mostly free 48 GB GPU. On a GPU shared with
  other jobs, `--enforce-eager` skips the CUDA-graph capture (about 16 GB) and `--gpu-mem` lowers vLLM's budget.
  Prompts, model and greedy decoding are unchanged, but eager and graph execution are not guaranteed bit-identical.
  `outputs_info.json` records `enforce_eager`. The submitted captions were produced on 24 GB GPUs with
  `--enforce-eager --gpu-mem 0.92`, where the defaults do not fit (top-level README, "How the submitted outputs were
  produced").
- **Truncation:** `outputs_info.json` counts the descriptions that hit `max_new_tokens`. No description is cut
  afterwards.

## Generator

- **Final (g2 + DSP):** the model renders with `repro/gen/render.py` (NFE 32, CFG 2, fp32). The DSP post-stage is
  `repro/gen/dsp_stage.py`, groups "safe".
  - Seed of item i: `int(sha256(item_id)[:8], 16) % 2**31`; sample k uses seed + k.
  - The description is used whole. Long descriptions make the tokenizer print "Token indices sequence length is
    longer than the specified maximum sequence length for this model (519 > 512)". That is only the tokenizer's
    notice: no truncation or `max_length` is passed, and T5's relative positions accept any length
    (`generator_map_v2_code/generator_f5/f5desc/desc_encoder.py`). Verified on a 1,564-character description.
  - `OUT/raw/` is the model alone; `OUT/final/` is the submitted system.
- **Round 0:** `ai4bharat/indic-parler-tts` @ `660bc53c64ae83150613264111708a0465211237`, through the benchmark runner
  exactly as the round-0 results were produced.
  - Seed: `bench.textutil.seed_for("indic-parler-tts", item_id, k, base=0)`.
  - The whole description goes to the description encoder.
  - Setup, once: `python generator_map_v2_code/generator_benchmark/setup_envs.py parler`, then
    `repro/gen/fetch_public_models.py --only indic_parler_tts flan_t5_tokenizer` (gated: `HF_TOKEN`).
  - A sample the runner could not generate becomes a silent placeholder plus `<k>.failed`. The script fails on any such
    sample, so no placeholder can reach `outputs.zip`.
