# generator_f5: a flow-matching generator next to Parler

A separate generator. It replaces Parler's whole audio pathway: the 24-layer decoder over 9 discrete DAC codebooks
and the DAC codec. It keeps Parler's text conditioning: the Flan-T5-large description encoder, with Indic Parler's
own weights. Parler itself is unchanged and stays the baseline.

```
TODAY (Parler)   description -> Flan-T5 -> cross-attn -> 24-layer AR decoder over 9 DAC codebooks (stops itself) -> DAC 44.1 kHz
THIS MODEL       description -> Flan-T5 (Parler's, frozen) -> NEW cross-attention after each of the 22 DiT blocks
                 text -> numbers to words -> SPRING_F5's characters + ConvNeXt, padded to N frames
                 description + text -> NEW duration predictor -> N frames (the stated clip length when there is one)
                 noise (N x 100 mel) -> SPRING_F5 DiT, 32 Euler steps, CFG -> mel -> Vocos -> 24 kHz -> DSP stage
```

Starting point: **SPRINGLab/SPRING_F5**:
- F5-TTS v1 Base, about 336M parameters;
- fine-tuned from F5-TTS on about 3,220 h of Indian-language speech (Rasa, IndicTTS, IndicVoices-R; 23 languages + English);
- Vocos vocoder, 24 kHz;
- Apache-2.0.

It is a voice-cloning model with no description input. **ai4bharat/IndicF5** is gated: our token is not authorised, so it is not used. Put it in `models/IndicF5` after access is granted.

```
cd <repo root>
bash run_f5_parser.sh --smoke         # every stage of the parser and of this method on tiny data
bash run_f5_parser.sh --only f5       # this method only (~4.5 h)
bash run_f5_parser.sh --force f5:probe    # redo a stage and every stage after it
```

**Environment:** `generator_benchmark/envs/f5` (`setup_envs.py f5`; the script builds it if it is missing).
SPRING_F5's own `f5_tts` package is imported from `models/SPRING_F5`, with its trainer stubbed out (it needs
wandb / accelerate). Its inference module is not used; `f5desc/f5base.py` rebuilds the model as SPRING_F5's
`model.py` does.

## Stages (`f5desc/pipeline.py`)

| stage | what | time |
|---|---|---|
| fetch | SPRING_F5 + Vocos present (downloaded if not) | - |
| refs | clone mode's reference pool: 150 train_25k clips per language × gender, one per speaker, IndicVoices-R, 3-10 s. No-reference mode's seconds per character | 1 min |
| check | Parler's encoder loads cleanly (220 tensors); the zero-initialised model equals SPRING_F5 (difference 0.0); our sampler equals SPRING_F5's own (4e-4); the eval texts' characters are all in F5's vocabulary (0 of 12,001 missing) | 1 min |
| zeroshot | **Phase 0:** SPRING_F5 without a reference, raw, on the shared evaluation (100 eval_500 × 4) | ~25 min |
| gate0 | pass = CER per language and broken audio no worse than the unchanged Parler on the same items. Otherwise Phase 1 is skipped (`phase1_if_gate_fails`) | - |
| prepare | mel cache (fp16), F5 character ids, durations, pooled descriptions: 25,000 clips (57.5 h), 2% held out | ~7 min |
| duration | the duration predictor, vs the rules | 1 min |
| train_xattn | 1,500 steps, only the new cross-attention (SPRING_F5 frozen), 1.27 s/step | ~32 min |
| train_full | 3,000 steps, everything, from train_xattn's EMA, 2.0 s/step; checkpoint at 1,500 | ~1.7 h |
| probe | val_400 (30 × 4, never in eval_500): zero-shot, xattn, full s1500, full; then description guidance 1.5 on the best | ~35 min |
| pick | highest probe total, with broken audio at most 0.05 above zero-shot | - |
| eval | the pick on the shared evaluation, raw and with the DSP stage | ~50 min |
| report | `reports/f5_v1.md`; the table next to Parler and RAFT is `generator_methods/reports/f5_parser_v1.md` | - |

## Design details
- **Cross-attention.** One sub-layer after each DiT block: 8 heads × 64, keys and values from the 1024-d Flan-T5 states. The output projection starts at zero. A learned null token is always in the memory, so a dropped description attends to it alone.
- **No reference audio.** The audio prompt is always zero. This is F5's `drop_audio_cond` state, which SPRING_F5 saw in 30% of its training steps, so no-reference generation already works zero-shot. The whole clip is the target.
- **Objective.** SPRING_F5's own conditional flow matching (rectified-flow path, MSE on the velocity).
- **Guidance dropout per sample.** Text and description together 20% (F5's unconditional branch); the description alone 15%.
- **Sampling.** `v = v(t,d) + w·(v(t,d) − v(∅,∅)) + w_desc·(v(t,d) − v(t,∅))`, with w = 2 (F5's default). With w_desc = 0 it is 2 passes per step (F5's cost).
- **Held-out loss with and without the description.** Logged every 500 steps; the gap shows whether the description is used. In the speed test it was +0.004 after 40 steps on 600 clips.
- **Duration.**
  - The clip length the description states, when there is one; every train_25k description states it.
  - Otherwise a 2-layer MLP over characters, syllables, the stated rate, the language and the pooled description. It is trained with the stated length both visible and hidden, so it also works without it.
  - Clamped to at least characters + 1 frames and at most 30 s; every clamp is counted.
- **Not applied:** SPRING_F5's own post-processing (silence removal over 1 s, loudness to −20 dBFS), because it would break pause and loudness claims. A peak above 0.99 is scaled to 0.99, and counted.

## Runtime choices (to keep the real run near 4.5 h)
- Data: all 25,000 clips. Data size is not the cost; steps are.
- Steps: about 1.7 epochs for the cross-attention stage and about 3.4 for the full stage. The probes pick among 3 checkpoints, so an over- or under-trained end shows up.
- Phase 0 runs only the no-reference arm, the starting point of Phase 1. Clone mode (`zeroshot.arms: ["noref", "clone"]`) is about 25 min more and is in the smoke run.
- Description guidance: one value (1.5) is probed on the best checkpoint, not a grid.
- The cross-attention stage trains without activation checkpointing (24% faster). The full stage needs it (15 GB with it; out of memory without).
