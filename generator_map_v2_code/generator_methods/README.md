# Round-1 training methods for the generator (shared runner and evaluation)

Every method starts from the **unchanged base model** (Indic Parler-TTS). They are all compared on one evaluation,
next to the stored base / RAFT runs.

```
cd <repo root>    # the folder holding run_round1_methods.sh
bash run_round1_methods.sh --smoke            # every stage of every method on tiny data (~25 min)
bash run_round1_methods.sh                    # everything; resumable: run it again after a stop
bash run_round1_methods.sh --only cfg spin    # some methods: parser cfg spin spind grpo
bash run_round1_methods.sh --report           # only the cross-method report
venv/bin/python generator_methods/run.py --only grpo --force grpo:train    # redo a stage and the ones after it
```

| method | folder | what |
|---|---|---|
| parser | `generator_parser_stress` | how much the rule converter loses when the same facts are worded differently |
| cfg | `generator_cfg` | classifier-free guidance on the description (RAFT-A's recipe + description dropout, guided sampling) |
| spin | `generator_spin` | SPIN: real recording = chosen, the base model's own sample = rejected (DPO loss) |
| spind | `generator_spin_diffusion` | SPIN-Diffusion of the flow-matching pitch editor (real latent vs its own output) |
| grpo | `generator_grpo` | GRPO: online RL, group-relative advantages, KL anchor to base, measured reward |
| parser3 | `generator_parser3` | the rule parser v3 (converter cp3) vs v2: dev set, held-out wordings, end-to-end points (`bash run_f5_parser.sh`) |
| f5 | `generator_f5` | SPRING_F5 flow-matching TTS: zero-shot (phase 0), then Parler's Flan-T5 description through new cross-attention + a duration predictor (phase 1) (`bash run_f5_parser.sh`) |

## The shared evaluation (`methods/evalset.py`, `methods/compare.py`, `methods/report.py`)

**Set:** 100 eval_500 descriptions (language-interleaved: 50 Hindi, 50 Tamil), 4 samples each, scorer profile `dev`.
- **Raw:** the model's own samples.
- **With DSP:** the same samples through the DSP stage (rule converter v2 claims, PSOLA), as RAFT-A + DSP.

**Comparators:** the stored base, RAFT-B and RAFT-A runs and their DSP renders (samples 0-3 of their 10). Nothing is
regenerated for them.

**Why 4 samples.** The noise is between descriptions, not between samples:
- RAFT-A vs base at 100 descriptions has a 95% interval of ±0.072 with 4 samples and ±0.068 with 10;
- gains of about 0.07 points or more are detected;
- with 4 samples, diversity can count at most 4 voices.

**Points:** the scorer's own (`score.headline`). Every run is restricted to the same items and samples 0..K-1, and the
items' CER and diversity are recomputed by `score.item_report`. Intervals are the scorer's paired bootstrap draws.
The fast bootstrap is checked against `score.headline` on every comparison.

**Win rule** (`configs/methods.json`, fixed before the run):
- total vs base with the 95% interval above 0;
- CER up by at most 0.01 per language;
- broken audio up by at most 0.01.

Beating RAFT-B, which trains on random own samples, is the stronger claim: RAFT-A did not beat it
(-0.020 [-0.069, +0.032] here).

**Report:** `reports/methods_v1.md` / `.json`.

## How a method plugs in

A method is a folder with a package and a `pipeline.py` exposing `stages(ctx) -> [(name, fn)]`:
- `ctx` gives its config, folders, `sh()` (run a module in the main venv or the Parler env, logged) and `probe()`;
- `eval_arms()` evaluates whatever the method wrote to `runs/<name>/arms.json`.

Finished stages are recorded in `<method folder>/state_<run>.json`.

**Probes:** val_400, 30 descriptions × 4 samples, never in eval_500. They are compared with generator_raft's stored
base probe and used to pick a strength, scale or checkpoint.
