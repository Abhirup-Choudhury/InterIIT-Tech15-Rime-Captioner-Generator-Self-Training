# GRPO training guide: MOSS-Audio-8B captioner

How to run the trainer, change hyperparameters, find the outputs, and set everything up on a new machine (RunPod).
Training runs on **2× RTX 6000 Ada 48 GB**: the local box, or a RunPod pod with the same two cards (section 7).
Memory and budget are tight. Numbers marked **measured** come from the local box. Nothing has run on a pod yet.

Contents: [0 Start here](#0-start-here-handover) · [1 Quick start](#1-quick-start) · [2 The `./train` command](#2-the-train-command) ·
[3 Config files](#3-config-files-and-how-to-change-hyperparameters) · [4 Hyperparameters](#4-hyperparameter-reference) ·
[5 Folders](#5-where-everything-is) · [6 Outputs, checkpoints, resume](#6-what-a-run-produces-checkpoints-resume) ·
[7 RunPod](#7-running-on-runpod-2-rtx-6000-ada-48-gb) · [8 Time and cost](#8-time-and-cost) ·
[9 Troubleshooting](#9-troubleshooting) · [10 Not done yet](#10-not-done-or-not-tested-yet)

---

## 0. Start here (handover)

**What this project is.** We post-train an audio captioner (MOSS-Audio-8B-Instruct with our round-1 LoRA merged in,
`models/moss_round1`) with GRPO. For each clip the model writes 8 captions. A text-only examiner (an API model on
OpenRouter) answers questions about each caption, and the reward scores facts (ESR), timing (ECTR) and length. A new
LoRA is trained on those rewards.

**Where things stand (2026-11-30).**

| | |
|---|---|
| Trainer | works on the local box (2× RTX 6000 Ada): the self-test (14 checks) passes |
| RunPod | **never run there**. The bundle was unpacked into a clean folder on the local box and passed there |
| Learning | **not demonstrated yet**: the longest run was 16 steps, no full run has been done |
| Hyperparameters | not agreed or tuned. `train.lr` 6e-5 and `reward.ectr` 0.5 are newer than most measurements and have only had 3-step self-tests |
| Evaluation | only the training reward on 64 held-out clips. Scoring on the 500 round-1 dev clips is not written |
| Result of a run | a LoRA (`runs/<run>/adapter_final/`). No script yet merges it into the captioner |
| 8-bit backbone | tried (`./train_int8`): 7–12% faster but noisier. **Not used** |

**What you should receive from the previous owner.**
1. The `transfer/` folder (23 GB): everything needed to train.
2. An OpenRouter API key with credit, sent privately (it is not in the folder). About $8 for all of `sample_10k`.
3. A RunPod account, or access to theirs, with credit.
4. Not needed for training, kept by the previous owner: `best.zip` (round-1 adapter), the backup of the audio
   parquets (all 94,160 clips), the local box.

**Your path:** read 7.1, then follow 7.3 → 7.7. Sections 2–4 explain the command and its settings.
This guide is inside `transfer/code.tar.gz`; to read it before unpacking on a pod:
`tar -xzf transfer/code.tar.gz TRAINING_GUIDE.md`.

---

## 1. Quick start

Run everything from the project folder. On a RunPod pod add `--hw runpod_ada2x48` to each command.

```bash
./train --check                        # self-test on both GPUs, ~5 min, ~$0.02
./train --sample 10k --limit 256       # small training run
./train --sample 10k                   # all 9,415 usable clips of sample_10k
```

The API examiner needs `OPENROUTER_API_KEY` in a file called `.env` in the project folder:

```
OPENROUTER_API_KEY=<your key>
```

## 2. The `./train` command

`./train` is a small wrapper around `scripts/rime_train.py`. It prepares the data, checks the examiner, starts one
trainer process per GPU, streams the log and prints a summary at the end.

| Argument | Meaning | Default |
|---|---|---|
| `--sample 10k\|20k` | clip list: `sample_10k.txt` or `sample_20k.txt` | `10k` |
| `--limit N` | train on the first N usable clips after a seeded shuffle; `0` = all | all |
| `--steps N` | stop after N optimizer steps | epochs decide |
| `--epochs N` | passes over the selected clips | 1 |
| `--gpus 0,1` | GPU ids, one trainer process each | from the hardware profile |
| `--hw NAME` | hardware profile in `configs/hw/`: `ada2x48` (local box), `runpod_ada2x48` (pod) | `ada2x48` |
| `--examiner api\|local` | OpenRouter, or a local vLLM server | `api` |
| `--config FILE` | experiment YAML with the keys you change | none |
| `--set KEY=VALUE` | change one setting; repeatable | none |
| `--run-name NAME` | folder name under `runs/` | `grpo_<sample>_<limit>_<date_time>` |
| `--resume auto\|RUN` | continue a run from its last checkpoint | off |
| `--check` | self-test (tiny run with stop and resume, 14 checks) | off |
| `--prepare-only` | build the clip pool and extract audio, then exit | off |
| `--show-config` | print every setting (changed ones marked `*`), then exit | off |
| `--verbose` | show per-phase lines of every GPU on screen | off |

Examples:

```bash
./train --show-config --sample 20k --set rollout.G=4            # look before you run
./train --sample 10k --limit 2000 --run-name pilot_g8
./train --sample 10k --set rollout.G=4 --set train.lr=2e-5 --steps 100
./train --prepare-only --sample 20k                             # extract all audio ahead of time (no GPU needed)
```

Notes:
- `--limit` smaller than one batch (`train.clips_per_step`, 16) is refused. An incomplete last batch is dropped.
- `--check` fixes its own small settings and ignores `--limit` / `--steps`; use `--set` to change something in it.
- **Ctrl-C once**: the current step finishes, a checkpoint is saved, the run stops. **Twice**: kill.
- From another terminal: `pkill -INT -f scripts/rime_train.py` does the same as one Ctrl-C.

## 3. Config files and how to change hyperparameters

| File | What it holds |
|---|---|
| `configs/train/default.yaml` | **every setting with its default and a comment**. It is also the schema |
| `configs/hw/ada2x48.yaml` | local box: GPUs, CPU pinning, vLLM memory, gradient checkpointing |
| `configs/hw/runpod_ada2x48.yaml` | the same on a RunPod pod, without CPU pinning |
| `configs/train/<yours>.yaml` | optional experiment files you write |
| `runs/<run>/config.resolved.yaml` | exactly what a run used (written automatically) |

Later entries win:

```
default.yaml  <  hardware profile (--hw)  <  experiment file (--config)  <  flags (--sample ...)  <  --set k=v
```

Three ways to change a value:

**a) One-off, on the command line**
```bash
./train --sample 10k --set train.lr=2e-5 --set rollout.G=4 --set reward.ectr=0.5
```

**b) An experiment file** (recommended for anything you want to repeat). Only list what differs.

```yaml
# configs/train/g4_stage1.yaml
rollout:
  G: 4
train:
  lr: 2.0e-5
  clips_per_step: 32
reward:
  ectr: 0.0            # facts + length only
ckpt:
  every: 25
```
```bash
./train --sample 10k --config configs/train/g4_stage1.yaml --run-name g4_stage1
```
A second file can build on the first with a top line `base: g4_stage1.yaml`.

**c) Edit `default.yaml`** to change the default for every future run.

A misspelled key, a wrong type or an impossible value (for example `rollout.G=1`) stops the run with a message.

## 4. Hyperparameter reference

The current values are the paper's / round 1's, picked so the pipeline could be tested. **They are not tuned and
not yet agreed.**

### Data and rollouts
| Key | Default | Meaning |
|---|---|---|
| `run_name` | "" | folder under `runs/`; empty = generated (flag `--run-name`) |
| `seed` | 1234 | clip selection, order, LoRA init, sampling |
| `model` | `models/moss_round1` | starting captioner and KL reference |
| `data.sample` | `10k` | `10k` or `20k` |
| `data.limit` | 0 | number of clips; 0 = all |
| `data.qa_zip` | `qa_anchors.zip` | question bank + anchors; clips without an entry are skipped |
| `data.exclude_round1_dev` | true | keep the 500 round-1 dev clips out of training |
| `data.require_anchors` | false | true = also skip clips with questions but no anchors |
| `rollout.G` | 8 | captions sampled per clip |
| `rollout.temperature` / `top_p` / `top_k` | 0.8 / 0.95 / 50 | sampling |
| `rollout.max_new_tokens` | 1024 | caption length cap (typical ~470 tokens) |

### Optimisation
| Key | Default | Meaning |
|---|---|---|
| `train.clips_per_step` | 16 | clips per optimizer step, split over the GPUs (must be a multiple of the GPU count) |
| `train.epochs` / `train.max_steps` | 1 / 0 | how long; `max_steps` > 0 caps the run |
| `train.lr` | 6e-5 | LoRA learning rate |
| `train.lr_schedule` | cosine | `cosine` or `constant`. Cosine spans the run's total steps |
| `train.warmup_ratio` | 0.03 | share of the steps used for warm-up |
| `train.weight_decay` | 0.1 | AdamW |
| `train.adam_beta1` / `adam_beta2` | 0.9 / 0.99 | AdamW |
| `train.grad_clip` | 0.5 | gradient norm clip |
| `train.beta` | 0.06 | KL penalty to the round-1 model. 0 = no reference pass (~12% faster, no anchor to round 1) |
| `train.scale_rewards` | true | divide advantages by the group's reward std |
| `train.adv_eps` | 1e-4 | stabiliser of that division |
| `train.skip_zero_spread` | false | leave out groups where every caption got the same reward |
| `train.lora_r` / `lora_alpha` / `lora_dropout` | 32 / 64 / 0.0 | new LoRA |
| `train.lora_targets` | `llm+audio` | `llm+audio` (264 layers, as in round 1: decoder + audio adapter + DeepStack mergers, 91.3M) or `llm` (252 decoder layers, 87.3M). The audio encoder is always frozen |

### Memory and safety
| Key | Default | Meaning |
|---|---|---|
| `train.grad_ckpt` | all | `all`, `every_2` or `none`: less checkpointing is faster and needs more memory |
| `train.head_ckpt` / `head_chunk` | true / 1024 | memory saving in the output layer |
| `train.sync_check_max_abs` / `sync_check_action` | 0.1 / stop | check that vLLM runs the trained weights (measured 0.007–0.014) |
| `vllm.gpu_memory_utilization` | 0.56 | share of the GPU for the rollout engine |
| `vllm.max_model_len` / `max_num_seqs` / `max_num_batched_tokens` | 6144 / 128 / 8192 | rollout engine limits |

### Reward
Reward = `esr`·ESR + `ectr`·ECTR + `length`·length score.

| Key | Default | Meaning |
|---|---|---|
| `reward.esr` | 1.0 | facts: 15 questions; right +1, "not given" −0.5, wrong −1, averaged |
| `reward.ectr` | 0.5 | timing: overlap of the stated and true event times |
| `reward.length` | 0.2 | length score |
| `reward.tau1` / `tau2` | 280 / 360 | words: full score up to tau1, zero from tau2 |
| `reward.examiner_max_words` | 300 | the examiner reads only the first N words |

### Examiner, evaluation, checkpoints, logging
| Key | Default | Meaning |
|---|---|---|
| `examiner.backend` | api | `api` or `local` |
| `examiner.max_fail_rate` | 0.05 | stop if more than this share of a step cannot be scored |
| `examiner.api.model` / `provider` | `qwen/qwen3.7-flash` / alibaba | model and pinned provider |
| `examiner.api.prompt_version` | v4 | `rime_grpo/examiner/api_prompts.py` |
| `examiner.api.cache` / `warmup_after_s` | true / 240 | prompt caching (cache lives 5 min) |
| `examiner.api.concurrency` / `min_concurrency` | 64 / 4 | calls in flight over all GPUs; halved on a rate limit |
| `examiner.api.rpm` | 0 | requests-per-minute cap; 0 = none |
| `examiner.api.max_retries` / `backoff_base_s` / `backoff_max_s` / `timeout_s` / `max_tokens` | 6 / 1 / 30 / 90 / 1500 | retry policy |
| `examiner.local.base_url` / `concurrency` | `http://127.0.0.1:8001/v1` / 128 | local server |
| `eval.clips` / `every` / `at_start` | 64 / 50 / true | held-out evaluation (greedy captions); `every: 0` turns it off |
| `ckpt.every` / `keep_last` | 50 / 3 | checkpoint interval; the best-eval one is kept too |
| `log.verbose` / `plots_every` / `samples_every` | false / 10 / 25 | logging |
| `hw.name` / `gpus` / `cpu_affinity` | from the profile | hardware |

## 5. Where everything is

```
train                       the executable
TRAINING_GUIDE.md           this file
requirements.txt            pinned Python packages
train_int8                  EXPERIMENTAL 8-bit backbone (see below); not used for real runs
transfer/                   output of scripts/make_transfer_bundle.sh (not in git)
.env                        OPENROUTER_API_KEY (private; never copy it into shared archives)

configs/train/              default.yaml + your experiment files
configs/hw/                 hardware profiles

rime_grpo/train/            trainer: loop.py, comm.py, moss_policy.py, config.py, data.py, ckpt.py, logging_utils.py
rime_grpo/examiner/         api_client.py, api_prompts.py (API); client.py, prompts.py (local)
rime_grpo/rewards/          ESR, ECTR, length, combine, scorer
rime_grpo/data/             clip index, audio decoding, captioner prompt
scripts/                    rime_train.py, merge_round1.py, launch_examiner.sh, ...
bench/                      one-off measurements
tests/                      unit tests

models/moss_round1/         the captioner training starts from (17 GB)  <- needed
(base model + round-1 adapter deleted 2026-11-29; adapter backup: best.zip, base: hf download, see 7.3)

sample_10k.txt, sample_20k.txt   clip id lists
qa_anchors.zip              question bank + anchors
dataset/                    features.sqlite, pipeline.sqlite (read only); the audio parquets were removed
data/index/                 clip id -> audio file position            <- needed
data/pools/<sample>/        usable clips, skipped.tsv (with reasons), report.json   (built automatically)
data/audio/                 16 kHz FLAC of all 22,028 clips (sample_20k + round-1 dev), 5.5 GB  <- needed
                            (scripts/extract_all_audio.py, before the parquets were deleted)
data/qa_full/               unpacked question bank                    (built automatically)

results/round1/             round-1 run: prompt code and dev set      <- needed (read only)
third_party/MOSS-Audio/     the model's reference code                <- needed

runs/<run_name>/            ALL TRAINING RESULTS (see section 6)
logs/                       console logs you redirected yourself, and benchmark logs
```

## 6. What a run produces, checkpoints, resume

```
runs/<run_name>/
  adapter_final/            the trained LoRA (PEFT format), written when the run completes   <- the result
  ckpt/step_000050/         lora.pt, optimizer.pt, state.json, adapter/   (~1.4 GB each)
  config.resolved.yaml      settings used
  data_report.json          how many clips were used / skipped
  train_clips.jsonl, eval_clips.jsonl, system_prompt.txt
  train.log                 one readable line per step
  rank0.log, rank1.log      per-GPU, per-phase detail
  stdout.rank*.log          raw vLLM / library output (look here for crashes)
  train_log.jsonl           every metric per step
  eval_log.jsonl            held-out evaluation
  examiner.jsonl            calls, retries, rate limits, cache share, cost
  memory.jsonl, timing.jsonl
  plots/dashboard.png       12 charts: reward, components, KL, gradient, timing, memory, cost, ...
  tb/                       TensorBoard
  samples/step_*.jsonl      best and worst caption of a few clips
  finished.json             exists only when the run completed
```

Watching a run:
```bash
tail -f runs/<run>/train.log
.venv/bin/tensorboard --logdir runs/<run>/tb --port 6006
```

Reading a step line:
```
step 12/588  R 1.59 (ESR 0.61 ECTR 0.79 len 0.99, 187 words) std 0.09 zero 0 drop 0 kl 0.0004 |g| 0.03 lr 1e-05
| 97 s: gen 23 ref 13 fwd/bwd 58 ... | mem 46>26/46>26 GiB | examiner 128 calls 0 retries ... $0.0135 | sync 0.0077 | ETA
```
`R` mean reward · `std` reward spread inside a group (the learning signal) · `zero` groups without spread ·
`drop` groups left out because scoring failed · `mem` per GPU, generating>training · `sync` weight-sync check.

**Resume**
```bash
./train --resume auto                      # newest unfinished run that has a checkpoint
./train --resume <run_name>                # a specific run
```
- A checkpoint is written every `ckpt.every` steps, at the end, and on Ctrl-C. After a crash you lose at most the
  steps since the last one.
- You may change learning rate, steps/epochs, reward weights, logging, evaluation, examiner and vLLM settings on
  resume (`--set`). You may **not** change G, batch, LoRA, sample/limit or the GPUs; it refuses.
- Changing `--steps` / `--epochs` also changes the cosine schedule's length.
- A run that already completed is only picked up by name, not by `auto`.

## 7. Running on RunPod (2× RTX 6000 Ada 48 GB)

Files travel **local box → laptop → RunPod**. Upload and install on a cheap CPU pod; rent the two GPUs only for the
self-test and training.

| step | where | roughly | GPU billing |
|---|---|---|---|
| 7.2 make the bundle, copy it to the laptop | local box (previous owner) | 3 min + copy | no |
| 7.3 storage and CPU pod | RunPod website | 10 min | no |
| 7.4 upload and unpack | laptop → CPU pod | 30 min – 3 h (upload speed) | no |
| 7.5 install and prepare data | CPU pod | not timed; allow 30 min | no |
| 7.6 self-test | GPU pod | 5–10 min | yes |
| 7.6 pilot (`--limit 256`) | GPU pod | ~30 min | yes |
| 7.6 full run | GPU pod | ~16 h for all of 10k, ~10 h for 6,000 clips | yes |

In the commands, replace `<IP>` and `<PORT>` with the values in the pod's Connect panel. They change with every pod.

### 7.1 Rules (memory and money are tight)
- Always pass **`--hw runpod_ada2x48`** on a pod. (`ada2x48` pins CPU cores that are specific to the local box.)
- Keep the defaults `train.grad_ckpt=all` and `vllm.gpu_memory_utilization=0.56`. Generation already uses 46.5 of
  47.4 GiB. `every_2` runs out of memory, also with the 8-bit backbone, and `none` needs even more.
- Never print, commit or send the `.env` file.
- Do not run anything else on the GPUs. Never use NCCL / tensor parallel across the two cards.
- `./train --check` must say **CHECK PASSED** on the pod before any real run.
- Always train inside `tmux`. Copy results home before deleting the volume.
- `./train_int8` is an experiment (7–12% faster, noisier, `runs/int8_compare.md`): do not use it for real runs.

### 7.2 On this box: make the bundle
```bash
scripts/make_transfer_bundle.sh            # ~2.5 min -> transfer/, 23 GB in pieces of 2 GB
```
| in the bundle | size |
|---|---|
| `code.tar.gz`: trainer, configs, tests, docs, sample lists, question bank, MOSS code, round-1 prompt code | 14 MB |
| `data.tar.part*`: audio of 22,028 clips, `features.sqlite`, `pipeline.sqlite`, clip index | ~6 GB |
| `model.tar.part*`: `models/moss_round1` | ~17 GB |
| `SHA256SUMS`, `unpack.sh` | |

**Not** included: `.env` (your API key), `.venv`, `runs/`, logs, git history, `best.zip`. Keep `best.zip` here.
Copy the whole `transfer/` folder to the laptop (USB drive, or `scp -r` over your network). The laptop needs 23 GB
free and an `ssh`/`scp` client (built into Linux, macOS and Windows 10+). It never needs to unpack anything.

The captioner is copied, not rebuilt on the pod: rebuilding from `best.zip` (`scripts/merge_round1.py`) has not been
tried there, and a rebuild is not guaranteed to give the same weight files.

### 7.3 Set up RunPod (website, from the laptop)
The laptop needs 23 GB free, `ssh` and `scp` (built into Linux, macOS and Windows 10+; on Windows use PowerShell).

1. **SSH key.** On the laptop run `ssh-keygen -t ed25519` (press Enter at each question; skip if you have a key).
   Copy the contents of `~/.ssh/id_ed25519.pub` (Windows: `$HOME\.ssh\id_ed25519.pub`) into
   RunPod → Settings → SSH public keys, **before** creating a pod.
2. **Check GPU availability.** Pick a data center that actually offers two RTX 6000 Ada in one pod.
3. **Network volume:** 80 GB, Secure Cloud, in that data center. The volume ties you to the data center.
4. **CPU pod:** deploy it with that volume (mounted at `/workspace`), container disk 30 GB, TCP port 22 exposed.
5. In the pod's **Connect** panel use **"SSH over exposed TCP"**; it shows an IP and a port. The proxied
   `...@ssh.runpod.io` login **cannot** do `scp`.

### 7.4 Upload and unpack
**On the laptop**, in the folder that contains `transfer/`:
```bash
scp -P <PORT> -i ~/.ssh/id_ed25519 -r transfer root@<IP>:/workspace/      # capital -P for scp
ssh -p <PORT> -i ~/.ssh/id_ed25519 root@<IP>                              # lower-case -p for ssh
```
Keep the laptop awake and plugged in. Upload of 23 GB: about 2.6 h at 20 Mbit/s up, 1 h at 50, 30 min at 100.

**On the CPU pod:**
```bash
ls /workspace/transfer                # code.tar.gz, 4 data pieces, 9 model pieces, SHA256SUMS, unpack.sh
bash /workspace/transfer/unpack.sh    # checks every piece, then unpacks to /workspace/rime_grpo
```
Expected: `...: OK` for every piece and `done.` at the end. If a piece is `FAILED` or missing (broken upload), send
only that one again from the laptop, then rerun `unpack.sh`:
```bash
scp -P <PORT> -i ~/.ssh/id_ed25519 transfer/model.tar.part03 root@<IP>:/workspace/transfer/
```
After `done.`:
```bash
rm -r /workspace/transfer             # frees 23 GB
```

### 7.5 Build the environment (still on the CPU pod)
```bash
apt-get update && apt-get install -y tmux ffmpeg libsndfile1
cd /workspace/rime_grpo
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
export UV_PYTHON_INSTALL_DIR=/workspace/uv-python        # Python itself must live on the volume
uv venv .venv --python 3.11 --python-preference only-managed
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p logs runs
read -rsp 'OpenRouter key: ' K; echo; printf 'OPENROUTER_API_KEY=%s\n' "$K" > .env; chmod 600 .env; unset K
.venv/bin/python -m pytest -q tests
./train --prepare-only --sample 10k --hw runpod_ada2x48
```
Expected:
- tests: `34 passed, 2 skipped` (the 2 need the pools, which the next command builds)
- prepare: `sample_10k has 10000 ids -> 9415 usable` and `audio: 0 extracted now`

The virtual environment must be `./.venv` inside the project. The last two commands were checked without a GPU on
the local box; if one fails on the CPU pod only for lack of a GPU or driver, run it on the GPU pod instead.
Then **terminate the CPU pod**. The volume keeps everything.

### 7.6 The GPU pod: check, then train
Deploy a pod with **2× RTX 6000 Ada in one pod**, the same network volume, container disk 30 GB, TCP 22, and filter
for **CUDA 13.0 or newer** (driver 580+; this PyTorch build needs it). System RAM and vCPU needs were not measured
(this box has 251 GB and 128 threads); as a precaution do not pick less than ~100 GB RAM.
```bash
apt-get update && apt-get install -y tmux ffmpeg libsndfile1    # again: a new pod has a fresh system disk
tmux new -s grpo
cd /workspace/rime_grpo
nvidia-smi                                                       # two RTX 6000 Ada, both idle, driver 580+
.venv/bin/python -c "import torch,vllm;print(torch.__version__, torch.cuda.device_count(), vllm.__version__)"
                                                                 # expected: 2.14.0+cu130 2 0.34.0
./train --check --hw runpod_ada2x48                              # ~$0.02 API, MUST end with CHECK PASSED
```
If the check does not pass, do not train: see section 9 and `runs/check_*/rank0.log`.

**Pilot** (shows the pod's real speed):
```bash
./train --hw runpod_ada2x48 --sample 10k --limit 256 --run-name pilot
```
Read the step lines (section 6 explains them). Healthy: about 97 s per step as on the local box, `mem` below 47 GiB,
`sync` around 0.01, `0 failed` examiner calls. If it is much slower, find out why before paying for a long run.

**Full run** (pick one):
```bash
./train --hw runpod_ada2x48 --sample 10k --run-name run10k --set ckpt.every=25                # ~16 h
./train --hw runpod_ada2x48 --sample 10k --limit 6000 --run-name run6k --set ckpt.every=25    # ~10 h
```
- Leave it running: `Ctrl-b` then `d` detaches; `tmux attach -t grpo` returns.
- Watch from a second SSH session: `tail -f /workspace/rime_grpo/runs/<run>/train.log`.
- Stop cleanly: `Ctrl-C` **once** (finishes the step and saves a checkpoint).
- Continue after a stop, a crash or on a new pod: `./train --resume auto`.
- Finished: the log says `done: N of N steps` and `runs/<run>/adapter_final/` exists.
- **A finished run does not stop the pod.** Terminate it yourself, or it keeps billing.

### 7.7 Bring results back (on the laptop), then shut down
```bash
mkdir run10k
R=/workspace/rime_grpo/runs/run10k
scp -P <PORT> -i ~/.ssh/id_ed25519 -r root@<IP>:$R/adapter_final root@<IP>:$R/train.log \
    root@<IP>:$R/train_log.jsonl root@<IP>:$R/eval_log.jsonl root@<IP>:$R/config.resolved.yaml \
    root@<IP>:$R/plots run10k/
```
In Windows PowerShell write the full path instead of `$R` and put the command on one line.
Add `$R/ckpt` only if you want to continue training elsewhere (~1.4 GB per checkpoint).
Open the copied files to check them, then **terminate the pod**. Delete the network volume only when you are sure:
it is billed as long as it exists, and deleting it removes everything on it.

### 7.8 Sending a code change later
```bash
scripts/make_transfer_bundle.sh --code-only              # here -> transfer/code_update/ (14 MB)
scp -P <PORT> -r transfer/code_update root@<IP>:/workspace/              # from the laptop
bash /workspace/code_update/unpack.sh                    # on the pod; overwrites files, deletes none
```
Do not change code between a run and its resume unless you mean to.

## 8. Time and cost

**Measured** on 2× Ada (16 clips per step, G=8): **91–98 s per step**
(policy forward/backward 58, rollouts 23, reference pass 13). Memory per GPU: 46.5 GB generating, 26 GB training.
Examiner: **$0.0135 per step**, i.e. $0.00084 per clip.

**Projected** from that step time (not run):

| Clips (G=8) | Steps | Time on 2× Ada | Examiner cost |
|---|---|---|---|
| ~6,000 | 375 | ~10 h | ~$5 |
| 9,415 (all of 10k) | 588 | ~16 h | ~$8 |
| 21,045 (all of 20k) | 1,315 | ~35 h | ~$18 |

These step times were measured with `train.lora_targets=llm`, G=8 and lr 1e-5; a full-size step with today's default
`llm+audio` has not been timed. Checkpoints and the periodic evaluation add a little. A pod's step time is unknown
until you run it: hours = steps × seconds per step ÷ 3600.

**On a budget:** pod rental is billed separately from the examiner API, by the hour; check the current 2× Ada price.
`--limit 6000` is ~10 h. A short pilot (`--limit 256`, 16 steps, ~30 min) before the long run costs little and
shows the real step time.

## 9. Troubleshooting

| Symptom | What to do |
|---|---|
| `config error: ...` | the message names the key; compare with `configs/train/default.yaml` |
| `examiner preflight failed` | check `.env`, OpenRouter credit, model and provider names |
| `CUDA out of memory` while loading or generating | `--set vllm.gpu_memory_utilization=<lower>`; make sure nothing else uses the GPU (`nvidia-smi`) |
| `CUDA out of memory` while training | keep `train.grad_ckpt=all`; then lower `rollout.G` or `train.clips_per_step` (a new run, not a resume) |
| `trainer process of GPU N failed` | read `runs/<run>/rankN.log`, then `stdout.rankN.log` |
| `weight sync looks broken` | stop; run `bench/weight_sync_check.py`; do not train on until it passes |
| `could not score X% of the captions` | API outage or rate limits; wait, lower `examiner.api.concurrency`, then `--resume` |
| `LoRA weights differ between the GPUs` | a hardware or exchange fault; resume from the last checkpoint |
| "Do you wish to run the custom code? [y/N]" in `stdout.rank*.log` | harmless |
| `scp` refused, or "subsystem request failed" | you used the proxied `ssh.runpod.io` login; use SSH over exposed TCP |
| `.venv/bin/python: No such file` on a new pod | Python was installed outside the volume: redo 7.5 with `UV_PYTHON_INSTALL_DIR` set |
| GPU shows "requires reset" | local box: `sudo nvidia-smi --gpu-reset -i <n>` or reboot; pod: deploy a new one. Never run NCCL / tensor-parallel across the two Adas |

**Local examiner** (`--examiner local`): its weights were deleted. Download one, start
`scripts/launch_examiner.sh` on a GPU with enough free memory, and train with that server running. On a two-GPU box
this competes with training for memory and has not been tried with this trainer.

## 10. Not done or not tested yet

- **No evidence of learning yet.** The longest run was 16 steps.
- **Nothing has run on RunPod.** The bundle was unpacked into a clean folder here and passed the tests and
  `./train --check --hw runpod_ada2x48`; the pod steps come from RunPod's documentation and this box.
- **No script yet to merge a trained adapter** into the captioner (`merge_round1.py` only handles the round-1 adapter).
- **No before/after evaluation** on the 500 round-1 dev clips with the round-1 rubric scorer. The trainer's
  held-out evaluation uses the training reward only.
- Rate-limit handling is unit-tested only; the API never returned a rate limit in testing.
- The question bank lacks 201 (10k) / 383 (20k) clips that have golden descriptions.
