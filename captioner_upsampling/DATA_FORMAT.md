# Input formats

## 1. Dataset folder (`DATA` in config.sh)

```
DATA/
  manifest.csv        one row per data point (clip)
  audio/...           audio files (paths in manifest.csv, relative to DATA)
  gt.jsonl            reference claims: the reference descriptions converted by the frozen converter
  dsp.jsonl           code measurements per clip
  segments.jsonl      speech stretches (phrases / breath groups) per clip
  pauses.jsonl        pauses per clip
```

`python select/check_inputs.py --dataset DATA --captions CAPTIONS --captioner NAME` checks everything below. `run.sh`
runs it first, before any API call.

**manifest.csv** columns:

| Column | Meaning |
|---|---|
| `clip_id` | unique id |
| `language` | e.g. `hindi`, `tamil` |
| `gender` | `male` / `female` |
| `age_group` | `18-30`, `30-45`, `45-60`, `60+` |
| `duration_s` | seconds |
| `has_audio` | `1` / `0` |
| `audio_path` | relative to DATA |
| `transcript` | native-script transcript |
| `description` | the reference description |
| `scenario`, `source` | optional |

**gt.jsonl**: `{"clip_id", "description", "claims_json"}`, where `claims_json` is the JSON string
`{"schema_version": "3.2", "clip_id", "claims": [...]}` produced by the **same frozen converter** from the reference
description. It is supplied with the master dataset.

**dsp.jsonl**: one object per clip with:
- `clip_id`, `status` ("done");
- `syllables_per_s`, `voice_to_background_db`, `median_pitch_hz`, `pitch_range_semitones`, `loudness_change_db`;
- `channel` (text label, e.g. "wideband: no band limit");
- `background` (text label, e.g. "mixed background noise, clearly audible under the voice");
- `measure_json` (JSON string with `segments` and `pauses_s`);
- optional `room`, `reverb_decay_ms_per_20db`.

**segments.jsonl**: `{"clip_id", "segments": [{"start_s", "end_s", "median_pitch_hz", "final_pitch_move_semitones",
"level_db_vs_loudest", "syllables_per_s", "onset": "abrupt"|"soft"}]}`.

**pauses.jsonl**: `{"clip_id", "pauses": [{"start_s", "end_s", "duration_ms"}]}`.

## 2. Captions file (`CAPTIONS` in config.sh)

This holds the captioner's descriptions of every data point you want to rank, normally the training pool. Each line
is one JSON object:

| Field | Required | Meaning |
|---|---|---|
| `clip_id` | yes | as in manifest.csv |
| `model` | yes | captioner name; must equal `CAPTIONER_NAME` |
| `description` | yes | free text; only the first 300 words are scored |
| `status` | no | `ok`; anything else means "not scored" (listed, never upsampled) |
| `measured` | no | code numbers the captioner was given in its prompt, used as a second DSP source |

Any captioner can produce this file; nothing here depends on the model.
