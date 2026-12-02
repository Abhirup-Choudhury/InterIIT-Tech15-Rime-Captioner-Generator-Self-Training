# ATOMS (generated - do not edit)

Registry `atoms_v3.json` schema 3.2, API schema api-3, rubric 3.0.0, config `v3-75afff991f15`.

Every enumerated atom also accepts `other` (+ `note`). `unmapped` = fits no atom; its type goes in `note`.

| group | atom | values | unit | filled_by | parent type (weight) |
|---|---|---|---|---|---|
| A1_prosody | median_f0 | - | Hz | code | pitch (2) |
| A1_prosody | pitch_range | - | st | code | pitch (2) |
| A1_prosody | phrase_pitch | highest, lowest | Hz | code | pitch (2) |
| A1_prosody | phrase_ending | rise, fall, level | st | code | morphology (3) |
| A1_prosody | speaking_rate | slow, average, fast | syll_per_s | code | timing (3) |
| A1_prosody | pause | - | ms | code | timing (3) |
| A1_prosody | breath_group | - | - | code | timing (3) |
| A1_prosody | onset | abrupt, soft | - | code | morphology (3) |
| A1_prosody | loudness | quieter, louder, stable | dB | code | source (2) |
| A2_speaker_channel | language | hi, ta | - | metadata | speaker (2) |
| A2_speaker_channel | gender | male, female | - | metadata | speaker (2) |
| A2_speaker_channel | age_group | 18-30, 30-45, 45-60, 60+ | - | metadata | speaker (2) |
| A2_speaker_channel | speech_mode | read, spontaneous, conversation | - | metadata | speaker (2) |
| A2_speaker_channel | bandwidth | wideband, narrowband | kHz | code | channel (2) |
| A2_speaker_channel | noise | digital_silence, well_below_voice, clearly_audible, close_to_voice | dB | code | channel (2) |
| A2_speaker_channel | reverb | none, short, audible | ms | code | space (2) |
| B_voice | accent | standard, regional | - | converter | speaker (2) |
| B_voice | voice_quality | modal, breathy, creaky, tense, nasal, rough, relaxed | - | converter | source (2) |
| B_voice | timbre | bright, dark, neutral | - | converter | source (2) |
| B_voice | articulation | lengthened, cut_off | - | converter | lengthened -> morphology; cut_off -> timing |
| B_voice | emphasis | - | - | converter | morphology (3) |
| C_sounds | event | breath, laugh, throat_or_cough, filled_pause, tone, any | - | converter | event (3); any absent -> other_sounds |
| C_sounds | background | hum, hiss, traffic, voices, music, noise | - | converter | other_sounds (3) |
| C_sounds | artifact | codec, clipping, muffled, distortion | - | converter | channel (2) |
| C_sounds | room | small, large, outdoor | - | converter | space (2) |
| C_sounds | reaction_to_noise | none, louder, slower, pauses | - | converter | coupling (2) |
| D_intent | addressee | none, individual, group | - | converter | addressee (2) |
| D_intent | purpose (PROVISIONAL) | corpus_reading, explaining, describing_narrating, asking_requesting, conversational, reflecting, reassuring | - | converter | subtext (2) |
| D_intent | affect | neutral, positive, negative | - | converter | subtext (2) |
| D_intent | change | rate, loudness, pitch, voice_quality, emotion, intent | - | converter | change (2) |
| * | unmapped | other | - | converter | type named in note |

## Claim fields

`evidence`, `atom`, `value`, `number`, `start`, `end`, `polarity`, `level`, `hedged`, `count`, `note`

Cleaned claims omit defaults/nulls: missing `polarity` = present, missing `hedged` = false.
