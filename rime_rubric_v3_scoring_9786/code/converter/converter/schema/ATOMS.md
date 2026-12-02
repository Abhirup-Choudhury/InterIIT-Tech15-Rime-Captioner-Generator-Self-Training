# Atomic ids the scorer knows

Generated from `configs/atom_registry.json` (the vocabulary of our dataset). Use these exact `atomic_id`s under the matching `item_type`. An id not in this list scores nothing (`scripts.check_preds` lists them). Aliases such as `gender`, `age`, `f0`, `median_pitch` are mapped automatically.

Columns: **timed** = give `start`/`end` in seconds (missing time earns +0.5, not +1); **unit** = put the number in `value` with this `unit`; **example labels** = wording seen in our data.

## speaker

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `accent_dialect` |  |  | standard tamil, standard southern indian, standard tamil with english loanwords, tamil with english loanwords, standard hindi |
| `language` |  |  | hindi, tamil |
| `speaker_age_range` |  | years | twenties, thirties, thirties to forties, fifties, around sixty |
| `speaker_gender` |  |  | woman, man, young girl |
| `speech_mode` |  |  | read sentence, spontaneous speech, picture description, spoken statement, spoken speech |

## source

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `breathiness` |  |  | slight breathiness, no breathiness, slight breathiness at phrase ends, slightly breathy, slight breathiness on phrase endings |
| `creakiness` |  |  | no creak, slight creakiness at phrase ends, slight creak, no creakiness, no significant creak |
| `hoarseness` |  |  | slightly gravelly, slightly gravelly timbre, slight rasp |
| `loudness_level` | yes | dB | quieter, relaxed, quieter than the rest, quieter phrase, quiet |
| `loudness_stability` |  | dB | relaxed, constant, constant throughout, constant loudness, steady throughout |
| `nasality` |  |  | slight nasality, slight nasal resonance, slightly nasal resonance, slight, slightly nasalized |
| `register_shift` |  | Hz | lower register, conversational register, relaxed, modal phonation, formal register |
| `resonance_brightness` |  |  | bright resonance, dark resonance, slightly dark resonance, neutral resonance, bright, forward resonance |
| `strain` |  |  | relaxed, no strain, slight tension, slightly tense articulation, slightly tense |
| `vocal_fry` |  |  | slight vocal fry, natural vibrato on sustained vowels, vocal fry at phrase ends, slight vocal fry at phrase endings, modal phonation |
| `voice_quality` |  |  | clear modal, modal phonation, clear modal phonation, clear modal with slight breathiness, clear modal voice |
| `voice_quality_change` |  |  | tightens slightly, vocal intensity peaks via pitch elevation and tempo increase, compressed quality, shifts slightly toward creaky, slight tension |

## morphology

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `abrupt_onset` | yes | Hz | abrupt onset, abrupt start, soft onset, abrupt onsets, soft start |
| `elongated_syllables` |  | pct | slight lengthening, mild lengthening, lengthening, stressed vowels, mild lengthening on content words carrying evaluative weight |
| `falling_intonation` | yes | st | fall, phrase end falls, gentle fall, fall of about two semitones, falling contour |
| `onset_type` | yes | Hz | abrupt onset, soft onset, abrupt onsets, soft onsets, soft start |
| `phrase_ending_type` | yes | st | level ending, fall, level end, level, level phrase end |
| `phrase_final_change` | yes | st | rise, fall, slight rise, falls, falling phrase end |
| `rising_intonation` | yes | st | rise, phrase end rises, slight rise, phrase-end rise, upward inflection |

## pitch

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `median_f0` |  | Hz | median pitch, average pitch, low pitch, lowest pitch, pitch centers |
| `pitch_contour` |  | st | level, level contour, falls gently, level at phrase end, level ending |
| `pitch_fall` | yes | st | fall, fall at end, fall at phrase end, falling, pitch falls |
| `pitch_jump` | yes | st | sharp drop, jump, fall, upward inflection, steep drop |
| `pitch_level` | yes | Hz | highest phrase, lowest phrase, highest pitch, lowest pitch, highest point |
| `pitch_range` |  | st | range, narrow range, wide range, internal range, span |
| `pitch_rise` | yes | st | rise, rise at end, rising, sharp rise, slight rise |
| `pitch_stability` |  | Hz | no emphasis anywhere, relatively stable, stable until end, steady pitch, steady pitch control |
| `pitch_variability` | yes | st | internal variation, minimal variation, minimal pitch variation, moderate variation, dynamic variation |

## timing

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `breath_group` |  | count | two groups, one continuous group, one group, three groups, one breath group |
| `cut_off` | yes |  | cuts off mid-thought, cuts off mid-sentence, cut off mid-thought |
| `interval_period` | yes | ms | one breath group, first breath group, two breath groups, breath group duration, continuous breath group |
| `pause_duration` | yes | ms | pause, brief pause, silence, brief silence, gap |
| `pause_location` | yes |  | pause, brief pause, silence, gap, brief silence |
| `pause_presence` |  | count | no pauses of 200 ms or more, no pauses, two breath groups, pauses present, no pauses over 200 ms |
| `rate_change` | yes | syll_per_s | accelerating, slowing, accelerating slightly, accelerates, accelerates slightly |
| `rhythm_pattern` |  |  | no emphasis anywhere, no emphasis, steady rhythm, natural conversational rhythm, accelerates mid-group |
| `speaking_rate` |  | syll_per_s | pace, steady pace, average pace, overall pace, fast pace |
| `speech_duration` | yes | s | continuous stretch, continuous breath group, continuous speech, continuous speech stretch, nearly seven seconds |
| `syllables_per_second` | yes | syll_per_s | pace, first group pace, second group pace, average pace, steady pace |

## event

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `event_identity` |  |  | naming, noise, filled pause, three barrels, unintelligible |
| `event_onset` | yes | s | inhale onset, nasal exhalation, background noise present, residual room reverb, inhalation occurs |
| `event_presence` |  | count | audible inhalation, audible inhale, no vocal events, no distinct vocal events, inhalation |
| `event_repetition` |  | count | repeating twice, repeats insistently, repeats twice, repeating term |

## channel

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `bandwidth_cutoff` |  | kHz | band edge, sharp cutoff, sharp cut-off, energy up to, cut off sharply |
| `bandwidth_limitation` |  | kHz | no band limit, wideband, wideband channel, wideband capture, narrowband telephone |
| `clipping` |  |  | clipping distortion, clipped syllables, loudest syllables clipped, mild distortion, clipped |
| `codec_artifact` |  |  | compression or low bitrate, compression, compressed transmission, compressed or low-bitrate, compressed or low-bitrate transmission |
| `distortion` |  |  | distortion, distortion from clipping, clips loudest syllables, distortion on peaks, muffled consonants |
| `hiss` |  |  | static hiss, broadband hiss, no hiss, persistent hiss, diffuse hisses |
| `microphone_type` |  |  | close microphone, close-miked, close-mic recording, muffled, close placement |
| `muffling` |  |  | slightly muffled timbre, muffled background texture, muffled consonants, muffled timbre, muffled high-frequency detail |
| `noise_floor` |  | Hz | mixed background noise, mixed background noise well below voice, mixed background noise well below the voice, digital silence, mixed background noise clearly audible |
| `phone_channel` |  | Hz | narrowband telephone-like, narrowband telephone, narrowband phone, telephone-like, narrowband telephone-like channel |

## space

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `reverberation_decay` |  |  | short tail, short room tail, no audible tail, short tails, short tail after phrase ends |
| `reverberation_presence` |  |  | no reverberation, audible reverberation, dry room, no audible tail, dry room with no audible tail |
| `reverberation_strength` |  |  | short room tail, voice lingers after phrase ends, linger briefly, linger briefly after each phrase ends, lets each phrase linger briefly |
| `room_size` |  |  | small room, dry room, small space, small enclosed space, small acoustic space |
| `room_type` |  |  | dry room, dry, dry acoustics, treated room, dry acoustic environment |
| `source_distance` |  |  | close microphone placement, close-miking, close microphone, close-miked, close-mic placement |

## other_sounds

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `acoustic_silence` | yes |  | silence, silence before speech, silence before speech onset, brief silence, opening silence |
| `environmental_sound_identity` |  |  | static interference, distinct telephone ring, distant barking, faint male talking, chatter |
| `environmental_sound_offset` | yes | s | faint overlapping speech ends, ringing ends, static hiss ends |
| `environmental_sound_onset` | yes | s | starts, child talking starts, faint overlapping speech starts, around middle, horn starts |
| `environmental_sound_presence` |  |  | mixed background noise, ambient street sounds, faint child talking, faint background whispering, insect sounds present |
| `no_other_events` |  |  | nothing else, nothing else happens, nothing else disrupts |
| `steady_background_sound` |  |  | low hum or rumble, low hum, audible under voice, mixed background noise, background noise |

## coupling

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `lombard_effect` |  |  | no reaction to noise, does not react, no adjustment for noise, does not react to noise, no adjustment to noise |
| `pitch_change_during_noise` |  | st | upward inflection, does not react by changing pace, no reactive changes, no reaction, dips slightly |
| `speech_masks_background` |  |  | does not react, continues smoothly through it, background noise continues unabated, well below voice, does not react to it |
| `speech_pause_after_event` |  |  | does not interrupt delivery, hesitation, no slowing, no pause for noise, vocalized hesitation |
| `voice_loudness_change_during_noise` |  | dB | does not react, no reaction, no reaction to noise, does not react to it, does not react to noise |
| `voice_quality_change_during_noise` | yes | dB | steady tone despite noise, maintaining same tense-modal quality, louder in second half, overall drop, decrease |

## addressee

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `direct_indirect_address` |  |  | direct, direct address, directly, direct request for information, addressing directly |
| `group_addressee` |  |  | general audience, others, friend or interviewer, multiple people, unseen audience |
| `individual_addressee` |  |  | unseen listener, unseen interlocutor, nobody, recorder, listener |
| `no_addressee` |  |  | addressed to nobody, nobody, unseen listener, addressing nobody, addressed to nobody specific |
| `recipient_context` |  |  | reading for a corpus, phone call, corpus, corpus reading, unseen listener |

## subtext

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `no_subtext` |  |  | neutral affect, without emotional inflection, neutral delivery, steady subtext, functional recitation |
| `reassurance` |  |  | steady informative tone, understanding concern, reassurance, no emphasis anywhere |
| `rhetorical_emphasis` |  |  | no emphasis anywhere, rhetorical question, no emphasis, rhetorical questioning directed outward, contrasting successful versus unsuccessful leadership before citing bihar’s former chief minister as example |
| `sarcasm` |  |  | mild uncertainty, checking comprehension, recalling spatial details |
| `self_directed_humour` |  |  | self-correction, directed inwardly, mild frustration directed inward, self-directed hesitation while thinking, reflective self-talk |
| `speech_purpose` |  |  | reading for a corpus, relaxed, reading for corpus, informative, descriptive |

## change

| atomic_id | timed | unit | example labels |
|---|---|---|---|
| `delivery_transition` |  |  | deliberate pacing to rapid enthusiasm, measured suggestion to quicker instruction, context to explanation, delivered steadily until closing definitively via terminal drop, steady narration to deliberate pointed delivery |
| `emotional_progression` |  |  | no emphasis anywhere, no emphasis, subdued to animated, cautious to assertive to definitive, growing emotional intensity |
| `intent_progression` |  |  | reflective conclusion, reflective commentary on evolving interpersonal dynamics, shift from descriptive to subdued remark, shifts from describing farmer suicides to asserting state responsibility, frustration through rapid articulation and steady downward shift |
| `no_change` |  |  | no reaction to noise, steady delivery, no emotional fluctuation, no change in delivery, does not alter delivery |
| `rate_progression` | yes |  | delivery picks up, slower, more deliberate, accelerates, speaks steadily, same rapid tempo |
