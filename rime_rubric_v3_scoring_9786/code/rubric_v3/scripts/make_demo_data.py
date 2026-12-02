"""Create the SYNTHETIC demo evaluation set (4 clips, canonical format, synthetic wavs) and
demo prediction files. Demo data only: it exercises every rule of the scorer end to end.
It is not the real 20 dev clips and must never be mixed with them.

    python -m scripts.make_demo_data
"""
import json

import numpy as np

from configs import paths
from dsp.audio import write_wav

SR = 16000


def synth(duration, segments, f0, hum=False, lowpass_khz=None, seed=0, clip_at=None):
    """Harmonic 'voice' inside speech segments, exact digital zero elsewhere."""
    t = np.arange(int(duration * SR)) / SR
    x = np.zeros_like(t)
    rng = np.random.default_rng(seed)
    for s, e in segments:
        m = (t >= s) & (t < e)
        tt = t[m] - s
        vib = f0 * (1 + 0.03 * np.sin(2 * np.pi * 4 * tt))
        ph = 2 * np.pi * np.cumsum(vib) / SR
        sig = sum((0.25 / k) * np.sin(k * ph) for k in range(1, 12))
        env = np.minimum(1, np.minimum(tt / 0.03, (e - s - tt) / 0.03))
        x[m] = sig * env * 0.6 + 0.002 * rng.standard_normal(m.sum())
    if hum:
        x = x + 0.05 * np.sin(2 * np.pi * 50 * t)
    if lowpass_khz:
        X = np.fft.rfft(x)
        X[np.fft.rfftfreq(len(x), 1 / SR) > lowpass_khz * 1000] = 0
        x = np.fft.irfft(X, len(x))
    if clip_at:
        x = np.clip(x * 3.0, -clip_at, clip_at)
    return x


def C(atom, evidence, **kw):
    c = {"atom": atom, "evidence": evidence}
    c.update(kw)
    return c


def clips():
    out = []
    # 1 -- plain read sentence (Hindi), everything agrees
    out.append({
        "clip_id": "demo_hi_01", "language": "hi", "duration": 5.8, "wav": "wavs/demo_hi_01.wav",
        "transcript": "आज मौसम बहुत अच्छा है हम शाम को बाज़ार चलेंगे",
        "metadata": {"gender": "female", "age_range": [31, 36], "scenario": "read"},
        "measurements": {
            "A": {"median_f0": 210.0, "pitch_range": 5.0, "speaking_rate": 4.5, "bandwidth_khz": 7.8,
                  "noise_db": 45.0, "reverb_ms": 40.0, "loudness_range_db": 2.0,
                  "pauses": [{"start": 2.7, "end": 3.05}],
                  "breath_groups": [{"start": 0.0, "end": 2.7}, {"start": 3.05, "end": 5.8}],
                  "phrases": [{"start": 0.0, "end": 2.7, "f0_max": 250, "f0_min": 190, "final_move_st": -2.0, "rate": 4.6, "level_db": -20},
                              {"start": 3.05, "end": 5.8, "f0_max": 240, "f0_min": 180, "final_move_st": -2.5, "rate": 4.4, "level_db": -21}],
                  "onsets": [{"time": 0.0, "type": "soft"}, {"time": 3.05, "type": "soft"}],
                  "speech_segments": [[0.0, 2.7], [3.05, 5.8]]},
            "B": {"median_f0": 214.0, "pitch_range": 5.5, "noise_db": 47.0, "reverb_ms": 45.0, "bandwidth_khz": 7.6,
                  "pauses": [{"start": 2.72, "end": 3.04}]},
            "C": {"median_f0": 208.0, "noise_db": 44.0, "reverb_ms": 35.0},
        },
        "teacher": {"description": ("A woman in her thirties reading a prompt, median pitch about 210 Hz, range five "
                                    "semitones, clear modal voice, relaxed. Two breath groups with a 350 ms pause at the "
                                    "comma and one inhale in it. Pitch falls gently across each group, 4.5 syllables a "
                                    "second, soft onsets, no emphasis anywhere. Close microphone, a treated room, no "
                                    "reverberation, noise floor well below the voice. A faint periodic fan whoosh sits under the voice. "
                                    "Reading for a corpus, addressed to nobody. Nothing else happens."),
                    "runs": [[C("voice_quality", "clear modal voice", value="modal"),
                              C("voice_quality", "relaxed", value="relaxed"),
                              C("event", "one inhale in it", value="breath", start=2.8, end=3.0),
                              C("event", "Nothing else happens", value="any", polarity="absent"),
                              C("addressee", "addressed to nobody", value="none"),
                              C("purpose", "Reading for a corpus", value="corpus_reading"),
                              C("affect", "clear modal voice", value="neutral"),
                              C("emphasis", "no emphasis anywhere", value="none"),
                              C("background", "faint periodic fan whoosh", value="other", note="faint periodic fan whoosh under the voice"),
                              C("voice_quality", "clear modal voice", value="creaky", polarity="absent")]]},
    })
    # 2 -- narrowband phone call, conflicting DSP, laugh, hum, 3 teacher runs
    out.append({
        "clip_id": "demo_hi_02", "language": "hi", "duration": 9.2, "wav": "wavs/demo_hi_02.wav",
        "transcript": "अरे वो तो भूल ही गई चलो कोई बात नहीं",
        "metadata": {"gender": "male", "age_range": [58, 66], "scenario": "conversation"},
        "measurements": {
            "A": {"median_f0": 150.0, "pitch_range": 9.0, "speaking_rate": 5.0, "bandwidth_khz": 3.4, "noise_db": 20.0,
                  "reverb_ms": 30.0,
                  "pauses": [{"start": 3.9, "end": 4.6}],
                  "phrases": [{"start": 0.0, "end": 3.9, "f0_max": 180, "f0_min": 120, "final_move_st": -0.4, "rate": 6.3, "level_db": -18},
                              {"start": 4.6, "end": 9.2, "f0_max": 200, "f0_min": 110, "final_move_st": 3.0, "rate": 4.1, "level_db": -29}],
                  "onsets": [{"time": 0.0, "type": "abrupt"}, {"time": 4.6, "type": "abrupt"}],
                  "speech_segments": [[0.0, 3.9], [4.6, 9.2]]},
            "B": {"median_f0": 152.0, "bandwidth_khz": 3.3, "noise_db": 30.0, "pitch_range": 13.0, "reverb_ms": 32.0,
                  "pauses": [{"start": 3.95, "end": 4.55}]},
            "C": {"median_f0": 190.0, "bandwidth_khz": 3.6, "noise_db": 50.0, "pitch_range": 16.0},
        },
        "teacher": {"description": ("A narrowband mobile call. An older man speaking to a friend; a steady low hum behind "
                                    "the voice. He stops mid-word, then laughs at 5.6 to 6.4 s with three closed-mouth "
                                    "pulses. The voice is rough and tense, slowing down after the laugh. "
                                    "The laugh is at himself, not at the listener."),
                    "runs": [[C("event", "laughs at 5.6 to 6.4 s", value="laugh", start=5.6, end=6.4, count=3),
                              C("background", "steady low hum", value="hum"),
                              C("voice_quality", "rough", value="rough"),
                              C("voice_quality", "tense", value="tense"),
                              C("addressee", "speaking to a friend", value="individual"),
                              C("change", "slowing down after the laugh", value="rate", start=6.4, end=9.2),
                              C("unmapped", "laugh is at himself", value="other", note="subtext: the laugh is self-mocking, aimed at himself not the listener")],
                             [C("event", "laughs", value="laugh", start=5.7, end=6.3),
                              C("background", "steady low hum", value="hum"),
                              C("voice_quality", "rough", value="rough"),
                              C("addressee", "speaking to a friend", value="individual"),
                              C("unmapped", "laugh is at himself", value="other", note="subtext: the laugh is self-mocking, aimed at himself not the listener")],
                             [C("event", "laughs", value="laugh", start=5.6, end=6.4),
                              C("background", "low hum", value="hum"),
                              C("voice_quality", "tense", value="tense"),
                              C("addressee", "to a friend", value="individual"),
                              C("change", "slowing down", value="rate", start=6.4, end=9.2)]],
                    "second_model": [C("event", "laugh", value="laugh"), C("background", "hum", value="hum")]},
    })
    # 3 -- Tamil, other event note, abrupt onset, single teacher run
    out.append({
        "clip_id": "demo_ta_01", "language": "ta", "duration": 8.4, "wav": "wavs/demo_ta_01.wav",
        "transcript": "என்ன டா இது நோ பால் புல் டாஸ்",
        "metadata": {"gender": "male", "age_range": [20, 25], "scenario": "extempore"},
        "measurements": {
            "A": {"median_f0": 150.0, "pitch_range": 12.0, "speaking_rate": 6.0, "bandwidth_khz": 7.9, "noise_db": 30.0,
                  "reverb_ms": 120.0, "loudness_range_db": 8.0,
                  "pauses": [{"start": 5.9, "end": 6.3}],
                  "phrases": [{"start": 0.0, "end": 2.8, "f0_max": 220, "f0_min": 140, "final_move_st": 4.0, "rate": 7.2, "level_db": -15},
                              {"start": 3.5, "end": 5.9, "f0_max": 170, "f0_min": 100, "final_move_st": -3.0, "rate": 3.6, "level_db": -19}],
                  "onsets": [{"time": 0.0, "type": "abrupt"}, {"time": 3.5, "type": "abrupt"}],
                  "speech_segments": [[0.0, 2.8], [3.5, 5.9], [6.3, 8.4]]},
            "B": {"median_f0": 153.0, "noise_db": 28.0, "reverb_ms": 130.0},
        },
        "teacher": {"description": ("A young man telling a cricket story to a friend, Chennai Tamil with English words. "
                                    "Bright forward voice. At 3.4 s a dry alveolar click transient cuts the flow. "
                                    "Mock disbelief performed for the friend. A small room with a ceiling fan rumble."),
                    "runs": [[C("accent", "Chennai Tamil", value="regional"),
                              C("timbre", "Bright forward voice", value="bright"),
                              C("event", "dry alveolar click transient", value="other", note="dry alveolar click transient", start=3.4, end=3.45),
                              C("addressee", "to a friend", value="individual"),
                              C("purpose", "telling a cricket story", value="describing_narrating"),
                              C("affect", "Mock disbelief", value="positive"),
                              C("room", "A small room", value="small"),
                              C("background", "ceiling fan rumble", value="hum", hedged=True)]]},
    })
    # 4 -- Tamil read, digital silence, reverb sources disagree, no pauses
    out.append({
        "clip_id": "demo_ta_02", "language": "ta", "duration": 4.0, "wav": "wavs/demo_ta_02.wav",
        "transcript": "இன்று காலை மழை பெய்தது",
        "metadata": {"gender": "female", "age_range": [44, 52], "scenario": "read"},
        "measurements": {
            "A": {"median_f0": 230.0, "pitch_range": 4.0, "speaking_rate": 3.0, "bandwidth_khz": 7.9, "noise_db": 65.0,
                  "reverb_ms": 300.0, "pauses": [],
                  "speech_segments": [[0.2, 3.8]]},
            "B": {"median_f0": 228.0, "noise_db": 63.0, "reverb_ms": 200.0},
        },
        "teacher": {"description": "A woman reading slowly in a large hall with a long echo. Nothing else happens.",
                    "runs": [[C("room", "a large hall", value="large"),
                              C("event", "Nothing else happens", value="any", polarity="absent"),
                              C("purpose", "reading", value="corpus_reading")]]},
    })
    return out


def wav_specs():
    return {
        "demo_hi_01": dict(duration=5.8, segments=[(0.0, 2.7), (3.05, 5.8)], f0=210),
        "demo_hi_02": dict(duration=9.2, segments=[(0.0, 3.9), (4.6, 9.2)], f0=150, hum=True, lowpass_khz=3.4),
        "demo_ta_01": dict(duration=8.4, segments=[(0.0, 2.8), (3.5, 5.9), (6.3, 8.4)], f0=150),
        "demo_ta_02": dict(duration=4.0, segments=[(0.2, 3.8)], f0=230),
    }


def preds():
    good = {
        "demo_hi_01": [C("gender", "A woman", value="female"), C("age_group", "thirties", value="30-45"),
                       C("speech_mode", "reading", value="read"), C("language", "Hindi", value="hi"),
                       C("median_f0", "about 210 Hz", number=205.0), C("pitch_range", "five semitones", number=5.0),
                       C("pause", "350 ms pause", number=340.0, start=2.7, end=3.05),
                       C("breath_group", "two breath groups", count=2),
                       C("speaking_rate", "4.5 syllables a second", value="average", number=4.5),
                       C("voice_quality", "modal", value="modal"), C("voice_quality", "relaxed", value="relaxed"),
                       C("event", "an inhale", value="breath", start=2.8, end=3.0),
                       C("event", "Nothing else happens", value="any", polarity="absent"),
                       C("noise", "noise floor well below the voice", value="well_below_voice"),
                       C("reverb", "no reverberation", value="none"),
                       C("addressee", "to nobody", value="none"), C("purpose", "corpus", value="corpus_reading"),
                       C("background", "fan whoosh", value="other", note="faint periodic fan whoosh under the voice")],
        "demo_hi_02": [C("gender", "a man", value="male"), C("bandwidth", "narrowband call", value="narrowband"),
                       C("event", "laughs 5.6-6.4", value="laugh", start=5.6, end=6.4),
                       C("background", "hum", value="hum"), C("voice_quality", "rough", value="rough"),
                       C("addressee", "a friend", value="individual"),
                       C("unmapped", "laughing at himself", value="other", note="subtext: self-mocking laugh aimed at himself")],
        "demo_ta_01": [C("gender", "man", value="male"), C("timbre", "bright", value="bright"),
                       C("event", "click at 3.4", value="other", note="a dry alveolar click transient", start=3.4, end=3.5),
                       C("onset", "abrupt start", value="abrupt", start=0.0, end=0.0),
                       C("addressee", "friend", value="individual")],
        "demo_ta_02": [C("gender", "woman", value="female"), C("noise", "silent background", value="digital_silence"),
                       C("room", "large hall", value="large"), C("speaking_rate", "slowly", value="slow"),
                       C("event", "Nothing else", value="any", polarity="absent")],
    }
    mid = {
        "demo_hi_01": [C("gender", "woman", value="female"), C("median_f0", "around 240 Hz", number=240.0),
                       C("pause", "a pause", start=None), C("speaking_rate", "fast", value="fast"),
                       C("voice_quality", "breathy", value="breathy"),
                       C("event", "a door slams", value="other", note="a door slams in the background"),
                       C("unmapped", "she says 'gaadi'", value="other", note="speaker says the word 'gaadi'"),
                       C("purpose", "explaining", value="explaining", hedged=True)],
        "demo_hi_02": [C("gender", "woman", value="female"), C("event", "laugh", value="laugh", start=1.0, end=1.5),
                       C("pause", "pause mid-phrase", start=1.5, end=2.0),
                       C("background", "warm pleasant ambience", value="other", note="warm pleasant ambience"),
                       C("bandwidth", "wideband", value="wideband")],
        "demo_ta_01": [C("gender", "man", value="male"), C("timbre", "dark", value="dark"),
                       C("addressee", "a group", value="group"), C("event", "music", value="other", note="music plays at 7 s", start=7.0, end=8.0)],
    }
    lines = []
    for model, d in (("demo_good", good), ("demo_mid", mid)):
        for cid, cl in d.items():
            lines.append({"model": model, "clip_id": cid, "description": "", "claims": cl, "status": "ok"})
    lines.append({"model": "demo_mid", "clip_id": "demo_ta_02", "description": "", "claims": [
        {"atom": "noise", "value": "loud", "evidence": "loud"},               # invalid value -> dropped
        {"atom": "gender", "value": "female", "evidence": "woman", "colour": "x"}], "status": "ok"})  # extra key
    old = [{"model": "demo_oldformat", "clip_id": "demo_hi_01", "predictions": [
        {"item_type": "Source", "atomics": [{"label": "modal"}, {"label": "strain:relaxed"}]},
        {"item_type": "Other sounds", "atomics": [{"label": "nothing_else"}]},
        {"item_type": "Speaker", "atomics": [{"label": "female"}, {"label": "eastern_vowels"}]}]}]
    failed = [{"model": "demo_failed", "clip_id": c, "status": "oom"} for c in good]
    text_only = [{"model": "demo_textonly", "clip_id": "demo_hi_01", "description": "A woman reads a sentence."}]
    return {"demo_claims.jsonl": lines, "demo_oldformat.jsonl": old, "demo_failed.jsonl": failed,
            "demo_textonly.jsonl": text_only}


def main():
    d = paths.REPO_ROOT / "examples" / "demo_evaldata"
    (d / "wavs").mkdir(parents=True, exist_ok=True)
    with open(d / "clips.jsonl", "w", encoding="utf-8") as f:
        for c in clips():
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    for cid, spec in wav_specs().items():
        write_wav(d / "wavs" / f"{cid}.wav", synth(**spec), SR)
    pdir = paths.REPO_ROOT / "examples" / "demo_preds"
    pdir.mkdir(parents=True, exist_ok=True)
    for name, rows in preds().items():
        with open(pdir / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("demo data written to", d, "and", pdir)


if __name__ == "__main__":
    main()
