#!/usr/bin/env python
"""Hand-written dummy question bank (ESR) and anchor set (ECTR) for the 16 clips in data/dummy/samples.jsonl.

Everything in AUTHORED below was written by hand from, per clip:
  - the fresh MEASURED block of the dev WAV (samples.jsonl `measured`)      -> kind "measured" (also in the prompt)
  - the known transform (event + time, noise, reverb, phone) and metadata  -> kind "heard"
  - the dataset transcript (what the speaker talks about)                  -> kind "heard"
This script only shuffles the answer position (seeded, A-D; E is always "Not given") and writes the two JSONL files.

Run:  .venv/bin/python -I scripts/build_dummy_bank.py
"""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DUMMY = ROOT / "data" / "dummy"
NOT_GIVEN = "Not given"
POINT_HALF_WIDTH_S = 0.25

# ---- shared option sets -------------------------------------------------------------------------------------------
WOMAN = ("a woman", ["a man", "a young boy", "a young girl"])
MAN = ("a man", ["a woman", "a young girl", "a young boy"])
YOUNG = ("a young adult, under thirty", ["middle-aged, thirty to sixty", "elderly, over sixty", "a child or teenager"])
MIDDLE = ("middle-aged, thirty to sixty", ["a young adult, under thirty", "elderly, over sixty", "a child or teenager"])
ELDER = ("elderly, over sixty", ["a young adult, under thirty", "middle-aged, thirty to sixty", "a child or teenager"])
HINDI = ("Hindi", ["Tamil", "Bengali", "Marathi"])
TAMIL = ("Tamil", ["Hindi", "Telugu", "Malayalam"])
NO_EVENT = ("no other sound event", ["a dog barking", "a cough", "a knock on a door"])
DRY = ("dry, with no audible tail", ["strongly reverberant, like a large hall", "like a tiled bathroom with a long ring",
                                     "like a stairwell with clear echoes"])
WIDEBAND = ("wideband, with no band limit", ["narrowband and telephone-like", "heavily clipped and distorted",
                                             "muffled, as if heard through a wall"])
PHONE = ("narrowband and telephone-like", ["wideband, with no band limit", "heavily clipped and distorted",
                                           "muffled, as if heard through a wall"])
NOISE_BELOW = ("mixed background noise, well below the voice", ["loud music", "other people talking, clearly audible",
                                                                "complete digital silence"])
SILENCE = ("digital silence between the words", ["a loud mains hum", "music playing", "other people talking"])


def q(dimension, kind, passage, answer_and_distractors, source):
    answer, distractors = answer_and_distractors
    return {"dimension": dimension, "kind": kind, "passage": passage, "answer": answer, "distractors": distractors,
            "evidence_source": source}


def lang(x): return q("language", "heard", "The speaker talks in [BLANK].", x, "metadata: language")
def gender(x): return q("gender", "heard", "The voice belongs to [BLANK].", x, "metadata: gender")
def age(x): return q("age", "heard", "By the sound of the voice, the speaker is [BLANK].", x, "metadata: age_group")
def content(ans, dis): return q("content", "heard", "The speaker is talking about [BLANK].", (ans, dis), "transcript")
def others(x=NO_EVENT): return q("other_sounds", "heard", "Apart from the speaker's voice, [BLANK] is heard.", x, "transform: none inserted")
def event(ans, dis, src): return q("event", "heard", "Apart from ordinary speech, the clip contains [BLANK].", (ans, dis), src)
def groups(n, dis): return q("breath_groups", "measured", "The speech is divided into [BLANK] breath groups.", (str(n), [str(d) for d in dis]), "MEASURED: speech stretches")
def median(hz, dis): return q("median_pitch", "measured", "The median pitch is about [BLANK] Hz.", (str(hz), [str(d) for d in dis]), "MEASURED: median pitch")
def longest(ms, dis): return q("longest_pause", "measured", "The longest pause lasts about [BLANK] ms.", (str(ms), [str(d) for d in dis]), "MEASURED: pauses")
def pace(v, dis): return q("pace", "measured", "The overall pace is about [BLANK] syllables a second.", (str(v), [str(d) for d in dis]), "MEASURED: overall pace")
def highest(ans, dis): return q("highest_pitch_phrase", "measured", "The highest-pitched phrase is the one at about [BLANK].", (ans, dis), "MEASURED: pitch by phrase")
def lowest(ans, dis): return q("lowest_pitch_phrase", "measured", "The lowest-pitched phrase is the one at about [BLANK].", (ans, dis), "MEASURED: pitch by phrase")
def room(x, kind="measured", src="MEASURED: room"): return q("room", kind, "The room sounds [BLANK].", x, src)
def channel(x): return q("channel", "measured", "The recording channel is [BLANK].", x, "MEASURED: channel")
def floor(x): return q("noise_floor", "measured", "Under the voice there is [BLANK].", x, "MEASURED: noise floor")


def iv(event, start, end, source):
    return {"event": event, "start": start, "end": end, "kind": "interval", "evidence_source": source}


def pt(event, t, source):
    return {"event": event, "start": t, "end": t, "kind": "point", "evidence_source": source}


# ---- the hand-written content -------------------------------------------------------------------------------------
AUTHORED = {
    # [0] control, Tamil, woman 60+, 13.7 s (round 1 called her a man and invented a list of foods)
    "ta_indicvoices_r_70efe840375304f7": {
        "questions": [
            lang(TAMIL), gender(WOMAN), age(ELDER),
            content("vegetable plants she grows, such as banana, brinjal and bitter gourd",
                    ["foods she has eaten, such as curd, rice and fish", "a train journey to another town",
                     "the price of gold jewellery"]),
            others(),
            groups(8, [3, 5, 12]), median(140, [105, 185, 240]), longest(750, [300, 1400, 2200]),
            highest("9.0–9.8 s", ["3.6–4.2 s", "0.0–0.6 s", "12.5–13.7 s"]),
            room(DRY),
            floor(("a low hum, well below the voice", ["loud music", "other people talking, clearly audible",
                                                       "complete digital silence"])),
        ],
        "anchors": [
            iv("the longest pause", 8.29, 9.04, "MEASURED: pauses (750 ms)"),
            iv("the phrase with the highest pitch", 9.04, 9.75, "MEASURED: pitch by phrase (177 Hz)"),
            iv("the phrase with the lowest pitch", 3.58, 4.22, "MEASURED: pitch by phrase (119 Hz)"),
            pt("the only soft onset", 5.56, "MEASURED: phrase 5.56–8.29 s, soft onset"),
        ],
    },
    # [1] control, Hindi, man 60+, 18.4 s
    "hi_indicvoices_0ceea8429f3f1d8e": {
        "questions": [
            lang(HINDI), gender(MAN), age(ELDER),
            content("putting his savings back into farming: seed, fertiliser and ploughing",
                    ["selling vegetables at a weekly market", "repairing a tractor engine", "a wedding in his village"]),
            others(),
            groups(6, [3, 9, 12]), longest(830, [400, 1600, 2500]),
            lowest("2.0–2.9 s", ["3.7–9.3 s", "12.6–13.5 s", "13.9–17.6 s"]),
            q("speech_start", "measured", "The first words begin at about [BLANK] s.",
              ("0.9", ["0.0", "2.0", "3.7"]), "MEASURED: speech stretches"),
            channel(WIDEBAND),
            floor(("a broadband hiss, well below the voice", ["loud traffic noise", "music playing",
                                                              "other people talking"])),
        ],
        "anchors": [
            iv("the longest pause", 2.90, 3.73, "MEASURED: pauses (830 ms)"),
            iv("the phrase with the lowest pitch", 2.00, 2.90, "MEASURED: pitch by phrase (130 Hz)"),
            pt("the only soft onset", 13.93, "MEASURED: phrase 13.93–17.64 s, soft onset"),
            iv("the final breath group", 13.93, 17.64, "MEASURED: speech stretches"),
        ],
    },
    # [2] vocal event: laugh at 7.89–9.89 s. Hindi, woman 18–30, 18.7 s
    "hi_indicvoices_47f1229ee409a136": {
        "questions": [
            lang(HINDI), gender(WOMAN), age(YOUNG),
            event("a laugh", ["a cough", "a sneeze", "a dog barking"], "transform: laughing 7.89–9.89 s"),
            content("old social practices that have ended or declined, such as child marriage, sati and dowry",
                    ["preparing for a school examination", "a recipe for a festival sweet", "her daily bus commute"]),
            median(246, [120, 180, 400]), longest(430, [150, 900, 1600]),
            q("final_contour", "measured", "The final phrase ends with [BLANK].",
              ("a fall of about two semitones", ["a rise of about five semitones", "a level contour",
                                                 "a fall of about eight semitones"]), "MEASURED: phrase 17.19–18.60 s"),
            room(DRY), floor(NOISE_BELOW),
        ],
        "anchors": [
            iv("a laugh", 7.89, 9.89, "transform: laughing"),
            iv("the longest pause", 7.44, 7.87, "MEASURED: pauses (430 ms)"),
            iv("the phrase with the lowest pitch", 10.12, 12.44, "MEASURED: pitch by phrase (236 Hz)"),
            iv("the final phrase, which ends with a fall of about two semitones", 17.19, 18.60, "MEASURED: phrases"),
        ],
    },
    # [3] vocal event: cough at 16.74–18.74 s. Tamil, woman 60+, 22.3 s
    "ta_indicvoices_r_50bc6a496466a0bd": {
        "questions": [
            lang(TAMIL), gender(WOMAN), age(ELDER),
            event("a cough", ["a laugh", "a sneeze", "a knock on a door"], "transform: coughing 16.74–18.74 s"),
            content("growing plants in buckets and cut cans, with holes made in the bottom",
                    ["a shop that sells moonstones", "cooking rice for a festival", "a visit to the doctor"]),
            median(238, [130, 180, 330]), longest(540, [250, 1100, 2000]), pace(5.6, [2.5, 4.0, 8.0]),
            lowest("14.9–16.4 s", ["0.1–5.8 s", "6.3–8.4 s", "19.2–22.3 s"]),
            q("first_group_end", "measured", "The first breath group runs from the start to about [BLANK] s.",
              ("5.8", ["1.5", "3.0", "9.5"]), "MEASURED: speech stretches"),
        ],
        "anchors": [
            iv("a cough", 16.74, 18.74, "transform: coughing"),
            iv("the first breath group", 0.05, 5.76, "MEASURED: speech stretches"),
            iv("the phrase with the lowest pitch", 14.90, 16.38, "MEASURED: pitch by phrase (218 Hz)"),
            iv("the longest pause", 5.76, 6.30, "MEASURED: pauses (540 ms)"),
        ],
    },
    # [4] vocal event: sneeze at 10.50–10.92 s. Hindi, man 60+, 15.3 s
    "hi_indicvoices_r_e4c21f6c198b3a28": {
        "questions": [
            lang(HINDI), gender(MAN), age(ELDER),
            event("a sneeze", ["a cough", "a laugh", "a car horn"], "transform: sneezing 10.50–10.92 s"),
            content("festivals celebrated in Madhya Pradesh, such as Holi and Diwali",
                    ["cricket matches in his town", "the monsoon harvest", "a railway timetable"]),
            groups(6, [3, 9, 12]), median(114, [80, 160, 220]), longest(430, [120, 800, 1500]),
            lowest("8.0–10.3 s", ["0.0–2.8 s", "3.1–5.1 s", "11.4–15.3 s"]),
            floor(NOISE_BELOW),
        ],
        "anchors": [
            iv("a sneeze", 10.50, 10.92, "transform: sneezing"),
            iv("the longest pause", 10.93, 11.36, "MEASURED: pauses (430 ms)"),
            iv("the phrase with the lowest pitch", 8.01, 10.27, "MEASURED: pitch by phrase (109 Hz)"),
            iv("the final breath group", 11.36, 15.26, "MEASURED: speech stretches"),
        ],
    },
    # [5] vocal event: loud breath at 5.87–6.71 s. Tamil, man 30–45, 16.3 s (round 1 invented the Mughal Empire)
    "ta_indicvoices_8dd152550b07f87c": {
        "questions": [
            lang(TAMIL), gender(MAN), age(MIDDLE),
            event("a loud breath", ["a cough", "a laugh", "keyboard typing"], "transform: breathing 5.87–6.71 s"),
            content("the numbers of doctors and nurses in India compared with other places",
                    ["the Mughal Empire and the Chola dynasty", "a recipe for fish curry", "bus routes in Chennai"]),
            median(130, [90, 180, 250]), longest(970, [300, 1800, 3000]), pace(6.4, [2.5, 4.0, 9.0]),
            lowest("15.1–16.3 s", ["0.0–1.2 s", "7.7–8.1 s", "8.6–12.9 s"]),
            floor(SILENCE),
        ],
        "anchors": [
            iv("a loud breath", 5.87, 6.71, "transform: breathing"),
            iv("the longest pause", 6.68, 7.65, "MEASURED: pauses (970 ms)"),
            iv("the phrase with the lowest pitch", 15.11, 16.31, "MEASURED: pitch by phrase (113 Hz)"),
            pt("the first abrupt onset", 7.65, "MEASURED: phrase 7.65–8.10 s, abrupt onset (earlier ones are soft)"),
        ],
    },
    # [6] sound event: alarm at 1.37–3.37 s. Tamil, woman 60+, 20.7 s (round 1 called her a man)
    "ta_indicvoices_r_3921edd058580d70": {
        "questions": [
            lang(TAMIL), gender(WOMAN), age(ELDER),
            event("an alarm beeping", ["a car horn", "a dog barking", "a knock on a door"],
                  "transform: clock_alarm 1.37–3.37 s"),
            content("thanking a caterer and planning to order from them for future family functions",
                    ["a complaint about a late train", "teaching a child to read", "repairing a bicycle"]),
            groups(9, [4, 6, 14]), median(216, [110, 150, 320]), pace(6.0, [2.5, 4.0, 9.0]),
            lowest("3.8–8.0 s", ["8.6–9.5 s", "13.1–15.8 s", "19.4–20.6 s"]),
            room(DRY),
        ],
        "anchors": [
            iv("an alarm beeping", 1.37, 3.37, "transform: clock_alarm"),
            iv("the phrase with the lowest pitch", 3.84, 8.03, "MEASURED: pitch by phrase (198 Hz)"),
            iv("the 600 ms pause", 8.03, 8.63, "MEASURED: pauses (the only 600 ms pause)"),
            iv("the final breath group", 19.42, 20.58, "MEASURED: speech stretches"),
        ],
    },
    # [7] sound event: door knock at 14.23–16.23 s. Tamil, man 30–45, 21.8 s
    "ta_indicvoices_r_b280732124534963": {
        "questions": [
            lang(TAMIL), gender(MAN), age(MIDDLE),
            event("knocking on a door", ["a dog barking", "a car horn", "a cough"],
                  "transform: door_wood_knock 14.23–16.23 s"),
            content("the features of a mobile phone, such as camera clarity and storage",
                    ["a cricket match he watched", "how to cook biryani", "a bus journey to Madurai"]),
            q("code_mixing", "heard", "The Tamil speech is mixed with many [BLANK] words.",
              ("English", ["Hindi", "Telugu", "Arabic"]), "transcript: camera, clarity, excellent, capacity"),
            median(120, [85, 170, 230]), longest(740, [300, 1400, 2500]),
            highest("19.1–21.7 s", ["0.1–0.7 s", "4.3–8.0 s", "8.4–13.9 s"]),
            channel(WIDEBAND),
        ],
        "anchors": [
            iv("knocking on a door", 14.23, 16.23, "transform: door_wood_knock"),
            iv("the longest pause", 16.23, 16.97, "MEASURED: pauses (740 ms)"),
            iv("the phrase with the highest pitch", 19.14, 21.68, "MEASURED: pitch by phrase (134 Hz)"),
            iv("the first breath group", 0.05, 0.73, "MEASURED: speech stretches"),
        ],
    },
    # [8] sound event: car horn at 1.42–3.42 s. Hindi, woman (age unknown), 19.0 s
    "hi_vaani_transcript_f07d76bdb0fe3e69": {
        "questions": [
            lang(HINDI), gender(WOMAN),
            event("a car horn", ["a dog barking", "an alarm beeping", "a sneeze"], "transform: car_horn 1.42–3.42 s"),
            content("a picture she is describing: a long bridge, trees, water and a man on a bike",
                    ["her morning cooking routine", "a festival in her village", "the price of vegetables"]),
            groups(6, [3, 9, 12]), median(198, [110, 150, 290]), longest(900, [350, 1700, 3000]),
            highest("0.0–0.6 s", ["3.9–5.4 s", "9.0–12.4 s", "13.2–19.0 s"]),
            room(DRY), floor(SILENCE),
        ],
        "anchors": [
            iv("a car horn", 1.42, 3.42, "transform: car_horn"),
            iv("the longest pause", 8.12, 9.02, "MEASURED: pauses (900 ms)"),
            iv("the phrase with the highest pitch", 0.00, 0.56, "MEASURED: pitch by phrase (219 Hz)"),
            iv("the final breath group", 13.17, 19.00, "MEASURED: speech stretches"),
        ],
    },
    # [9] added noise, clearly audible. Hindi, man 18–30, 16.8 s (round 1 called him a woman)
    "hi_indicvoices_r_ca5e2640f4ac1b96": {
        "questions": [
            lang(HINDI), gender(MAN), age(YOUNG),
            content("how Darbhanga got its name and why it became famous",
                    ["a wedding ceremony he attended", "methods of growing rice", "a journey by train"]),
            q("noise_level", "heard", "Under the voice there is [BLANK].",
              ("clearly audible background noise", ["no audible background at all",
                                                    "a barely audible hiss, far below the voice", "a single short beep"]),
              "transform: noise, audible"),
            others(("no separate sound event", ["a dog barking", "a cough", "a knock on a door"])),
            groups(3, [6, 9, 12]), median(187, [110, 140, 280]), longest(470, [900, 1500, 2500]),
            q("first_contour", "measured", "The first phrase ends with [BLANK].",
              ("a rise of about five semitones", ["a fall of about five semitones", "a level contour",
                                                  "a rise of about one semitone"]), "MEASURED: phrase 0.29–3.83 s"),
        ],
        "anchors": [
            iv("the longest pause", 3.83, 4.30, "MEASURED: pauses (470 ms)"),
            iv("the phrase with the highest pitch", 4.30, 9.55, "MEASURED: pitch by phrase (199 Hz)"),
            iv("the first phrase, which ends with a rise of about five semitones", 0.29, 3.83, "MEASURED: phrases"),
            iv("the final breath group", 9.80, 16.72, "MEASURED: speech stretches"),
        ],
    },
    # [10] added babble (other people talking), audible at 20 dB. Hindi, man 45–60, 19.8 s
    "hi_indicvoices_r_34f8c782f49d3e7a": {
        "questions": [
            lang(HINDI), gender(MAN), age(MIDDLE),
            q("noise_type", "heard", "In the background, [BLANK] can be heard.",
              ("other people talking", ["music playing", "traffic and car horns", "rain falling"]),
              "transform: babble"),
            q("noise_level", "heard", "The background is [BLANK].",
              ("clearly audible under the voice", ["far below the voice and barely noticeable",
                                                   "louder than the voice", "absent: digital silence"]),
              "transform: babble, audible at 20 dB"),
            content("why a garden is the best place for gardening, compared with a courtyard or a roof",
                    ["repairing a motorcycle", "a school annual function", "a cricket match"]),
            median(150, [95, 210, 280]), longest(420, [800, 1500, 2500]), pace(4.1, [2.0, 6.0, 8.0]),
            highest("3.8–5.2 s", ["0.1–0.4 s", "1.9–3.5 s", "11.1–19.8 s"]),
            q("final_group_length", "measured", "The final breath group lasts about [BLANK] seconds.",
              ("9", ["2", "4", "15"]), "MEASURED: speech stretches (11.05–19.83 s)"),
        ],
        "anchors": [
            iv("the longest pause", 0.43, 0.85, "MEASURED: pauses (420 ms)"),
            iv("the phrase with the highest pitch", 3.80, 5.16, "MEASURED: pitch by phrase (161 Hz)"),
            iv("the phrase with the lowest pitch", 1.93, 3.52, "MEASURED: pitch by phrase (122 Hz)"),
            iv("the final breath group", 11.05, 19.83, "MEASURED: speech stretches"),
        ],
    },
    # [11] strong added reverb (large room, RT60 1.6 s); MEASURED has no room line. Tamil, woman 60+, 16.3 s
    "ta_indicvoices_r_0ca39b5e5a70212c": {
        "questions": [
            lang(TAMIL), gender(WOMAN), age(ELDER),
            room(("strongly reverberant, like a large hall", ["completely dry, with no tail",
                                                              "slightly live, with only a very short tail",
                                                              "muffled, as if under a blanket"]),
                 kind="heard", src="transform: room strong, RT60 1.61 s"),
            content("how happy she is with her old two-burner gas stove",
                    ["a visit to a temple", "the price of gold", "her grandson's school"]),
            others(),
            groups(2, [5, 8, 11]), median(170, [110, 240, 310]),
            q("only_pause", "measured", "The only pause lasts about [BLANK] ms.",
              ("210", ["600", "1200", "2000"]), "MEASURED: pauses"),
            q("first_contour", "measured", "The first phrase ends with [BLANK].",
              ("a rise of about six semitones", ["a fall of about five semitones", "a level contour",
                                                 "a rise of about one semitone"]), "MEASURED: phrase 0.09–12.80 s"),
            pace(6.1, [3.0, 4.3, 9.0]),
        ],
        "anchors": [
            iv("the first breath group", 0.09, 12.80, "MEASURED: speech stretches"),
            iv("the second breath group, which ends with a fall of about five semitones", 13.01, 15.61,
               "MEASURED: phrases"),
            iv("the only pause", 12.80, 13.01, "MEASURED: pauses (210 ms)"),
        ],
    },
    # [12] moderate added reverb. Hindi, woman 30–45, 20.0 s
    "hi_indicvoices_d59d63f6baab1b47": {
        "questions": [
            lang(HINDI), gender(WOMAN), age(MIDDLE),
            q("room", "heard", "The room [BLANK].",
              ("adds a moderate, audible tail to the voice", ["is completely dry, with no tail at all",
                                                              "has a very long, cathedral-like echo",
                                                              "sounds like open air with wind"]),
              "transform: room moderate"),
            content("getting a message across with gestures or with the help of a translator",
                    ["cooking for a large family", "choosing a mobile phone", "farming in the rainy season"]),
            others(),
            q("loudness_change", "measured", "From the first half to the second, the overall loudness [BLANK].",
              ("falls by about 4 dB", ["rises by about 4 dB", "stays the same", "falls by about 15 dB"]),
              "MEASURED: overall loudness"),
            groups(10, [3, 5, 16]), median(206, [120, 150, 300]), longest(870, [300, 1600, 2600]),
            highest("0.1–2.8 s", ["5.6–6.8 s", "14.5–15.4 s", "18.8–19.2 s"]),
        ],
        "anchors": [
            iv("the longest pause", 6.79, 7.66, "MEASURED: pauses (870 ms)"),
            iv("the phrase with the highest pitch", 0.06, 2.77, "MEASURED: pitch by phrase (223 Hz)"),
            iv("the phrase that ends with a fall of about seven semitones", 11.06, 12.17, "MEASURED: phrases"),
            iv("the final, very short breath group", 18.75, 19.24, "MEASURED: speech stretches"),
        ],
    },
    # [13] phone codec (G.711 mu-law). Tamil, man 18–30, 13.5 s (round 1 said fifties and invented a meeting)
    "ta_indicvoices_r_1ccacdd65071facf": {
        "questions": [
            lang(TAMIL), gender(MAN), age(YOUNG),
            channel(PHONE),
            content("a method for learning to paint, using pictures converted to three dimensions",
                    ["a member who was absent from a meeting", "cancelling a train ticket", "a cricket commentary"]),
            others(),
            groups(8, [3, 5, 13]), median(153, [100, 220, 290]), longest(880, [150, 1700, 2600]),
            highest("6.6–7.4 s", ["0.0–2.0 s", "3.2–3.9 s", "10.3–13.3 s"]),
            room(DRY),
        ],
        "anchors": [
            iv("the longest pause", 9.46, 10.34, "MEASURED: pauses (880 ms)"),
            iv("the phrase with the highest pitch", 6.61, 7.43, "MEASURED: pitch by phrase (184 Hz)"),
            pt("the only soft onset", 10.34, "MEASURED: phrase 10.34–13.34 s, soft onset"),
            iv("the phrase that ends with a fall of about five semitones", 7.74, 9.46, "MEASURED: phrases"),
        ],
    },
    # [14] phone codec (G.711 mu-law). Hindi, man (age unknown), 14.9 s
    "hi_vaani_transcript_f26fb92f059ad3bc": {
        "questions": [
            lang(HINDI), gender(MAN),
            channel(PHONE),
            content("a big office where online transactions can be done, with fans and lights",
                    ["a village fair", "a visit to a hospital", "a wedding feast"]),
            others(),
            groups(5, [2, 9, 13]), median(117, [80, 170, 240]), longest(820, [300, 1600, 2600]),
            lowest("9.2–11.2 s", ["0.1–2.0 s", "2.7–5.7 s", "12.0–14.9 s"]),
            q("first_contour", "measured", "The first phrase ends with [BLANK].",
              ("a rise of about eight semitones", ["a fall of about eight semitones", "a level contour",
                                                   "a rise of about one semitone"]), "MEASURED: phrase 0.05–2.00 s"),
            floor(SILENCE),
        ],
        "anchors": [
            iv("the longest pause", 11.17, 11.99, "MEASURED: pauses (820 ms)"),
            pt("the only soft onset", 2.70, "MEASURED: phrase 2.70–5.67 s, soft onset"),
            iv("the first phrase, which ends with a rise of about eight semitones", 0.05, 2.00, "MEASURED: phrases"),
            iv("the phrase with the lowest pitch", 9.15, 11.17, "MEASURED: pitch by phrase (110 Hz)"),
        ],
    },
    # [15] pitch shifted +4 st (measured median 216 Hz). Tamil, woman 30–45, 24.5 s.
    # Highest/lowest pitch phrases are tied (260 Hz twice, 205 Hz twice), so they are not used.
    "ta_indicvoices_8e1d1a22a390786a": {
        "questions": [
            lang(TAMIL), gender(WOMAN), age(MIDDLE),
            content("cancelling a train ticket and reading out a PNR number, a user ID and a password",
                    ["ordering food at a restaurant", "directions to a temple", "a weather report"]),
            others(),
            groups(9, [4, 6, 14]), median(216, [130, 170, 300]), longest(720, [250, 1400, 2400]),
            pace(5.4, [2.5, 3.8, 8.5]),
            q("final_contour", "measured", "The final phrase ends with [BLANK].",
              ("a fall of about three semitones", ["a rise of about three semitones", "a level contour",
                                                   "a fall of about nine semitones"]), "MEASURED: phrase 22.04–24.43 s"),
            room(DRY),
        ],
        "anchors": [
            iv("the longest pause", 5.00, 5.72, "MEASURED: pauses (720 ms)"),
            pt("the first soft onset", 4.15, "MEASURED: phrase 4.15–5.00 s, soft onset"),
            iv("the final phrase, which ends with a fall of about three semitones", 22.04, 24.43, "MEASURED: phrases"),
            iv("the first breath group", 0.00, 3.71, "MEASURED: speech stretches"),
        ],
    },
}


def seeded(clip_id: str, salt: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{clip_id}|{salt}".encode()).hexdigest()[:12], 16))


def build():
    samples = [json.loads(line) for line in open(DUMMY / "samples.jsonl", encoding="utf-8")]
    order = [s["clip_id"] for s in samples]
    missing = [c for c in order if c not in AUTHORED]
    extra = [c for c in AUTHORED if c not in order]
    assert not missing and not extra, f"clips out of sync: missing {missing}, extra {extra}"

    # Answer letters: a balanced A-D deck shuffled once for the whole bank, so each letter is used equally often.
    total = sum(len(AUTHORED[c]["questions"]) for c in order)
    deck = (list("ABCD") * (total // 4 + 1))[:total]
    random.Random(1500).shuffle(deck)

    n_q = n_a = 0
    with open(DUMMY / "question_bank.jsonl", "w", encoding="utf-8") as fq, \
         open(DUMMY / "anchors.jsonl", "w", encoding="utf-8") as fa:
        for s in samples:
            c = s["clip_id"]
            questions = []
            for i, item in enumerate(AUTHORED[c]["questions"], 1):
                letter = deck[n_q]
                n_q += 1
                dis = list(item["distractors"])
                seeded(c, f"q{i}").shuffle(dis)
                slots = [x for x in "ABCD" if x != letter]
                options = {letter: item["answer"], **dict(zip(slots, dis))}
                options = {k: options[k] for k in "ABCD"}
                options["E"] = NOT_GIVEN
                questions.append({"qid": f"q{i}", "dimension": item["dimension"], "kind": item["kind"],
                                  "passage": item["passage"], "options": options, "answer": letter,
                                  "evidence_source": item["evidence_source"]})
            fq.write(json.dumps({"clip_id": c, "group": s["group"], "subtype": s["subtype"],
                                 "language": s["language"], "questions": questions}, ensure_ascii=False) + "\n")
            anchors = [{"aid": f"a{i}", **a} for i, a in enumerate(AUTHORED[c]["anchors"], 1)]
            n_a += len(anchors)
            fa.write(json.dumps({"clip_id": c, "duration_s": s["duration_s"],
                                 "point_half_width_s": POINT_HALF_WIDTH_S, "anchors": anchors},
                                ensure_ascii=False) + "\n")
    print(f"{len(order)} clips, {n_q} questions, {n_a} anchors -> {DUMMY.relative_to(ROOT)}/"
          "{question_bank,anchors}.jsonl")


if __name__ == "__main__":
    build()
