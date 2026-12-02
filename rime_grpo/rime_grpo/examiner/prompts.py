"""Examiner prompts and JSON schemas for ESR (cloze-and-choice) and ECTR (event-time cloze).

The examiner sees only the generated caption, never the audio or the reference caption (paper eq. 2 and 4).

Layouts of the user turn (the system prompt is always the same):
  caption_first   CAPTION, rules, questions          DEFAULT. One ESR call + one ECTR call; they share the prefix
                                                     [system + caption], which the server's prefix cache reuses
                                                     when the second call is sent after the first
  tasks_first     rules, questions, CAPTION          the question block is the same for all rollouts of a clip, so
                                                     it could be cached across rollouts; only the caption is new
  merged          rules, questions, events, CAPTION  one call for both tasks

Measured on the 16 dummy clips (bench/examiner_calibration.py, runs/bench/calibration_*): the caption has to come
first. With the caption after the questions the examiner marks 10 of 168 oracle statements wrong (caption_first: 1),
agrees with one-question-per-call on only 77% of answers (caption_first: 98%), and where the two layouts disagree
caption_first matches the answer key about 5 times as often. tasks_first and merged are kept for re-testing with
another examiner model, not for use.
"""
from __future__ import annotations

LAYOUTS = ("caption_first", "tasks_first", "merged")
STYLES = ("plain", "evidence", "hybrid")   # evidence: quote the deciding words of the caption before each answer;
                                           # hybrid: plain ESR + evidence ECTR

SYSTEM = (
    "You are a strict examiner. You are given a CAPTION that describes an audio clip, and a task about it. "
    "The caption is your only evidence: you cannot hear the audio and you must not use outside knowledge or guess. "
    "Answer with JSON only, exactly in the requested format."
)

CAPTION_BLOCK = "CAPTION:\n<<<\n{caption}\n>>>"

ESR_RULES = (
    "multiple-choice questions.\n"
    "Each question is either a direct question or a passage with one [BLANK], and has five options A-E. Option E "
    "(\"Not given\" or \"Info not available\") means the caption does not give the answer.\n"
    "Rules:\n"
    "- Choose A, B, C or D only if the caption explicitly states that option or clearly entails it.\n"
    "- If the caption says nothing about it, is vague, or supports none of A-D, choose E.\n"
    "- If the caption states something that matches one of A-D, choose that option even if you think it is odd.\n"
    "- Numbers and times match when they are the same up to rounding (for example 9.04-9.75 s and 9.0-9.8 s).\n"
    "- An age given as a decade or a range maps to the option that contains it.\n"
)

ECTR_RULES = (
    "find when events happen according to the caption.\n"
    "For each event below, return the time interval that the caption explicitly gives for that event.\n"
    "Rules:\n"
    "- Use only times the caption ties to that specific event. Do not borrow the time of a different event.\n"
    "- An event described by a property (for example \"the longest pause\" or \"the phrase with the highest pitch\") "
    "counts only if the caption lets you identify it: it names it, or it lists the values so the one meant is clear.\n"
    "- If the caption gives a start and an end, return {\"start\": s, \"end\": e} in seconds.\n"
    "- If the caption gives a single time point, return it as both start and end.\n"
    "- If the caption does not mention the event, or gives no usable time for it, return null.\n"
)

ESR_BATCH_RETURN = "Return a JSON object with one key per question id and the chosen letter as value."

# "evidence" style, for smaller examiners: each answer must be backed by words copied from the caption. Writing the
# quote first makes the model look the fact up before it commits to a letter (a short, checkable chain of thought).
EVIDENCE_ESR_RULES = (
    "- For each question, first copy into \"quote\" the few words of the caption that decide it (at most 15 words, "
    "copied exactly). If no words of the caption decide it, the quote is \"\" and the answer must be E.\n"
    "- Then compare the quote with the options. The answer is the option the quote states, not the option that "
    "sounds most likely for an audio clip.\n"
)
EVIDENCE_ESR_RETURN = ("Return a JSON object with one key per question id; each value is "
                       "{\"quote\": \"<words copied from the caption, or empty>\", \"answer\": \"<letter>\"}.")
EVIDENCE_ECTR_RULES = (
    "- For each event, first copy into \"quote\" the words of the caption that give its time (at most 25 words, "
    "copied exactly), or \"\" if there are none. If the quote is empty, \"time\" must be null.\n"
    "- The quote must name or clearly identify this event, not a different one.\n"
)
EVIDENCE_ECTR_RETURN = ("Return a JSON object with one key per event id; each value is "
                        "{\"quote\": \"<words copied from the caption, or empty>\", \"time\": "
                        "{\"start\": s, \"end\": e} or null}.")
ESR_SINGLE_RETURN = "Return a JSON object: {\"answer\": \"<letter>\"}."
ECTR_RETURN = "Return a JSON object with one key per event id."
MERGED_RETURN = ("Return a JSON object with two keys: \"answers\" (one key per question id, the chosen letter as "
                 "value) and \"times\" (one key per event id, the interval or null as value).")


def format_question(q: dict) -> str:
    opts = "\n".join(f"  {k}. {q['options'][k]}" for k in "ABCDE")
    return f"[{q['qid']}] {q['passage']}\n{opts}"


def format_events(anchors: list[dict]) -> str:
    return "\n".join(f"[{a['aid']}] {a['event']}" for a in anchors)


def _messages(task: str, caption: str, layout: str) -> list[dict]:
    """`task` is rules + items + return line. caption_first puts the caption before it, the others after it."""
    block = CAPTION_BLOCK.format(caption=caption)
    if layout == "caption_first":
        user = block + "\n\n" + task
    else:
        user = "The CAPTION is given at the end, after the task.\n\n" + task + "\n\n" + block
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def esr_batch_messages(caption: str, questions: list[dict], layout: str = "caption_first",
                       style: str = "plain") -> list[dict]:
    body = "\n\n".join(format_question(q) for q in questions)
    if style == "evidence":
        return _messages("TASK: " + ESR_RULES + EVIDENCE_ESR_RULES + "\nQUESTIONS:\n" + body + "\n\n"
                         + EVIDENCE_ESR_RETURN, caption, layout)
    return _messages("TASK: " + ESR_RULES + "\nQUESTIONS:\n" + body + "\n\n" + ESR_BATCH_RETURN, caption, layout)


def esr_single_messages(caption: str, question: dict, layout: str = "caption_first") -> list[dict]:
    return _messages("TASK: " + ESR_RULES + "\nQUESTION:\n" + format_question(question) + "\n\n" + ESR_SINGLE_RETURN,
                     caption, layout)


def ectr_messages(caption: str, anchors: list[dict], layout: str = "caption_first", style: str = "plain") -> list[dict]:
    if style == "evidence":
        return _messages("TASK: " + ECTR_RULES + EVIDENCE_ECTR_RULES + "\nEVENTS:\n" + format_events(anchors) + "\n\n"
                         + EVIDENCE_ECTR_RETURN, caption, layout)
    return _messages("TASK: " + ECTR_RULES + "\nEVENTS:\n" + format_events(anchors) + "\n\n" + ECTR_RETURN,
                     caption, layout)


def merged_messages(caption: str, questions: list[dict], anchors: list[dict]) -> list[dict]:
    body = "\n\n".join(format_question(q) for q in questions)
    task = ("There are two tasks.\n\n"
            "TASK 1: " + ESR_RULES + "\nQUESTIONS:\n" + body + "\n\n"
            "TASK 2: " + ECTR_RULES + "\nEVENTS:\n" + format_events(anchors) + "\n\n" + MERGED_RETURN)
    return _messages(task, caption, "merged")


# ---- JSON schemas for structured output ---------------------------------------------------------------------------
_LETTER = {"type": "string", "enum": ["A", "B", "C", "D", "E"]}


def esr_batch_schema(questions: list[dict], style: str = "plain") -> dict:
    ids = [q["qid"] for q in questions]
    item = _LETTER
    if style == "evidence":
        item = {"type": "object", "properties": {"quote": {"type": "string", "maxLength": 120}, "answer": _LETTER},
                "required": ["quote", "answer"], "additionalProperties": False}
    return {"type": "object", "properties": {i: item for i in ids}, "required": ids, "additionalProperties": False}


ESR_SINGLE_SCHEMA = {"type": "object", "properties": {"answer": _LETTER}, "required": ["answer"],
                     "additionalProperties": False}

_INTERVAL = {"anyOf": [
    {"type": "null"},
    {"type": "object", "properties": {"start": {"type": "number"}, "end": {"type": "number"}},
     "required": ["start", "end"], "additionalProperties": False},
]}


def ectr_schema(anchors: list[dict], style: str = "plain") -> dict:
    ids = [a["aid"] for a in anchors]
    item = _INTERVAL
    if style == "evidence":
        item = {"type": "object", "properties": {"quote": {"type": "string", "maxLength": 160}, "time": _INTERVAL},
                "required": ["quote", "time"], "additionalProperties": False}
    return {"type": "object", "properties": {i: item for i in ids}, "required": ids,
            "additionalProperties": False}


def merged_schema(questions: list[dict], anchors: list[dict]) -> dict:
    return {"type": "object", "properties": {"answers": esr_batch_schema(questions), "times": ectr_schema(anchors)},
            "required": ["answers", "times"], "additionalProperties": False}


# ---- API examiners: fewer, larger calls -----------------------------------------------------------------------------
# Extra ESR rules for API examiners that over-use E (measured on qwen/qwen3.7-flash: 21% E on rollouts vs 8% for the
# local 30B, 6.7% E even on the golden captions the bank was written from)
API_ESR_RULES = (
    "- A value matches when the caption gives a value for that same item (that phrase, that pause, the whole "
    "voice...) and the option is the nearest one to it, for example \"near 146 Hz\" -> \"about 146 Hz\".\n"
    "- Absence: if the caption describes the sounds of the clip and mentions none of the listed sounds, choose "
    "the option saying there are no other sounds (or none). If the caption does not talk about other sounds at "
    "all, choose E.\n"
)


def merged_caption_first_messages(caption: str, questions: list[dict], anchors: list[dict],
                                  extra_rules: bool = False) -> list[dict]:
    """One call per caption: the caption first (as the local 30B needs), then both tasks; schema `merged_schema`."""
    body = "\n\n".join(format_question(q) for q in questions)
    user = (CAPTION_BLOCK.format(caption=caption) + "\n\nThere are two tasks about this CAPTION.\n\n"
            "TASK 1: " + ESR_RULES + (API_ESR_RULES if extra_rules else "") + "\nQUESTIONS:\n" + body + "\n\n"
            "TASK 2: " + ECTR_RULES + "\nEVENTS:\n" + format_events(anchors) + "\n\n" + MERGED_RETURN)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


GROUP_SYSTEM = (
    "You are a strict examiner. You are given several CAPTIONS, each written independently about the same audio clip, "
    "and tasks about them. Judge every caption on its own: the only evidence for a caption is that caption's own "
    "text. Never use another caption, the audio (you cannot hear it), outside knowledge or guesses. "
    "Answer with JSON only, exactly in the requested format."
)


def group_messages(captions: list[str], questions: list[dict], anchors: list[dict]) -> list[dict]:
    """One call per clip: all its captions (C1..CN) and the clip's questions and events once."""
    blocks = "\n\n".join(f"CAPTION C{i + 1}:\n<<<\n{c}\n>>>" for i, c in enumerate(captions))
    body = "\n\n".join(format_question(q) for q in questions)
    ids = ", ".join(f"C{i + 1}" for i in range(len(captions)))
    user = (blocks + f"\n\nFor EACH caption separately ({ids}) do two tasks, using only that caption.\n\n"
            "TASK 1: " + ESR_RULES + "\nQUESTIONS:\n" + body + "\n\n"
            "TASK 2: " + ECTR_RULES + "\nEVENTS:\n" + format_events(anchors) + "\n\n"
            f"Return a JSON object with one key per caption id ({ids}). Each value is an object with two keys: "
            "\"answers\" (one key per question id, the chosen letter as value) and \"times\" (one key per event id, "
            "the interval or null as value).")
    return [{"role": "system", "content": GROUP_SYSTEM}, {"role": "user", "content": user}]


def group_schema(n: int, questions: list[dict], anchors: list[dict]) -> dict:
    one = merged_schema(questions, anchors)
    ids = [f"C{i + 1}" for i in range(n)]
    return {"type": "object", "properties": {i: one for i in ids}, "required": ids, "additionalProperties": False}
