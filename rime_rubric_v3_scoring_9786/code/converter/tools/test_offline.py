"""Offline tests of this folder on its own (no API, no original project needed):

    python benchmarking_converter/tools/test_offline.py

  - the prompt hash is the frozen one, the pydantic schema accepts / rejects what it should
  - parse(): null keys dropped, a missing final "}" closed, garbage rejected
  - one fixture per post-processor rule (copied from converter_api/checks/test_postprocess.py)
  - prediction files: JSONL / JSON / CSV, duplicate ids, several captioners, --captioner, empty descriptions, the
    300-word cut, a changed description, export (unfinished clips are never written as "no claims")
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from converter import FROZEN  # noqa: E402
from converter.parse import parse  # noqa: E402
from converter.postprocess import postprocess  # noqa: E402
from converter.prompt import Prompts  # noqa: E402
from converter.schema import GROUPS, SCHEMA_VERSION, json_schema  # noqa: E402
from pipeline.state import Db, cut_words, read_predictions  # noqa: E402


def raises(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"no ValueError ({text})")


def test_converter():
    p = Prompts("v7")
    assert p.pv == FROZEN["prompt_version"], p.pv
    assert SCHEMA_VERSION == FROZEN["schema_version"] and len(GROUPS) == 5
    m = p.messages("B_voice", "  A calm voice.\n", False)
    assert m[1]["content"] == "Description:\nA calm voice." and m[0]["content"] == p.system["B_voice"]
    for g in GROUPS:
        assert json_schema(g)["required"] == ["schema_version", "claims"]
    good = '{"schema_version": "3.2", "claims": [{"evidence": "a calm voice", "atom": "emphasis", "polarity": "absent", "number": null}]}'
    claims, bad, err = parse(good, "B_voice")
    assert err is None and claims == [{"atom": "emphasis", "polarity": "absent", "evidence": "a calm voice"}], (claims, bad, err)
    claims, bad, err = parse(good[:-1], "B_voice")                                      # missing final "}"
    assert err is None and len(claims) == 1
    claims, bad, err = parse('{"claims": [{"evidence": "x", "atom": "median_f0"}]}', "B_voice")  # wrong group
    assert not claims and "belongs to" in bad[0]["why"]
    assert parse("no json here", "B_voice")[2].startswith("json:")


def test_postprocess():
    desc = ("Pace averages 4.8 syllables a second, dipping to 3.1 at 4.7–6.3 s and recovering to 4.7 syllables a second. "
            "Pauses at 0.6–0.8 s. Narrowband telephone-like channel. Read sentence, Hindi. Median pitch about 172 Hz, narrow range of about 1.4 semitones. Wideband channel, "
            "no band limit; in a small room. Pitch contour is level throughout. Abrupt onset at 0.1–3.4 s. "
            "The first phrase is highest (about 256 Hz). A neutral, informative attitude. Nothing else happens.")

    def g(group, **c):
        return dict(c, _group=group)

    claims = [
        g("A1_prosody", atom="median_f0", number=172.0, evidence="Median pitch about 172 Hz"),
        g("C_sounds", atom="room", value="small", evidence="set in a small room"),
        g("A1_prosody", atom="loudness", value="stable", evidence="Loudness is generally stable"),
        g("A1_prosody", atom="phrase_pitch", value="other", number=172.0, note="not a phrase", evidence="Median pitch about 172 Hz"),
        g("A2_speaker_channel", atom="bandwidth", value="other", note="pitch range, not channel bandwidth",
          evidence="narrow range of about 1.4 semitones"),
        g("A2_speaker_channel", atom="reverb", value="none", evidence="Nothing else happens"),
        g("C_sounds", atom="event", value="any", polarity="absent", evidence="Nothing else happens"),
        g("A2_speaker_channel", atom="bandwidth", value="wideband", evidence="Wideband channel, no band limit"),
        g("C_sounds", atom="artifact", value="other", evidence="Wideband channel, no band limit"),
        g("D_intent", atom="change", value="pitch", polarity="absent", evidence="Pitch contour is level throughout"),
        g("A1_prosody", atom="median_f0", number=172.0, evidence="Median pitch about 172 Hz"),
        g("A1_prosody", atom="phrase_pitch", value="highest", number=256.0, evidence="The first phrase is highest (about 256 Hz)"),
        g("A1_prosody", atom="phrase_pitch", value="other", number=256.0, evidence="highest (about 256 Hz)"),
        g("A1_prosody", atom="onset", value="abrupt", start=0.1, end=3.4, evidence="Abrupt onset at 0.1–3.4 s"),
        g("B_voice", atom="timbre", value="neutral", note="attitude, not a timbre value", evidence="A neutral, informative attitude"),
        g("A1_prosody", atom="speaking_rate", value="average", number=4.8, evidence="Pace averages 4.8 syllables a second"),
        g("A1_prosody", atom="speaking_rate", value="fast", number=4.7, start=6.3, end=6.3, evidence="recovering to 4.7 syllables a second"),
        g("A1_prosody", atom="breath_group", start=0.0, end=0.6, evidence="0.6–0.8 s"),
        g("C_sounds", atom="artifact", value="codec", evidence="Narrowband telephone-like channel"),
        g("D_intent", atom="change", value="rate", note="x " * 120, evidence="dipping to 3.1 at 4.7–6.3 s"),
    ]
    kept, log = postprocess(claims, desc)
    rules = sorted(r["rule"] for r in log)
    want = sorted(["R1 repair", "R2 refuted", "R2 refuted", "R3 nothing-else", "R4 cross-group", "R5 change-absent",
                   "R6 duplicate", "R6 duplicate", "R7 onset-point", "R1 verbatim", "R8 no-cue", "R9 span",
                   "R10 pace", "R11 note"])
    assert rules == want, (rules, want)
    assert len(kept) == 10, kept
    assert [c for c in kept if c["atom"] == "room"][0]["evidence"] == "in a small room"


def write(path, lines):
    with open(path, "w", encoding="utf-8") as fh:
        for x in lines:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")


def test_inputs(tmp):
    long = " ".join(f"w{i}" for i in range(350))
    assert cut_words("  keep   my\nspacing ", 300) == ("  keep   my\nspacing ", 3, False)    # untouched within the limit
    assert cut_words(long, 300)[0] == " ".join(f"w{i}" for i in range(300)) and cut_words(long, 0)[2] is False

    p = os.path.join(tmp, "a.jsonl")
    write(p, [{"clip_id": "c1", "model": "capA", "description": "A calm voice."},
              {"clip_id": "c2", "model": "capA", "description": ""},
              {"clip_id": "c3", "model": "capA", "caption": long}])
    rows = read_predictions(p)
    assert [r["description"][:5] for r in rows] == ["A cal", "", "w0 w1"] and rows[0]["captioner"] == "capA"

    write(p, [{"clip_id": "c1", "description": "x"}, {"clip_id": "c1", "description": "y"}])
    raises(lambda: read_predictions(p), "more than once")
    write(p, [{"clip_id": "c1", "model": "A", "description": "x"}, {"clip_id": "c1", "model": "B", "description": "y"}])
    raises(lambda: read_predictions(p), "several captioners")
    assert [r["description"] for r in read_predictions(p, captioner="B")] == ["y"]
    raises(lambda: read_predictions(p, captioner="Z"), "no lines with model")
    write(p, [{"clip_id": "c1", "words": "x"}])
    raises(lambda: read_predictions(p), "no description field")
    assert read_predictions(p, desc_field="words")[0]["description"] == "x"

    pj = os.path.join(tmp, "b.json")
    json.dump([{"id": "k1", "description": "Hello there friend."}], open(pj, "w", encoding="utf-8"))
    assert read_predictions(pj)[0]["clip_id"] == "k1"
    pc = os.path.join(tmp, "c.csv")
    open(pc, "w", encoding="utf-8").write("clip_id,description\nz1,\"A, quoted\"\n")
    assert read_predictions(pc)[0]["description"] == "A, quoted"

    # seeding, the cut, a changed description, export
    write(p, [{"clip_id": "c1", "model": "capA", "description": "A calm voice."},
              {"clip_id": "c2", "model": "capA", "description": "   "},
              {"clip_id": "c3", "model": "capA", "description": long}])
    db = Db(os.path.join(tmp, "a.sqlite"), FROZEN["prompt_version"], FROZEN["api_schema"], GROUPS, FROZEN["model"])
    s = db.seed(p, None, 300)
    assert (s["new"], s["ready"], s["skipped"], s["truncated"]) == (3, 2, 1, 1), s
    r3 = db.rows(["c3"])[0]
    assert len(r3["description"].split()) == 300 and r3["truncated"] == 1 and r3["desc_words"] == 350
    assert db.seed(p, None, 300)["new"] == 0                                           # rerun: nothing new
    write(p, [{"clip_id": "c1", "model": "capA", "description": "A tense voice."}])
    raises(lambda: db.seed(p, None, 300), "another description")
    s = db.seed(p, None, 300, redo_changed=True)
    assert s["changed"] == 1 and db.rows(["c1"])[0]["description"] == "A tense voice." and s["not_in_file"] == 2
    db.finish_clip("c1", {"schema_version": "3.2", "clip_id": "c1", "claims": [{"atom": "voice_quality", "value": "tense",
                   "evidence": "A tense voice"}]}, 1, 0, [], None, FROZEN["postprocess"])
    db.mark("c3", "failed_retryable", "A1_prosody: rate")
    out = os.path.join(tmp, "a.claims.jsonl")
    res = db.export_jsonl(out)
    lines = [json.loads(x) for x in open(out, encoding="utf-8")]
    assert res == {"written": 2, "not_converted": 1}, res                                # c3 (failed) is left out
    assert [(x["clip_id"], x["status"], x["n_claims"]) for x in lines] == [("c1", "done", 1), ("c2", "skipped", 0)], lines
    assert lines[0]["model"] == "capA" and lines[0]["converter"]["model"] == FROZEN["model"]
    db.close()


if __name__ == "__main__":
    test_converter()
    test_postprocess()
    with tempfile.TemporaryDirectory() as t:
        test_inputs(t)
    print("ALL PASSED")
