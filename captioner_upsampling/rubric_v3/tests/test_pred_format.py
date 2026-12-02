"""Prediction formats, schema validation, cleaned-claim defaults, old-format shim."""
import json
import tempfile
from pathlib import Path

from scoring import claims as CL
from scoring import pred_format as PF
from tests._harness import run


def test_clean_omits_defaults_and_full_restores():
    c = {"evidence": "x", "atom": "event", "value": "laugh", "number": None, "start": 1.0, "end": 2.0,
         "polarity": "present", "level": None, "hedged": False, "count": None, "note": None}
    cl = CL.clean(c)
    assert "polarity" not in cl and "hedged" not in cl and "number" not in cl
    f = CL.full(cl)
    assert f["polarity"] == "present" and f["hedged"] is False and f["level"] is None


def test_validation_rules():
    ok = {"atom": "median_f0", "number": 180.0, "evidence": "about 180 Hz"}
    assert CL.check_claim(ok) is None
    assert "unknown atom" in CL.check_claim({"atom": "pitchiness", "evidence": "x"})
    assert "unknown value" in CL.check_claim({"atom": "noise", "value": "loud", "evidence": "x"})
    assert "extra keys" in CL.check_claim({"atom": "gender", "value": "male", "evidence": "x", "foo": 1})
    assert "number not allowed" in CL.check_claim({"atom": "gender", "value": "male", "number": 1.0, "evidence": "x"})
    assert "evidence" in CL.check_claim({"atom": "gender", "value": "male", "evidence": ""})
    assert "value required" in CL.check_claim({"atom": "gender", "evidence": "x"})
    assert CL.check_claim({"atom": "gender", "value": "other", "note": "child", "evidence": "x"}) is None
    assert "unmapped" in CL.check_claim({"atom": "unmapped", "value": "laugh", "evidence": "x"})
    assert "count" in CL.check_claim({"atom": "breath_group", "count": 0, "evidence": "x"})
    assert "group" in CL.check_claim({"atom": "gender", "value": "male", "evidence": "x"}, group="C_sounds")


def test_validate_claims_claim_by_claim():
    obj = {"schema_version": "3.2", "claims": [
        {"atom": "event", "value": "laugh", "evidence": "laughs"},
        {"atom": "event", "value": "giggle", "evidence": "giggles"},
        {"atom": "unmapped", "value": "other", "note": "x", "evidence": "y"}]}
    good, bad, err = CL.validate_claims(obj, "C_sounds")
    assert err is None and len(good) == 2 and len(bad) == 1
    _, _, err = CL.validate_claims({"claims": "nope"}, "C_sounds")
    assert err


def test_json_schema_key_order():
    s = CL.json_schema("C_sounds")
    req = s["properties"]["claims"]["items"]["required"]
    assert req[:2] == ["evidence", "atom"]


def _write(lines):
    d = Path(tempfile.mkdtemp())
    with open(d / "p.jsonl", "w", encoding="utf-8") as f:
        for l in lines:
            f.write(json.dumps(l) + "\n")
    return d


def test_load_v3_old_and_failed():
    d = _write([
        {"model": "a", "clip_id": "c1", "claims": [{"atom": "gender", "value": "male", "evidence": "a man"},
                                                    {"atom": "gender", "value": "boy", "evidence": "a boy"}]},
        {"model": "b", "clip_id": "c1", "predictions": [{"item_type": "Source", "atomics": [{"label": "creaky"},
                                                                                            {"label": "zzz"}]}]},
        {"model": "c", "clip_id": "c1", "status": "oom"},
        {"model": "d", "clip_id": "c1", "description": "plain text only"}])
    preds, dropped = PF.load_dir(d)
    assert len(preds["a"]["c1"]["claims"]) == 1 and preds["a"]["c1"]["invalid"] == 1
    assert preds["b"]["c1"]["format"] == "old" and preds["b"]["c1"]["claims"][0]["value"] == "creaky"
    assert any(x.get("label") == "zzz" for x in dropped)
    assert PF.model_failed(preds["c"]) and not PF.model_failed(preds["a"])
    assert preds["d"]["c1"]["claims"] is None


if __name__ == "__main__":
    run(globals())
