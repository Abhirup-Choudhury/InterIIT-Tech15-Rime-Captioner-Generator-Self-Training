import json

from metrics import tags
from relevance.claims import flatten
from tests.conftest import ROWS


def test_tags_from_row_fixture():
    assert tags.tags_from_row(ROWS[3])["channel"] == "narrowband"
    assert tags.tags_from_row(ROWS[5])["background"] == "hum"
    t = tags.tags_from_row(ROWS[0])
    assert set(t) == set(tags.FAMILIES)
    assert t["lang"] == "hindi" and t["gender"] == "female" and t["clipped"] == "no"


def test_tags_from_row_missing_metadata():
    t = tags.tags_from_row({"language": "tamil", "gender": "Prefer not to say", "age_group": None, "scenario": None,
                            "channel": None, "background": None, "room": None, "clipped": 0})
    assert t == {"lang": "tamil", "gender": "other", "age": "unknown", "scenario": "unknown", "channel": "unknown",
                 "background": "unknown", "room": "unmeasured", "clipped": "no"}


def test_tags_from_claims_row1():
    t = tags.tags_from_claims(flatten(json.loads(ROWS[0]["claims_json"])), "hindi")
    assert t == {"lang": "hindi", "gender": "female", "age": "60+", "scenario": "spontaneous", "channel": "wideband",
                 "background": "mixed", "room": "short tail", "clipped": "no"}


def test_tags_from_claims_row4_and_row6():
    assert tags.tags_from_claims(flatten(json.loads(ROWS[3]["claims_json"])), "hindi")["channel"] == "narrowband"
    assert tags.tags_from_claims(flatten(json.loads(ROWS[5]["claims_json"])), "hindi")["background"] == "hum"


def test_age_bucket_edges():
    assert [tags.age_bucket(v) for v in ("17", "18", "29", "30", "45", "59", "60", "85", "50-70", None, "old")] == \
        ["unknown", "18-30", "18-30", "30-45", "45-60", "45-60", "60+", "60+", "60+", "unknown", "unknown"]
