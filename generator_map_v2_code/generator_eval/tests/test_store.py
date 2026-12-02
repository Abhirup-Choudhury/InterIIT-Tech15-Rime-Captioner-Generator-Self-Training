import numpy as np

from core import settings
from metrics.tags import FAMILIES
from scoring import store

DIV = {"pass_rule": "0.8", "k": 3, "n_pass": 2, "count_single": 1, "points_single": 0.67, "points_single_minus1": 0.0,
       "count_complete": 2, "points_complete": 1.33, "points_complete_minus1": 1.0}
ROWS = {
    "inputs": [{"clip_id": "c", "k": 0, "path": "/r/c/0.wav", "wav_sha256": "ab", "native_sr": 24000, "duration_s": 2.5,
                "rejected": None, "warning": None},
               {"clip_id": "c", "k": 1, "path": "/r/c/1.wav", "wav_sha256": "cd", "native_sr": 16000, "duration_s": 2.5,
                "rejected": "sample rate 16000 Hz < 24000 Hz", "warning": None}],
    "checks": [{"clip_id": "c", "k": 0, "check_id": "001.median_f0", "atomic_id": "median_f0", "item_type": "pitch",
                "route": "dsp", "met": True, "target": "median pitch | 187 Hz", "measured": "190.0", "tracker": "praat",
                "note": None, "cached": None},
               {"clip_id": "c", "k": 0, "check_id": "002.voice_quality", "atomic_id": "voice_quality",
                "item_type": "source", "route": "judge", "met": None, "target": "breathy", "measured": None,
                "tracker": None, "note": "cannot tell", "cached": True},
               {"clip_id": "c", "k": 0, "check_id": "fixed.no_artefacts", "atomic_id": "no_artefacts",
                "item_type": "fixed", "route": "fixed", "met": False, "target": None, "measured": "{'clipping': True}",
                "tracker": None, "note": "flag: clipping", "cached": None}],
    "samples": [{"clip_id": "c", "k": 0, "rejected": None, "transcript": "नमस्ते", "reference_norm": "नमस्ते",
                 "transcript_norm": "नमस्ते", "cer": 0.0, "broken": False, "judged": True, "share_pess": 0.5,
                 "share_opt": 1.0, "share_pess_nofixed": 0.5, "share_opt_nofixed": 1.0, "share_est": 0.5,
                 "passes": {"strict": False, "0.8": False}},
                {"clip_id": "c", "k": 1, "rejected": "x", "transcript": None, "reference_norm": None,
                 "transcript_norm": None, "cer": None, "broken": None, "judged": False, "share_pess": None,
                 "share_opt": None, "share_pess_nofixed": None, "share_opt_nofixed": None, "share_est": None,
                 "passes": None}],
    "items": [{"clip_id": "c", "source": "database", "language": "hindi", "text": "नमस्ते", "description": "d",
               "claims_status": "database", "n_samples": 3, "tags": {f: "x" for f in FAMILIES}, "cer_mean": 0.1,
               "diversity": {"strict": {**DIV, "pass_rule": "strict"}, "0.8": DIV}},
              {"clip_id": "t", "source": "jsonl", "language": "tamil", "text": "t", "description": "d",
               "claims_status": "not converted (budget)", "n_samples": 1, "tags": {f: "y" for f in FAMILIES},
               "cer_mean": None, "diversity": None}],
}


def test_tables_round_trip(tmp_path):
    for name, rows in ROWS.items():
        store.write_table(tmp_path, name, rows)
        assert store.read_table(tmp_path, name) == rows, name


def test_features_round_trip(tmp_path):
    rows = [{"clip_id": "c", "k": k, "wav_sha256": f"s{k}", "dsp": np.full(30, k, np.float32),
             "mhubert": np.full(4608, 0.5, np.float16), "ecapa": np.full(192, k, np.float32)} for k in range(2)]
    store.write_features(tmp_path, rows)
    f = store.read_features(tmp_path)
    assert set(f) == {("c", 0), ("c", 1)} and f[("c", 1)]["dsp"][0] == 1 and f[("c", 0)]["mhubert"].dtype == np.float16
    store.write_features(tmp_path, [])
    assert store.read_features(tmp_path) == {}


def test_manifest_has_pins_versions_settings(tmp_path):
    m = store.write_manifest(tmp_path, {"run_id": "r1", "status": "complete"})
    assert store.read_manifest(tmp_path) == m
    assert m["run_id"] == "r1" and m["pins"][f"{settings.ROOT.name}/vendors/describe_clip.py"] == \
        settings.PINS[settings.ROOT / "vendors/describe_clip.py"]
    assert m["libraries"]["numpy"] == np.__version__ and m["libraries"]["pyarrow"]
    assert m["settings"]["TOL"]["f0_rel"] == 0.10 and m["settings"]["ECAPA_THRESHOLD"] == 0.25
    assert m["settings"]["PROFILES"]["dev"]["judged"] == 2 and "git_commit" in m and m["python"]
