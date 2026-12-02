"""Canonical clip format read by the truth builder.

The team's real files (`evaldata/gt.jsonl`, `dsp.jsonl`, dataset `measure_json`,
`segments`, `pauses`, teacher descriptions) must be mapped into this format by an
adapter. `adapt_team_rows()` is the single place to do that mapping (INTEGRATION.md).
Source rows are never edited: adapters only read.

One clip (one JSON line):
{
  "clip_id": "hi_0001", "language": "hi", "duration": 5.8,
  "wav": "wavs/hi_0001.wav",                    # relative to DATA_ROOT, optional
  "transcript": "native-script transcript",     # optional, used by the transcript check
  "metadata": {"gender": "female", "age_range": [30, 35], "scenario": "read"},
  "measurements": {                              # A stored (Praat) | B team 2nd pass | C our pass
    "A": {"median_f0": 210.0, "pitch_range": 5.0, "speaking_rate": 4.5,
          "bandwidth_khz": 7.8, "noise_db": 45.0, "reverb_ms": 40.0, "loudness_range_db": 2.0,
          "pauses": [{"start": 2.7, "end": 3.05}],
          "breath_groups": [{"start": 0.0, "end": 2.7}, {"start": 3.05, "end": 5.8}],
          "phrases": [{"start": 0.0, "end": 2.7, "f0_max": 260, "f0_min": 180,
                       "final_move_st": -2.0, "rate": 4.6, "level_db": -20.0}],
          "onsets": [{"time": 0.0, "type": "soft"}],
          "speech_segments": [[0.0, 2.7], [3.05, 5.8]]},
    "B": {...}, "C": {...}
  },
  "teacher": {"description": "free text", "runs": [[claim, ...], ...], "second_model": [claim, ...] | null}
}
Every key except clip_id/duration is optional; missing data simply produces no items.
"""
import json

from configs import paths

REQUIRED = ("clip_id", "duration")


def load_clips(path=None):
    path = path or paths.CLIPS_FILE
    clips = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for k in REQUIRED:
                if k not in row:
                    raise ValueError(f"{path}:{n} missing {k}")
            clips.append(row)
    ids = [c["clip_id"] for c in clips]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate clip_id in clips file")
    return sorted(clips, key=lambda c: c["clip_id"])


def wav_path(clip):
    w = clip.get("wav")
    if not w:
        return None
    p = paths.DATA_ROOT / w
    return p if p.exists() else None


def _bandwidth_khz(label):
    """Stored channel label (94k training_clips.channel) -> kHz for the bandwidth fact, or None."""
    import re
    from configs import rubric_config as RC
    cfg = RC.RIME22K_ADAPTER
    if not label:
        return None
    low = label.strip().lower()
    if any(low.startswith(p) for p in cfg["skip_label_prefixes"]):
        return None
    if any(low.startswith(p) for p in cfg["cutoff_label_prefixes"]):
        m = re.search(r"near\s+(\d+(?:\.\d+)?)\s*khz", low)
        return float(m.group(1)) if m else None
    if low.startswith("wideband"):
        return cfg["wideband_khz"]
    return None


def adapt_team_rows(manifest_rows, dsp_rows, segment_rows, pause_rows, gt_rows, b_rows=None):
    """rime22k bundle (captioner_targeteddescription/td/build_22k.py) -> canonical clips.

    manifest_rows: manifest.csv rows (clip_id, language, gender, age_group, scenario, duration_s, transcript, audio_path)
    dsp_rows:      dsp.jsonl (94k training_clips DSP columns)            -> measurements A (scalars)
    segment_rows:  segments.jsonl {clip_id, segments:[...]}              -> A phrases, breath groups, onsets
    pause_rows:    pauses.jsonl {clip_id, pauses:[...]}                  -> A pauses
    gt_rows:       gt.jsonl {clip_id, description, claims_json}          -> teacher (one run)
    b_rows:        optional {clip_id: measured dict} from td/measure.py  -> measurements B (pitch, range, noise, pauses)
    Rows are only read. Returns canonical clips for the clip ids of manifest_rows."""
    import json as _json
    from configs import rubric_config as RC
    cfg = RC.RIME22K_ADAPTER
    dsp = {r["clip_id"]: r for r in dsp_rows}
    seg = {r["clip_id"]: r["segments"] for r in segment_rows}
    pau = {r["clip_id"]: r["pauses"] for r in pause_rows}
    gt = {r["clip_id"]: r for r in gt_rows}
    b_rows = b_rows or {}
    clips = []
    for m in manifest_rows:
        cid = m["clip_id"]
        d, g = dsp.get(cid, {}), gt.get(cid)
        A = {"median_f0": d.get("median_pitch_hz"), "pitch_range": d.get("pitch_range_semitones"),
             "speaking_rate": d.get("syllables_per_s"), "noise_db": d.get("noise_floor_below_voice_db"),
             "reverb_ms": d.get("reverb_decay_ms_per_20db"), "bandwidth_khz": _bandwidth_khz(d.get("channel"))}
        if d.get("loudness_change_db") is not None:
            A["loudness_range_db"] = abs(float(d["loudness_change_db"]))
        if cid in pau:
            A["pauses"] = [{"start": p["start_s"], "end": p["end_s"]} for p in pau[cid]]
        if cid in seg:
            ss = seg[cid]
            A["breath_groups"] = [{"start": s["start_s"], "end": s["end_s"]} for s in ss]
            A["phrases"] = [{"start": s["start_s"], "end": s["end_s"],
                             # per-phrase median pitch stands for the phrase's pitch (highest / lowest phrase)
                             "f0_max": s.get("median_pitch_hz"), "f0_min": s.get("median_pitch_hz"),
                             "final_move_st": s.get("final_pitch_move_semitones"),
                             "rate": s.get("syllables_per_s"), "level_db": s.get("level_db_vs_loudest")}
                            for s in ss]
            A["onsets"] = [{"time": s["start_s"], "type": s["onset"]} for s in ss if s.get("onset")]
        A = {k: v for k, v in A.items() if v is not None}
        meas = {"A": A}
        b = b_rows.get(cid)
        if b:
            B = {k: b.get(src) for k, src in cfg["b_keys"].items() if b.get(src) is not None}
            if cfg["b_use_pauses"] and b.get("pauses") is not None:
                B["pauses"] = [{"start": s, "end": e} for s, e in b["pauses"]]
            if B:
                meas["B"] = B
        md = {}
        if m.get("gender"):
            md["gender"] = m["gender"].strip().lower()
        if m.get("age_group"):
            ag = m["age_group"].strip()
            lo, _, hi = ag.replace("+", "-120").partition("-")
            md["age_range"] = [float(lo), float(hi)]
        if m.get("scenario"):
            md["scenario"] = m["scenario"].strip().lower()
        clip = {"clip_id": cid, "language": cfg["language_codes"].get((m.get("language") or "").lower()),
                "duration": float(m["duration_s"]), "wav": m.get("audio_path") or None,
                "transcript": m.get("transcript") or "", "metadata": md, "measurements": meas}
        if g:
            claims = _json.loads(g["claims_json"])["claims"] if g.get("claims_json") else []
            clip["teacher"] = {"description": g.get("description") or "", "runs": [claims], "second_model": None}
        clips.append(clip)
    return clips
