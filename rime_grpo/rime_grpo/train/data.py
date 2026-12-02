"""Training data for GRPO: the clip pool of a sample list, the selection for a run, and audio extraction.

Selection rule: a clip of the sample list is used if it has an entry in the question bank; a clip without one is
skipped (it cannot be scored). Round-1 dev clips are left out as well (they are the before/after evaluation set).
Clips that have questions but no anchors are used: their ECTR term is 0 for every rollout.

  qa bank    qa_anchors.zip -> data/qa_full/qa_anchors.sqlite   table samples(clip_id, data JSON)
             data = {questions: [{qid, item_type, question, options A-E, answer}], anchors: [{event, start, end}]}
  pool       data/pools/<sample>/pool.jsonl      one row per usable clip, with prompt, questions, anchors
             data/pools/<sample>/skipped.tsv     clip_id, reason        data/pools/<sample>/report.json
  audio      data/audio/<clip_id>.flac           16 kHz mono; all 22,028 clips (sample_20k + round-1 dev) are
                                                 extracted (scripts/extract_all_audio.py) and the parquets removed
"""
from __future__ import annotations

import json
import random
import sqlite3
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QA_DIR = ROOT / "data" / "qa_full"
POOLS = ROOT / "data" / "pools"
AUDIO = ROOT / "data" / "audio"
SAMPLE_FILES = {"10k": "sample_10k.txt", "20k": "sample_20k.txt"}


def _ro(path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def ensure_qa_db(qa_zip: str) -> Path:
    """Unzip the question bank once. The archive is data: only its .sqlite member is extracted, under a fixed name."""
    zpath = ROOT / qa_zip
    out = QA_DIR / "qa_anchors.sqlite"
    if out.is_file() and out.stat().st_mtime >= zpath.stat().st_mtime:
        return out
    QA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        members = [m for m in z.infolist() if m.filename.endswith(".sqlite") and not m.is_dir()]
        if len(members) != 1:
            raise RuntimeError(f"{qa_zip}: expected one .sqlite file, found {[m.filename for m in members]}")
        tmp = out.with_suffix(".tmp")
        with z.open(members[0]) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
        tmp.replace(out)
    return out


def convert_qa(clip_id: str, data: dict, duration_s: float | None) -> tuple[list[dict], dict]:
    """Bank row -> (questions, anchors record) in the format of rime_grpo.rewards / examiner."""
    qs = [{"qid": q["qid"], "item_type": q.get("item_type", ""), "passage": q["question"], "options": q["options"],
           "answer": q["answer"]} for q in data.get("questions", [])]
    an = [{"aid": f"a{i + 1}", "event": x["event"], "start": x["start"], "end": x["end"],
           "kind": "point" if abs(x["end"] - x["start"]) < 1e-9 else "interval"}
          for i, x in enumerate(data.get("anchors", []))]
    return qs, {"clip_id": clip_id, "duration_s": duration_s, "point_half_width_s": 0.25, "anchors": an}


def dev_clip_ids() -> set[str]:
    p = ROOT / "results" / "round1" / "zs_data" / "prompts.jsonl"
    return {json.loads(line)["clip_id"] for line in open(p, encoding="utf-8")} if p.is_file() else set()


def build_pool(sample: str, qa_zip: str, exclude_dev: bool = True, force: bool = False) -> dict:
    """Build (or reuse) data/pools/<sample>/. Returns the report dict."""
    out = POOLS / sample
    report_path = out / "report.json"
    qa_db = ensure_qa_db(qa_zip)
    stamp = {"qa_mtime": qa_db.stat().st_mtime, "list_mtime": (ROOT / SAMPLE_FILES[sample]).stat().st_mtime,
             "exclude_dev": exclude_dev}
    if not force and report_path.is_file() and (out / "pool.jsonl").is_file():
        rep = json.load(open(report_path))
        if rep.get("stamp") == stamp:
            return rep
    from ..data import prompts as R1P            # imports the round-1 prompt code (results/round1/zs_code)

    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    ids = (ROOT / SAMPLE_FILES[sample]).read_text().split()
    dev = dev_clip_ids() if exclude_dev else set()
    qa, feat, pipe = _ro(qa_db), _ro(ROOT / "dataset" / "features.sqlite"), _ro(ROOT / "dataset" / "pipeline.sqlite")
    reasons, n_no_anchor, used = Counter(), 0, 0
    with open(out / "pool.jsonl", "w", encoding="utf-8") as fp, open(out / "skipped.tsv", "w") as fs:
        for cid in dict.fromkeys(ids):
            row = qa.execute("select data from samples where clip_id=?", (cid,)).fetchone()
            reason = None
            if row is None:
                st = pipe.execute("select status from status where clip_id=?", (cid,)).fetchone()
                reason = f"no_qa (pipeline status: {st[0] if st else 'absent'})"
            elif cid in dev:
                reason = "round1_dev_clip"
            else:
                f = feat.execute("select c.language, c.source, c.duration_s, m.measure_json from clips c "
                                 "join measurements m using (clip_id) where c.clip_id=?", (cid,)).fetchone()
                if f is None:
                    reason = "no_features"
                else:
                    qs, an = convert_qa(cid, json.loads(row[0]), f[2])
                    if not qs:
                        reason = "no_qa (empty question list)"
            if reason:
                reasons[reason] += 1
                fs.write(f"{cid}\t{reason}\n")
                continue
            n_no_anchor += not an["anchors"]
            used += 1
            fp.write(json.dumps({"clip_id": cid, "language": f[0], "source": f[1], "duration_s": f[2],
                                 "prompt_user": R1P.user_prompt(cid, f[0], f[3]), "questions": qs,
                                 "anchors": an, "wav": str((AUDIO / f"{cid}.flac").relative_to(ROOT))},
                                ensure_ascii=False) + "\n")
    rep = {"sample": sample, "ids_in_list": len(ids), "used": used, "used_without_anchors": n_no_anchor,
           "skipped": dict(reasons), "seconds": round(time.perf_counter() - t0, 1), "stamp": stamp}
    json.dump(rep, open(report_path, "w"), indent=1)
    return rep


def load_pool(sample: str) -> list[dict]:
    with open(POOLS / sample / "pool.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def select(cfg: dict) -> tuple[list[dict], list[dict], dict]:
    """(train clips, eval clips, report). Deterministic for a given seed.

    Eval clips are never trained on: for sample 10k they come from sample_20k's pool outside sample_10k, so the 10k
    pool stays whole; for 20k they are taken out of its own pool."""
    d, seed = cfg["data"], cfg["seed"]
    rep = build_pool(d["sample"], d["qa_zip"], d["exclude_round1_dev"])
    pool = load_pool(d["sample"])
    if d["require_anchors"]:
        pool = [c for c in pool if c["anchors"]["anchors"]]
    n_eval = cfg["eval"]["clips"] if (cfg["eval"]["every"] or cfg["eval"]["at_start"]) else 0
    eval_clips: list[dict] = []
    rng = random.Random(seed)
    if n_eval:
        if d["sample"] == "10k":
            build_pool("20k", d["qa_zip"], d["exclude_round1_dev"])
            mine = {c["clip_id"] for c in pool}
            outside = [c for c in load_pool("20k") if c["clip_id"] not in mine]
            eval_clips = random.Random(seed + 1).sample(outside, min(n_eval, len(outside)))
        else:
            idx = set(random.Random(seed + 1).sample(range(len(pool)), min(n_eval, len(pool))))
            eval_clips = [c for i, c in enumerate(pool) if i in idx]
            pool = [c for i, c in enumerate(pool) if i not in idx]
    rng.shuffle(pool)
    train = pool[:d["limit"]] if d["limit"] else pool
    rep = dict(rep, selected_for_training=len(train), eval_clips=len(eval_clips),
               selected_without_anchors=sum(not c["anchors"]["anchors"] for c in train))
    return train, eval_clips, rep


def _extract_file(args) -> int:
    rel, items, out_dir, sr = args
    import pyarrow.parquet as pq
    import soundfile as sf

    from ..data.clips import DATASET, decode
    col = pq.read_table(DATASET / rel, columns=["audio_flac"]).column("audio_flac")
    n = 0
    for cid, row in items:
        dst = Path(out_dir) / f"{cid}.flac"
        if not dst.exists():
            tmp = dst.with_suffix(".tmp.flac")
            sf.write(tmp, decode(col[row].as_py(), sr), sr, subtype="PCM_16")
            tmp.replace(dst)
        n += 1
    return n


def extract_audio(clip_ids: list[str], workers: int = 8, sr: int = 16000) -> dict:
    """Write data/audio/<clip>.flac for the clips that are not there yet, one worker per parquet file."""
    from ..data.clips import load_index
    AUDIO.mkdir(parents=True, exist_ok=True)
    missing = [c for c in clip_ids if not (AUDIO / f"{c}.flac").exists()]
    t0 = time.perf_counter()
    if missing:
        from ..data.clips import DATASET
        index = load_index()
        by_file: dict[str, list] = {}
        for c in missing:
            rel, row = index[c]
            by_file.setdefault(rel, []).append((c, row))
        gone = [rel for rel in by_file if not (DATASET / rel).is_file()]
        if gone:
            raise RuntimeError(f"audio for {len(missing)} clip(s) is not in {AUDIO.relative_to(ROOT)} (e.g. {missing[0]}) "
                               f"and {len(gone)} of their parquet files were removed (the 22,028 clips of sample_20k "
                               f"+ round-1 dev were extracted, then the parquets deleted): restore dataset/part1-4 "
                               f"from the backup, then rerun")
        jobs = [(rel, items, str(AUDIO), sr) for rel, items in sorted(by_file.items())]
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            list(ex.map(_extract_file, jobs))
    return {"clips": len(clip_ids), "extracted_now": len(missing), "seconds": round(time.perf_counter() - t0, 1)}


def write_jsonl(rows: list[dict], path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
