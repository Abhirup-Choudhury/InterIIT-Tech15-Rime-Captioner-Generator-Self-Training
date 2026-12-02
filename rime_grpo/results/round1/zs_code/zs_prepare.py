"""Step 1 of the zero-shot run (CPU): pick the clips, compute the DSP from the audio exactly as the golden truth did,
check it against the stored measurements, and build MOSS's prompt with the golden describe prompt.

    python zs_prepare.py --mode audio_only --out zs_data_audio_only ...     # round 0, pass A: audio + prompt only
    python zs_prepare.py --mode audio_only --lid zs_asr/asr.jsonl ...      # pass A, language = MOSS's own answer
    python zs_prepare.py --mode asr --asr zs_asr/asr.jsonl --out zs_data_asr ...   # round 0, pass B: + ASR transcript
    python zs_prepare.py --gt-db training_dataset.sqlite --parquet-root <dir> --out zs_data [--per-lang 5]
                         [--seed 1500] [--clip-ids id1 id2 ...] [--measured fresh|stored] [--mode oracle]

Modes (what MOSS is given; the prompt template is always the golden one, describe_pv 4f0996ab34d3)
  audio_only  language "unknown" (+ the golden UNKNOWN_LANG_NOTE), no gender / age ("none given; decide by listening"),
              transcript "(not available)". No dataset field reaches MOSS.
              With --lid <asr.jsonl> (round 29): language = MOSS's own Hindi/Tamil answer from zs_asr.py (the same
              answer pass B gets), still no transcript. MOSS wrote the language itself 30% wrong on the Kaggle run
              (recall 0.60); its one-word answer was right 95% of the time. Pass A and B then differ only by the
              transcript.
  asr         language = MOSS's own Hindi/Tamil answer, transcript = IndicWhisper (asr.jsonl from zs_asr.py),
              no gender / age. No dataset field reaches MOSS.
  oracle      the dataset metadata + transcript, as the golden model got them (the earlier run)
--describe improved (default) | golden
  improved    round 0, improved: MOSS's system prompt is the golden one with its short reference description replaced
              by a template with no facts (zs_common.round0_system), and zs_run writes the measured sentences with
              code from the golden DSP (zs_measured.compose). The user message is the golden one in both.
  golden      the golden system prompt unchanged, MOSS's text used as it is (the first round-0 run)
  The DSP is the golden one in every mode; the transcript it is given (it only feeds transcript_tags, the annotator
  <tags>) is the one of the mode: "" / the ASR text / the dataset transcript. Parity with the stored golden DSP is
  required (every field, MEASURED text identical): the script exits with an error otherwise (--allow-parity-diff).

What it does, per clip
  1. picks clips with the teammate's rule (weakness_script/fetch_select.py): status done, duration 6-25 s, claims_json
     present, ordered by clip_id, random.Random(seed).sample(ids, per_lang) per language
  2. reads the clip's parquet row (audio_flac + manifest columns) from the rime_dataset inputs
  3. DSP = build_dataset_features.analyse_row(row): the exact code path that produced the golden measurements
     (FLAC -> mono -> describe_clip._resample to 16 kHz -> describe_clip.analyse = measure + channel_room)
  4. parity: fresh measure_json / segments / pauses vs the stored ones, and the MEASURED text (facts_text) line by line
  5. prompt = describe_clip.build_describe_prompt(meta_from_db_row(row), f) with f = fresh DSP (--measured fresh, the
     default) or the stored golden numbers (--measured stored); the prompt-version hash must equal the row's describe_pv
  6. writes wavs/<clip>.wav (16 kHz mono 16-bit, the bytes the golden model heard), prompts.jsonl, dsp/<clip>.json,
     dsp_parity.json, gt.jsonl (teammate format), registry.json, clips.csv, prepare_info.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import random
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zs_common as Z                      # noqa: E402  (stubs openai, imports describe_clip)
from zs_common import dc                   # noqa: E402
import build_dataset_features as bdf       # noqa: E402  (imports helper.dsp_helper from this folder)
from common2 import flatten                # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt-db", help="training_dataset.sqlite (default: found under --input-root)")
    ap.add_argument("--parquet-root", nargs="+",
                    help="folder(s) searched recursively for nb*_part_*.parquet (default: --input-root)")
    ap.add_argument("--input-root", default=Z.INPUT_ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", nargs="+", default=["hindi", "tamil"])
    ap.add_argument("--per-lang", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1500)
    ap.add_argument("--min-s", type=float, default=6.0)
    ap.add_argument("--max-s", type=float, default=25.0)
    ap.add_argument("--clip-ids", nargs="*", help="use these clips instead of the random pick")
    ap.add_argument("--measured", choices=["fresh", "stored"], default="fresh",
                    help="MEASURED block from the DSP computed now (fresh) or from the stored golden measure_json")
    ap.add_argument("--registry-sample", type=int, default=6000, help="GT clips used for registry.json (0 = all)")
    ap.add_argument("--mode", choices=list(Z.MODES), default="oracle", help="what MOSS is given (see the docstring)")
    ap.add_argument("--asr", help="asr.jsonl from zs_asr.py (required for --mode asr)")
    ap.add_argument("--lid", help="asr.jsonl from zs_asr.py: --mode audio_only takes only its language answer")
    ap.add_argument("--describe", choices=["improved", "golden"], default="improved",
                    help="improved = fact-free short template + code-written measured sentences; golden = as in the GT")
    ap.add_argument("--allow-parity-diff", action="store_true",
                    help="do not stop when the fresh DSP differs from the stored golden DSP")
    return ap.parse_args()


# ------------------------------------------------------------------------------------------------------------ parity
def deep_diff(a, b, path="", out=None, tol=0.0):
    """List of (path, fresh, stored) where the two JSON values differ (numbers compared with |a-b| <= tol)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((f"{path}.{k}", a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                deep_diff(a[k], b[k], f"{path}.{k}", out, tol)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append((f"{path}[len]", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            deep_diff(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if abs(float(a) - float(b)) > tol:
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def rows_of(con, table, cid):
    return [{k: r[k] for k in r.keys() if k != "clip_id"} for r in
            con.execute(f"select * from {table} where clip_id=? order by idx", (cid,))]


# ------------------------------------------------------------------------------------------------------------ main
def main():
    a = parse_args()
    Z.time_script("zs_prepare", a.mode + (" --lid" if a.lid else ""), a.out, 0)    # CPU only
    t0 = time.time()
    asr = {}
    if a.mode == "asr":
        assert a.asr and os.path.isfile(a.asr), "--mode asr needs --asr <asr.jsonl> (run zs_asr.py first)"
        asr = {r["clip_id"]: r for r in Z.load_jsonl(a.asr)}
    lid = {}
    if a.lid:
        assert a.mode == "audio_only", "--lid is for --mode audio_only (--mode asr takes --asr)"
        assert os.path.isfile(a.lid), f"--lid file not found: {a.lid} (run zs_asr.py first)"
        lid = {r["clip_id"]: r for r in Z.load_jsonl(a.lid)}
    print(f"mode: {a.mode}" + (f" (language = MOSS's own answer, {a.lid})" if lid else ""))
    out = Path(a.out)
    for sub in ("wavs", "dsp"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    db = a.gt_db or Z.find("training_dataset.sqlite", a.input_root)
    assert db and os.path.isfile(db), "training_dataset.sqlite not found: attach the ground-truth input or pass --gt-db"
    con = sqlite3.connect(f"file:{Path(db).resolve().as_posix()}?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    print(f"ground truth: {db} ({con.execute('select count(*) from training_clips').fetchone()[0]:,} clips)")

    # parquet index: basename -> path (the `part` column names the file)
    proots = a.parquet_root or [a.input_root]
    pq_index = {}
    for proot in proots:
        for p in sorted(Path(proot).rglob("*.parquet"), key=lambda x: len(str(x))):
            pq_index.setdefault(p.name, str(p))
    proot = ", ".join(str(x) for x in proots)
    print(f"parquet files under {proot}: {len(pq_index)}")

    # ---- 1. pick
    if a.clip_ids:
        picked = list(a.clip_ids)
    else:
        picked = []
        for lang in a.langs:
            ids = [r[0] for r in con.execute(
                "select clip_id from training_clips where status='done' and language=? and duration_s between ? and ? "
                "and claims_json is not null order by clip_id", (lang, a.min_s, a.max_s))]
            assert ids, f"no clips for language {lang}"
            picked += random.Random(a.seed).sample(ids, min(a.per_lang, len(ids)))
    print("picked:", picked)

    code_pv = Z.describe_pv()
    gts, prompts, parity_rows, clip_rows = [], [], [], []
    bar = Z.progress(len(picked), "prepare", "clip")
    for cid in picked:
        row = dict(con.execute("select * from training_clips where clip_id=?", (cid,)).fetchone() or {})
        assert row, f"{cid} is not in training_clips"
        part = row["part"] if str(row["part"]).endswith(".parquet") else f"{row['part']}.parquet"
        ppath = pq_index.get(part)
        assert ppath, f"{cid}: parquet {part} not found under {proot} (attach the rime_dataset notebooks)"

        # ---- 2. parquet row
        import pyarrow.parquet as pq
        t = pq.read_table(ppath, columns=bdf.READ_COLS, filters=[("clip_id", "==", cid)])
        assert t.num_rows == 1, f"{cid}: {t.num_rows} rows in {ppath}"
        prow = t.to_pylist()[0]

        # ---- 3. DSP exactly as the golden truth (build_dataset_features.analyse_row). The transcript it gets only
        #         feeds transcript_tags (annotator <tags>): round 0 gives it no dataset transcript
        if a.mode == "audio_only":
            prow_dsp = dict(prow, transcript=None, transcript_raw=None)
        elif a.mode == "asr":
            assert cid in asr, f"{cid}: not in {a.asr}"
            prow_dsp = dict(prow, transcript=None, transcript_raw=asr[cid]["transcript"])
        else:
            prow_dsp = prow
        rec = bdf.analyse_row(prow_dsp)
        fresh = json.loads(rec["measurements"]["measure_json"])
        stored = json.loads(row["measure_json"])

        # ---- 4. parity
        d_meas = deep_diff(fresh, stored)
        d_segs = deep_diff([{k: v for k, v in s.items() if k != "clip_id"} for s in rec["segments"]],
                           rows_of(con, "segments", cid))
        d_paus = deep_diff([{k: v for k, v in s.items() if k != "clip_id"} for s in rec["pauses"]],
                           rows_of(con, "pauses", cid))
        d_clip = deep_diff({k: rec["clip"][k] for k in ("decoded_duration_s", "peak_level")},
                           {k: row[k] for k in ("decoded_duration_s", "peak_level")})
        facts_fresh = dc.facts_text(Z.f_from_json(fresh))
        facts_stored = dc.facts_text(Z.f_from_json(stored))
        tag_line = None
        if a.mode != "oracle":
            # Round 0 gives the DSP no dataset transcript, so the annotators' <tags> ("static", "unintelligible") are
            # not there: that one line of the golden MEASURED is human metadata, not a measurement. Every acoustic
            # number must still be identical.
            d_meas = [d for d in d_meas if not d[0].startswith(".transcript_tags")]
            tag_line = next((l for l in facts_stored.splitlines() if l.startswith("- annotators tagged in the transcript")), None)
            if tag_line:
                facts_stored = "\n".join(l for l in facts_stored.splitlines() if l != tag_line)
        fl, sl = facts_fresh.splitlines(), facts_stored.splitlines()
        facts_diff = [{"line": i, "fresh": x, "stored": y} for i, (x, y) in
                      enumerate(zip(fl + [""] * (len(sl) - len(fl)), sl + [""] * (len(fl) - len(sl)))) if x != y]
        exact = not (d_meas or d_segs or d_paus or d_clip)
        par = {"clip_id": cid, "exact": exact, "measured_text_identical": facts_fresh == facts_stored,
               "annotator_tag_line_not_given": tag_line,
               "n_measure_diffs": len(d_meas), "n_segment_diffs": len(d_segs), "n_pause_diffs": len(d_paus),
               "clip_diffs": d_clip[:5], "measure_diffs": d_meas[:20], "segment_diffs": d_segs[:20],
               "pause_diffs": d_paus[:20], "measured_text_diff": facts_diff}
        parity_rows.append(par)

        # ---- 5. prompt (golden describe prompt, built as the golden runner did)
        f = Z.f_from_json(fresh if a.measured == "fresh" else stored)
        gt_meta = dc.meta_from_db_row(row)
        if a.mode == "audio_only":                    # nothing but the audio (and the DSP computed from it)
            if lid:
                assert cid in lid, f"{cid}: not in {a.lid}"
            meta = dc.ClipMeta(clip_id=cid, in_manifest=False, language=lid[cid]["language"] if lid else None,
                               gender=None, age=None, age_range=None, transcript_raw="")
        elif a.mode == "asr":                         # MOSS's own language answer + the IndicWhisper transcript
            meta = dc.ClipMeta(clip_id=cid, in_manifest=False, language=asr[cid]["language"], gender=None, age=None,
                               age_range=None, transcript_raw=asr[cid]["transcript"] or "")
        else:
            meta = gt_meta
        system, user = dc.build_describe_prompt(meta, f)
        assert system == dc.DESCRIBE_SYSTEM
        pv_ok = row.get("describe_pv") == code_pv
        assert pv_ok, f"{cid}: describe prompt version {code_pv} != golden {row.get('describe_pv')}"
        md = dict(Z.meta_dict(meta), language_from_metadata=a.mode == "oracle")
        prompts.append({"clip_id": cid, "mode": a.mode, "describe": a.describe,
                        "system_pv": Z.describe_pv_round0() if a.describe == "improved" else code_pv,
                        "language": meta.language, "meta": md,
                        "language_source": "dataset" if a.mode == "oracle" else "moss_lid" if meta.language else "none",
                        "gt_meta": Z.meta_dict(gt_meta), "given": Z.given_ids(md), "user": user,
                        "measured": dc.facts_text(f), "measured_source": a.measured, "describe_pv": code_pv,
                        "duration_s": f["duration_s"],
                        "asr": {k: asr[cid].get(k) for k in ("lid_raw", "language", "lid_parsed", "lid_ok",
                                                             "asr_model", "cer_vs_dataset")} if cid in asr else
                               {k: lid[cid].get(k) for k in ("lid_raw", "language", "lid_parsed", "lid_ok")} if cid in lid
                               else None})

        # ---- 6. audio (the golden model heard exactly these bytes) + dsp + gt
        y, sr = dc.sf.read(io.BytesIO(prow["audio_flac"]), dtype="float32", always_2d=True)
        y = dc._resample(y.mean(axis=1), int(sr))
        (out / "wavs" / f"{cid}.wav").write_bytes(dc.to_wav_bytes(y))
        json.dump({"clip_id": cid, "fresh": fresh, "stored": stored, "used": a.measured,
                   "segments_fresh": rec["segments"], "pauses_fresh": rec["pauses"]},
                  open(out / "dsp" / f"{cid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        g = dict(row)
        cj = json.loads(g.pop("claims_json"))
        g["claims"], g["unmapped_claims"] = cj.get("claims", []), cj.get("unmapped_claims", [])
        g["segments"], g["pauses"] = rows_of(con, "segments", cid), rows_of(con, "pauses", cid)
        gts.append(g)
        clip_rows.append({"clip_id": cid, "mode": a.mode, "language": row["language"], "source": row["source"], "part": row["part"],
                          "duration_s": row["duration_s"], "wav_s": round(len(y) / dc.SR, 3),
                          "gender": row["gender"], "age_group": row["age_group"], "scenario": row["scenario"],
                          "gt_atoms": len(flatten(g["claims"])), "dsp_exact": exact,
                          "measured_identical": facts_fresh == facts_stored})
        print(f"  {cid}: {row['language']}/{row['source']}, {row['duration_s']:.2f} s, {len(flatten(g['claims']))} GT atoms, "
              f"DSP {'EXACT' if exact else f'{len(d_meas)} measure / {len(d_segs)} segment / {len(d_paus)} pause diffs'}, "
              f"MEASURED text {'identical' if facts_fresh == facts_stored else f'{len(facts_diff)} line(s) differ'}",
              flush=True)
        bar.update(1)
    bar.close()

    # ---- registry (teammate's fetch_select.py logic; used for consensus item lookup)
    all_ids = [r[0] for r in con.execute("select clip_id from training_clips where status='done' and claims_json is not null order by clip_id")]
    sample = all_ids if a.registry_sample <= 0 else random.Random(a.seed).sample(all_ids, min(a.registry_sample, len(all_ids)))
    reg = collections.defaultdict(lambda: {"n": 0, "units": collections.Counter(), "items": collections.Counter(),
                                           "timed": 0, "valued": 0, "labels": collections.Counter()})
    for i in range(0, len(sample), 900):
        chunk = sample[i:i + 900]
        for (cj,) in con.execute(f"select claims_json from training_clips where clip_id in ({','.join('?' * len(chunk))})", chunk):
            for x in flatten(json.loads(cj).get("claims", [])):
                r = reg[x["id"]]; r["n"] += 1; r["items"][x["item"]] += 1
                if x["unit"]:
                    r["units"][x["unit"]] += 1
                r["timed"] += x["start"] is not None; r["valued"] += x["value"] is not None
                if x["label"]:
                    r["labels"][x["label"].lower()] += 1
    registry = {k: {"item": v["items"].most_common(1)[0][0], "n": v["n"],
                    "unit": (v["units"].most_common(1) or [[None]])[0][0],
                    "timed": v["timed"] / v["n"] > 0.5, "valued": v["valued"] / v["n"] > 0.5,
                    "labels": [l for l, _ in v["labels"].most_common(15)]} for k, v in reg.items() if v["n"] >= 3}

    # ---- write
    with open(out / "gt.jsonl", "w", encoding="utf-8") as fh:
        for g in gts:
            fh.write(json.dumps(g, ensure_ascii=False, default=str) + "\n")
    with open(out / "prompts.jsonl", "w", encoding="utf-8") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    json.dump(registry, open(out / "registry.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(parity_rows, open(out / "dsp_parity.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    with open(out / "clips.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clip_rows[0]))
        w.writeheader(); w.writerows(clip_rows)
    import numpy, scipy
    try:
        import parselmouth; pm = parselmouth.__version__
    except Exception:
        pm = None
    info = {"gt_db": db, "mode": a.mode, "describe": a.describe, "asr": a.asr, "lid": a.lid, "picked": picked,
            "per_lang": a.per_lang, "seed": a.seed,
            "measured_source": a.measured,
            "describe_pv": code_pv, "convert_pv": Z.convert_pv(), "registry_ids": len(registry),
            "registry_from_clips": len(sample), "versions": {"numpy": numpy.__version__, "scipy": scipy.__version__,
                                                               "parselmouth": pm, "python": sys.version.split()[0]},
            "dsp_exact_all": all(p["exact"] for p in parity_rows),
            "measured_identical_all": all(p["measured_text_identical"] for p in parity_rows),
            "seconds": round(time.time() - t0, 1)}
    json.dump(info, open(out / "prepare_info.json", "w", encoding="utf-8"), indent=1)

    print(f"\nregistry: {len(registry)} atomic ids from {len(sample):,} GT clips")
    print(f"pitch tracker: {'Praat (parselmouth ' + str(pm) + ')' if dc.parselmouth is not None else 'NUMPY FALLBACK: parselmouth missing, DSP will NOT match the golden truth'}")
    print(f"DSP parity: {sum(p['exact'] for p in parity_rows)}/{len(parity_rows)} clips exact; MEASURED text identical for "
          f"{sum(p['measured_text_identical'] for p in parity_rows)}/{len(parity_rows)}; prompt uses the {a.measured} DSP")
    tagged = [p["clip_id"] for p in parity_rows if p.get("annotator_tag_line_not_given")]
    if tagged:
        print(f"  {len(tagged)} clip(s) lose only the annotator-tag line of MEASURED (dataset metadata, not given in round 0): {tagged}")
    for p in parity_rows:
        if not p["exact"]:
            print(f"  {p['clip_id']}: first differences {(p['clip_diffs'] + p['measure_diffs'] + p['segment_diffs'] + p['pause_diffs'])[:4]}")
    print(f"done in {time.time() - t0:.0f} s -> {out}")
    print(f"\ndescribe: {a.describe} (system prompt version {prompts[0]['system_pv']}; golden {code_pv})")
    print(f"\nexample prompt ({a.mode}), {prompts[0]['clip_id']}:\n{prompts[0]['user']}")
    bad = [p["clip_id"] for p in parity_rows if not (p["exact"] and p["measured_text_identical"])]
    if bad and not a.allow_parity_diff:
        sys.exit(f"STOP: the DSP of {len(bad)} clip(s) differs from the stored golden DSP: {bad} (see dsp_parity.json; "
                 "pass --allow-parity-diff to continue anyway)")


if __name__ == "__main__":
    main()
