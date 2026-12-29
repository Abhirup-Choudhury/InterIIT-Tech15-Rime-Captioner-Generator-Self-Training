#!/usr/bin/env python3
"""Captioner outputs (one English description per evaluation clip), for the final round-1 captioner or round 0.

Both recipes measure each clip themselves (no dataset field is needed): the audio is read, mixed to mono, resampled to
16 kHz (describe_clip._resample) and measured by describe_clip.analyse (Praat), as the training data was
(zs_code/build_dataset_features.analyse_row, audio-only: no transcript). The MEASURED block of the prompt comes from
those numbers. The decoding is greedy (one output per clip, no sampling, no selection).

--recipe final   the final captioner c2 (captioner_c2_combined, merged folder), exactly as its evaluation runs it
                 (rime_grpo/evaluation/evaluate.py `_gen`): system = zs_common.round0_system(); user =
                 rime_grpo.data.prompts.user_prompt(item, LANGUAGE, measurements) where LANGUAGE is the item's
                 language (hindi | tamil; a clip given without one gets c2's own one-word answer to
                 zs_common.LID_QUESTION, greedy, 12 tokens, recorded in lid_answer); vLLM greedy, max_new_tokens 1024,
                 max_model_len 6144;
                 the output is the model's text, stripped. Works for c1 too (captioner_c1_sft_grpo).
--recipe round0  round 0: OpenMOSS-Team/MOSS-Audio-8B-Instruct unchanged, as the mid-term round-0 run (zs_prepare.py
                 --mode audio_only --lid, --describe improved; zs_run.py run 0): language = MOSS's own one-word answer
                 to zs_common.LID_QUESTION (greedy, 12 tokens, parse_lid; "unknown" if it names neither); same system
                 prompt; greedy, max_new_tokens 1400; description = tidy(zs_measured.compose(tidy(clean_moss(text)),
                 measurements, language)), i.e. the measured sentences are written by code from the same DSP.
                 The item's "language" field is not given to the model (it is only recorded).
                 Difference from the mid-term run: that run used Hugging Face transformers on Kaggle; this one uses
                 vLLM. Greedy decoding with the same weights can still differ in a few tokens between the two.

Input: --items CSV / JSONL file(s) with id, audio [, language] per row (repro/outputs/inputs.py; relative audio paths
are relative to the file), or --audio-dir [LANG=]FOLDER ... (every audio file; id = file name without extension; e.g. hi=track2/hi/inputs/clips). Output in
--out: captions.jsonl ({item_id, description, language_used, ...}), captions.csv (clip_id,language,description),
prompts.jsonl, measurements.jsonl, outputs_info.json.

    CUDA_VISIBLE_DEVICES=0 rime_grpo/.venv/bin/python repro/outputs/captioner_outputs.py --recipe final \
        --model /path/captioner_c2_combined --items eval_clips.jsonl --out outputs/captioner_final
    CUDA_VISIBLE_DEVICES=0 rime_grpo/.venv/bin/python repro/outputs/captioner_outputs.py --recipe round0 \
        --model /path/MOSS-Audio-8B-Instruct --items eval_clips.jsonl --out outputs/captioner_round0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RG = REPO / "rime_grpo"
ZS = RG / "results" / "round1" / "zs_code"
sys.path.insert(0, str(REPO))
from repro.outputs import inputs as I  # noqa: E402
DECODE = {"final": {"max_new_tokens": 1024, "max_model_len": 6144},
          "round0": {"max_new_tokens": 1400, "max_model_len": 6144}}


def _zs():
    for p in (str(ZS), str(RG)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import zs_common as Z                      # imports describe_clip as Z.dc
    import zs_measured as ZM
    from helper import dsp_helper as fdb
    return Z, Z.dc, ZM, fdb


def measure(path: str) -> tuple[str, str]:
    """(measure_json, error): the clip's DSP, computed as build_dataset_features.analyse_row does (audio-only)."""
    try:
        _, dc, _, fdb = _zs()
        y, sr = dc.sf.read(path, dtype="float32", always_2d=True)
        y = dc._resample(y.mean(axis=1), int(sr))
        if len(y) < 1600:
            raise RuntimeError("audio shorter than 0.1 s")
        f = dc.analyse(y, int(sr), "")
        return fdb._json(f), ""
    except Exception as e:  # noqa: BLE001
        return "", f"{type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True, choices=["final", "round0"])
    ap.add_argument("--model", required=True, help="merged model folder (c2) or the MOSS-Audio-8B-Instruct folder")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--items", nargs="+", help="CSV / JSONL file(s): id, audio [, language] per row")
    src.add_argument("--audio-dir", nargs="+", metavar="[LANG=]FOLDER",
                     help="folder(s) of audio files, id = file name without extension; LANG=FOLDER gives the language of "
                          "its clips, e.g. hi=track2/hi/inputs/clips ta=track2/ta/inputs/clips")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8, help="CPU processes for the DSP measurements")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0, help="vLLM engine seed (decoding is greedy, so outputs do not depend on it)")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="no CUDA graphs (less GPU memory, slower); only for a GPU shared with other jobs. Off by default,\n"
                         "as in the evaluation")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = I.audio_dirs(a.audio_dir) if a.audio_dir else I.load(a.items, need=("id", "audio"))
    items = [{"item_id": r["id"], "audio": r["audio"], "language_given": r["language"]} for r in rows]
    print(f"[captions] {len(items)} clips, recipe {a.recipe}", flush=True)

    # 1. DSP measurements (CPU)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        meas = list(ex.map(measure, [i["audio"] for i in items], chunksize=4))
    bad = [(i["item_id"], e) for i, (_, e) in zip(items, meas) if e]
    if bad:
        raise SystemExit(f"DSP failed on {len(bad)} clips, e.g. {bad[:3]}")
    with open(out / "measurements.jsonl", "w", encoding="utf-8") as fh:
        for i, (mj, _) in zip(items, meas):
            fh.write(json.dumps({"item_id": i["item_id"], "measure_json": mj}, ensure_ascii=False) + "\n")
    print(f"[captions] DSP done in {time.perf_counter() - t0:.0f} s", flush=True)

    # 2. vLLM (in-process, as evaluate.py `_gen`)
    os.environ.update({"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
                       "MASTER_PORT": os.environ.get("MASTER_PORT", "29790"), "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import vllm
    from vllm import LLM, SamplingParams
    Z, dc, ZM, _ = _zs()
    from rime_grpo.data import prompts as R1P

    dec = DECODE[a.recipe]
    llm = LLM(model=str(Path(a.model).resolve()), gpu_memory_utilization=a.gpu_mem, max_model_len=dec["max_model_len"],
              max_num_seqs=64, max_num_batched_tokens=8192, enable_prefix_caching=True,
              distributed_executor_backend="external_launcher", enable_extensible_kv_cache=False,
              limit_mm_per_prompt={"audio": 1}, seed=a.seed, trust_remote_code=True, enforce_eager=a.enforce_eager)

    def audio(i):
        y, sr = dc.sf.read(i["audio"], dtype="float32", always_2d=True)
        return y.mean(axis=1), sr

    system = R1P.system_prompt()
    lid_raw = {}
    if a.recipe == "round0":        # MOSS's own language answer (zs_asr.py step 1 / tx_lid.py), greedy, 12 tokens
        q = Z.moss_chatml("You are a helpful assistant.", Z.LID_QUESTION)
        outs = llm.generate([{"prompt": q, "multi_modal_data": {"audio": audio(i)}} for i in items],
                            SamplingParams(temperature=0.0, max_tokens=12, skip_special_tokens=True), use_tqdm=False)
        for i, o in zip(items, outs):
            lid_raw[i["item_id"]] = o.outputs[0].text.strip()
            i["language_used"] = Z.parse_lid(lid_raw[i["item_id"]])        # None -> "unknown" in the prompt
    else:                           # final: the given language; a clip without one gets c2's own answer to the same question
        ask = [i for i in items if not i["language_given"]]
        if ask:
            q = Z.moss_chatml("You are a helpful assistant.", Z.LID_QUESTION)
            outs = llm.generate([{"prompt": q, "multi_modal_data": {"audio": audio(i)}} for i in ask],
                                SamplingParams(temperature=0.0, max_tokens=12, skip_special_tokens=True), use_tqdm=False)
            for i, o in zip(ask, outs):
                lid_raw[i["item_id"]] = o.outputs[0].text.strip()
        for i in items:
            i["language_used"] = i["language_given"] or Z.parse_lid(lid_raw.get(i["item_id"], ""))

    prompts = []
    for i, (mj, _) in zip(items, meas):
        if a.recipe == "final":
            user = R1P.user_prompt(i["item_id"], i["language_used"], mj)
        else:                       # zs_prepare.py audio_only + lid: the fresh DSP, MOSS's own language
            f = Z.f_from_json(mj)
            meta = dc.ClipMeta(clip_id=i["item_id"], in_manifest=False, language=i["language_used"], gender=None,
                               age=None, age_range=None, transcript_raw="")
            _, user = dc.build_describe_prompt(meta, f)
        prompts.append(user)
    with open(out / "prompts.jsonl", "w", encoding="utf-8") as fh:
        for i, u in zip(items, prompts):
            fh.write(json.dumps({"item_id": i["item_id"], "user": u}, ensure_ascii=False) + "\n")

    t1 = time.perf_counter()
    sp = SamplingParams(temperature=0.0, max_tokens=dec["max_new_tokens"], skip_special_tokens=True)
    outs = llm.generate([{"prompt": R1P.chatml(system, u), "multi_modal_data": {"audio": audio(i)}}
                         for i, u in zip(items, prompts)], sp, use_tqdm=False)
    rows = []
    for i, (mj, _), o in zip(items, meas, outs):
        text = o.outputs[0].text.strip()
        if a.recipe == "final":
            desc = text
        else:                       # zs_run.py caption stage, run 0, --describe improved
            moss = dc.tidy(Z.clean_moss(text))
            desc = dc.tidy(ZM.compose(moss, Z.f_from_json(mj), i["language_used"]))
        rows.append({"item_id": i["item_id"], "description": desc, "language_used": i["language_used"] or "unknown",
                     "language_given": i["language_given"], "lid_answer": lid_raw.get(i["item_id"]),
                     "raw_text": text, "tokens": len(o.outputs[0].token_ids),
                     "finish_reason": o.outputs[0].finish_reason, "words": len(desc.split())})
    with open(out / "captions.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "captions.csv", "w", encoding="utf-8", newline="") as fh:   # the same descriptions as a plain table
        w = csv.writer(fh)
        w.writerow(["clip_id", "language", "description"])
        w.writerows([r["item_id"], r["language_used"], r["description"]] for r in rows)
    info = {"recipe": a.recipe, "model": str(Path(a.model).resolve()),
            "inputs": ({"audio_dir": a.audio_dir} if a.audio_dir else
                       {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.items}),
            "n": len(rows), "language_from_lid": sorted(lid_raw),
            "decoding": {"greedy": True, **dec}, "seed": a.seed, "enforce_eager": a.enforce_eager, "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "vllm": vllm.__version__, "seconds_generate": round(time.perf_counter() - t1, 1),
            "truncated_at_max_tokens": sum(r["finish_reason"] == "length" for r in rows)}
    (out / "outputs_info.json").write_text(json.dumps(info, indent=1))
    print(f"[captions] {len(rows)} descriptions -> {out / 'captions.jsonl'} "
          f"({info['truncated_at_max_tokens']} hit max tokens)", flush=True)
    sys.stdout.flush()
    os._exit(0)                     # as evaluate.py: skip interpreter teardown (vLLM can print a CUDA error at exit)


if __name__ == "__main__":
    raise SystemExit(main())
