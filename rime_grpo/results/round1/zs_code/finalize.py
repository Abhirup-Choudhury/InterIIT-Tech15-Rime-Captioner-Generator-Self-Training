"""The final descriptions of the round-0 + probe pipeline (notebook 06): MOSS's caption + MOSS's own answers (ask.py),
joined by code with the rules of add_probe.py (step A), nothing else.

    python finalize.py --captions zs_out/captions_raw.jsonl --answers ask/answers.jsonl --code <zs_code> --out final

  events      every category MOSS named in its open answer -> "A cough is heard at 10.0 s." after the speaker sentence,
              time from its "when?" answer (else the open answer); "Nothing else happens." goes only then
  background  music / other voices when MOSS says yes -> in the noise-floor line (the DSP noise word and level stay)
  gender      MOSS's one-word answer when it differs from the description -> gender words and pronouns swapped
No truth is read. Writes <out>/captions_final.jsonl (captions_raw rows, `description` replaced, the pipeline's text kept
as `description_before_probe`) and <out>/changes.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import add_probe as AP         # noqa: E402


def finalize(caps: list[dict], answers_path, code_dir) -> tuple[list[dict], list[dict]]:
    A = AP.load_answers(answers_path)
    rows, changes = [], []
    for r in caps:
        cid = r["clip_id"]
        f = AP.facts_of(cid, A)
        text, log = AP.build(r["description"], f, code_dir=code_dir)
        rows.append(dict(r, description=text, description_before_probe=r["description"], words=len(text.split())))
        changes.append({"clip_id": cid, "events_added": " ".join(log["events"]), "neh_removed": log["neh_removed"],
                        "background": log["background"], "gender": log["gender"],
                        "words_before": len(r["description"].split()), "words_after": len(text.split())})
    return rows, changes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--captions", required=True, help="zs_run output captions_raw.jsonl (run 0)")
    ap.add_argument("--answers", required=True, help="ask.py output answers.jsonl")
    ap.add_argument("--code", required=True, help="folder with zs_common.py / zs_measured.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    caps = [r for r in AP.S.load_jsonl(a.captions) if str(r.get("k", 0)) == "0"]
    assert caps, f"no run-0 captions in {a.captions}"
    rows, changes = finalize(caps, a.answers, a.code)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "captions_final.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "changes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(changes[0]))
        w.writeheader()
        w.writerows(changes)
    n = lambda k: sum(bool(c[k]) for c in changes)
    print(f"finalized {len(rows)} descriptions: events added on {n('events_added')} clips, 'Nothing else happens' "
          f"removed on {n('neh_removed')}, background on {n('background')}, gender swapped on {n('gender')}; "
          f"over 300 words: {sum(c['words_after'] > 300 for c in changes)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
