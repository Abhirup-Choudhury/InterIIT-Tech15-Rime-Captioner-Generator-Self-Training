"""In-process rubric-v3 scoring of one caption's claims against one clip's truth (the official-score proxy).

Loads the truth that loop/truth.py built (loop/data/truth/out), the planted false items and the clip contexts
(audio + silent regions for the sound-in-silence penalty), then calls the rubric's own `scoring.rubric.score_clip`,
exactly as `scoring.runner.run` does for one (clip, claims) pair. Judge: the deterministic lexical judge (the rubric
default), without the per-relation disk cache.

    from rubric_scorer import RubricScorer
    rs = RubricScorer(); r = rs.score(clip_id, claims, description)   # r["raw"] (unfloored), r["score"], r["facts"]
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUBRIC = ROOT / "rime_rubric_v3_scoring_9786" / "code" / "rubric_v3"
TRUTH = ROOT / "loop" / "data" / "truth"


def _setup():
    os.environ["BENCH_DATA_ROOT"] = str(TRUTH / "input")
    os.environ["BENCH_OUT_ROOT"] = str(TRUTH / "out")
    os.environ.setdefault("BENCH_JUDGE_BACKEND", "lexical")
    if str(RUBRIC) not in sys.path:
        sys.path.insert(0, str(RUBRIC))


class RubricScorer:
    CTX_CACHE = 512

    def __init__(self, clip_ids: list[str] | None = None, with_audio: bool = True):
        _setup()
        from configs import rubric_config as RC
        from configs import paths
        from scoring import router as RT
        from scoring import runner as RN
        from scoring import rubric as RB
        from scoring.judge import LexicalJudge
        self.RC, self.RB, self.RN = RC, RB, RN
        header, rubric = RN.load_rubric()
        if header.get("overlay_hash") != RN.overlay_hash(RN.load_jsonl(paths.OVERLAY_FILE)):
            raise RN.RubricMismatch("truth_overrides.jsonl does not match the rubric header: re-run loop/truth.py")
        keep = set(clip_ids) if clip_ids else None
        self.rubric = {k: v for k, v in rubric.items() if keep is None or k in keep}
        self.planted = defaultdict(list)
        for p in RN.load_jsonl(paths.PLANTED_FILE):
            if p["clip_id"] in self.rubric:
                self.planted[p["clip_id"]].append(p)
        self.calibration = RT.load_calibration()
        self.judge = LexicalJudge()
        self.with_audio = with_audio
        self._clips = None
        self._ctx: dict[str, dict] = {}
        self.header = header

    def _clip(self, cid: str) -> dict:
        if self._clips is None:
            self._clips = {}
            with open(TRUTH / "input" / "clips.jsonl", encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    if c["clip_id"] in self.rubric:
                        self._clips[c["clip_id"]] = c
        return self._clips[cid]

    def ctx(self, cid: str) -> dict:
        if cid not in self._ctx:
            c = self._clip(cid)
            if self.with_audio:
                self._ctx[cid] = self.RN.clip_context(c)
            else:
                self._ctx[cid] = {"transcript": c.get("transcript"), "metadata": c.get("metadata") or {}}
            while len(self._ctx) > self.CTX_CACHE:          # each context holds the clip's audio: bound it for long runs
                self._ctx.pop(next(iter(self._ctx)))
        return self._ctx[cid]

    def score(self, cid: str, claims: list, description: str = "", policy: str = "default") -> dict:
        r = self.RB.score_clip(self.rubric[cid], claims, self.judge, policy=policy, strict=False, ctx=self.ctx(cid),
                               planted=self.planted.get(cid), calibration=self.calibration, tagger=None,
                               description=description)
        return r

    def truth_facts(self, cid: str, policy: str = "default") -> list[dict]:
        from scoring.truth import facts_for_policy
        return [f for f in facts_for_policy(self.rubric[cid]["facts"], policy) if f["cw"] > 0]
