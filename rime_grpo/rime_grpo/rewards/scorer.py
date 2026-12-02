"""Score captions with all three rewards: ESR, ECTR (both via the examiner) and length (local).

    scorer = RewardScorer.from_files("data/dummy/question_bank.jsonl", "data/dummy/anchors.jsonl", examiner)
    results = scorer.score(clip_ids, captions)          # one ScoredCaption per (clip_id, caption)

As in the real evaluation, the examiner only reads the first `max_caption_words` words (the competition scorer cuts
at 300). The length reward is computed on the full caption.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass

from typing import Any as Examiner     # any object with async score() / esr(): examiner.client or api_client
from .combine import STAGES, RewardWeights, combine
from .ectr import ectr_reward
from .esr import esr_reward
from .length import count_words, length_reward, truncate_words


@dataclass
class ScoredCaption:
    clip_id: str
    reward: float
    esr: float
    ectr: float
    length: float
    words: int
    esr_correct: int
    esr_abstained: int
    esr_wrong: int
    esr_invalid: int
    esr_n: int
    ectr_found: int
    ectr_n: int
    detail: dict
    failed: bool = False          # the examiner could not score this caption: the reward is NOT usable
    error: str = ""

    def row(self) -> dict:
        d = asdict(self)
        d.pop("detail")
        return d


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class RewardScorer:
    def __init__(self, bank: dict[str, list[dict]], anchors: dict[str, dict], examiner: Examiner,
                 weights: RewardWeights = STAGES["full"], tau1: int = 280, tau2: int = 360,
                 max_caption_words: int | None = 300, per_question: bool = False):
        self.bank, self.anchors, self.examiner = bank, anchors, examiner
        self.weights, self.tau1, self.tau2 = weights, tau1, tau2
        self.max_caption_words, self.per_question = max_caption_words, per_question

    @classmethod
    def from_files(cls, bank_path, anchors_path, examiner: Examiner, **kw) -> "RewardScorer":
        bank = {r["clip_id"]: r["questions"] for r in load_jsonl(bank_path)}
        anchors = {r["clip_id"]: r for r in load_jsonl(anchors_path)}
        return cls(bank, anchors, examiner, **kw)

    async def score_one(self, clip_id: str, caption: str) -> ScoredCaption:
        questions = self.bank.get(clip_id, [])
        a = self.anchors.get(clip_id, {})
        anchor_items = a.get("anchors", [])
        seen = truncate_words(caption, self.max_caption_words) if self.max_caption_words else caption
        need_ectr = self.weights.ectr != 0 and anchor_items
        failed, error = False, ""
        try:
            if need_ectr:
                letters, spans = await self.examiner.score(seen, questions, anchor_items,
                                                           per_question=self.per_question)
            else:
                letters, spans = await self.examiner.esr(seen, questions, per_question=self.per_question), {}
            # the local client returns {} when its call failed; a scored caption has a key per question / anchor
            if (questions and not letters) or (need_ectr and not spans):
                failed, error = True, getattr(self.examiner, "last_error", "") or "empty examiner reply"
        except Exception as exc:  # noqa: BLE001  (ExaminerError from the API client, or anything unexpected)
            failed, error, letters, spans = True, repr(exc)[:200], {}, {}
        e = esr_reward(questions, letters)
        t = ectr_reward(anchor_items, spans, a.get("point_half_width_s", 0.25), a.get("duration_s"))
        r_len = length_reward(caption, self.tau1, self.tau2)
        return ScoredCaption(
            clip_id=clip_id, reward=combine(e.reward, t.reward, r_len, self.weights), esr=e.reward, ectr=t.reward,
            length=r_len, words=count_words(caption), esr_correct=e.correct, esr_abstained=e.abstained,
            esr_wrong=e.wrong, esr_invalid=e.invalid, esr_n=e.n, ectr_found=t.found, ectr_n=t.n,
            detail={"esr": e.per_question, "ectr": t.per_anchor}, failed=failed, error=error)

    async def score_async(self, clip_ids: list[str], captions: list[str], prime: bool = False) -> list[ScoredCaption]:
        """Score all captions concurrently. `prime` only matters for the examiner layouts that put the questions
        before the caption (not the default): the first caption of each clip is then scored before the clip's
        other captions are sent, so their requests find the clip's question block in the server's prefix cache."""
        if not prime:
            return list(await asyncio.gather(*(self.score_one(c, cap) for c, cap in zip(clip_ids, captions))))
        groups: dict[str, list[int]] = {}
        for i, c in enumerate(clip_ids):
            groups.setdefault(c, []).append(i)
        out: list[ScoredCaption | None] = [None] * len(clip_ids)

        async def one_clip(idx: list[int]) -> None:
            out[idx[0]] = await self.score_one(clip_ids[idx[0]], captions[idx[0]])
            rest = await asyncio.gather(*(self.score_one(clip_ids[i], captions[i]) for i in idx[1:]))
            for i, r in zip(idx[1:], rest):
                out[i] = r

        await asyncio.gather(*(one_clip(idx) for idx in groups.values()))
        return out  # type: ignore[return-value]

    def score(self, clip_ids: list[str], captions: list[str]) -> list[ScoredCaption]:
        """Blocking wrapper for callers that are not async (TRL reward functions, scripts)."""
        return asyncio.run(self.score_async(clip_ids, captions))

