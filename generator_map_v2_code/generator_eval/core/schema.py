"""Pydantic report models (SPEC 6.3, 12)."""
from typing import Literal

from pydantic import BaseModel

Route = Literal["dsp", "judge", "asr", "fixed", "none"]


class CheckResult(BaseModel):
    check_id: str
    atomic_id: str
    item_type: str
    route: Route
    met: bool | None
    target: str | None = None
    measured: float | str | None = None
    tracker: str | None = None
    note: str | None = None


class SampleReport(BaseModel):
    """One row of samples.parquet. Rejected samples have a row too (results null)."""
    clip_id: str
    k: int
    rejected: str | None = None
    transcript: str | None = None          # IndicConformer, as returned
    reference_norm: str | None = None      # the CER reference, normalised
    transcript_norm: str | None = None
    cer: float | None = None
    broken: bool | None = None
    judged: bool = False
    share_pess: float | None = None        # the four shares and the passes are derived (rescore)
    share_opt: float | None = None
    share_pess_nofixed: float | None = None
    share_opt_nofixed: float | None = None
    share_est: float | None = None         # unjudged samples' judge checks from judged siblings (= pess if judged)
    passes: dict[str, bool] | None = None  # pass rule -> sample passes (diversity)


class ItemReport(BaseModel):
    """One row of items.parquet. clip_id is the item_id for items without a database row."""
    clip_id: str
    source: Literal["database", "jsonl"]
    language: str
    text: str
    description: str
    claims_status: str                     # database / stored / converted / conversion failed / not converted (budget)
    n_samples: int
    tags: dict[str, str]
    cer_mean: float | None = None          # derived (rescore)
    diversity: dict[str, dict] | None = None  # pass rule -> counts and points; None when K = 1


class RunReport(BaseModel):
    run_id: str
    mode: Literal["train", "eval"]
    k: int
    profile: str
    status: Literal["complete", "incomplete"]
    incomplete_reason: str | None = None
    ckpt_hash: str | None = None
    pins: dict[str, str]
    reference_hashes: dict[str, str]
    device: str
    n_items: int
    n_samples: int
    rejected_count: int
    unjudged_samples: int
    points: dict[str, float | None]
    headline: dict[str, float | None]
    llm_usage: dict[str, int | float | None]
