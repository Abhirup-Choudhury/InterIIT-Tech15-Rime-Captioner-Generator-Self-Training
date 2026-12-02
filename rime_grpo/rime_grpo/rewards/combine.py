"""Composite reward (paper eq. 7): R = l_esr * R_ESR + l_ectr * R_ECTR + l_len * R_len.

Paper stages: stage 1 = (1.0, 0.0, 0.2), stage 2 = (1.0, 1.0, 0.2).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardWeights:
    esr: float = 1.0
    ectr: float = 1.0
    length: float = 0.2


STAGES = {
    "esr_len": RewardWeights(1.0, 0.0, 0.2),       # paper stage 1
    "full": RewardWeights(1.0, 1.0, 0.2),          # paper stage 2
}


def combine(r_esr: float, r_ectr: float, r_len: float, weights: RewardWeights = STAGES["full"]) -> float:
    return weights.esr * r_esr + weights.ectr * r_ectr + weights.length * r_len
