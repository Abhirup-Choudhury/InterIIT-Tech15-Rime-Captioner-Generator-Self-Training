"""Which clips each half of a step trains on (owner's rule, 2026-12-01).

The training set is shuffled (seeded) and cut into fixed batches. Batches are used one after another, alternating
between Phase A (captioner) and Phase B (generator):
    step 1: A = batch 1, B = batch 2      step 2: A = batch 3, B = batch 4      and so on
so A and B of one step never share a clip. One PASS = every batch used once (by A or by B).
swap=True: the second pass reuses the same batches with the roles exchanged (step: A = batch 2, B = batch 1, ...), so
after two passes each model has trained on every clip exactly once. Then a new shuffle starts the next two passes.
The number of batches is made even (whole A/B pairs); clips beyond that are not used.
Everything is a function of the half-step index, so a resumed run continues exactly.
"""
from __future__ import annotations

import hashlib


def _key(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class Batches:
    def __init__(self, ids: list[str], size: int, seed: int, swap: bool = True):
        self.size, self.seed, self.swap = int(size), seed, swap
        self.count = len(ids) // self.size // 2 * 2
        if self.count < 2:
            raise ValueError(f"{len(ids)} clips give fewer than 2 batches of {size}")
        self.ids = sorted(ids)
        self.used = self.count * self.size
        self._order: dict[int, list[str]] = {}

    def _shuffled(self, cycle: int) -> list[str]:
        if cycle not in self._order:
            # the set of clips used is fixed by the first shuffle; later cycles only regroup the same clips
            base = sorted(self.ids, key=lambda c: _key(self.seed, "batches", 0, c))[: self.used]
            self._order[cycle] = base if cycle == 0 else sorted(base, key=lambda c: _key(self.seed, "batches", cycle, c))
        return self._order[cycle]

    def get(self, half_step: int) -> tuple[list[str], int, int]:
        """half_step counts A and B halves from 0 (A even, B odd). -> (clip ids, pass number, batch number), 1-based."""
        done_passes, pos = divmod(half_step, self.count)
        cycle = done_passes // 2 if self.swap else done_passes
        batch = pos ^ 1 if (self.swap and done_passes % 2) else pos
        order = self._shuffled(cycle)
        return order[batch * self.size: (batch + 1) * self.size], done_passes + 1, batch + 1
