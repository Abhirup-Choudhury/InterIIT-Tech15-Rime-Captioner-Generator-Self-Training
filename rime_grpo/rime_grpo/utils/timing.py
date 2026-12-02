"""Wall-time logging for every phase of a script or training step.

    timer = PhaseTimer("runs/bench/examiner", script="examiner_throughput", gpus=1)
    with timer.phase("score_esr", n_items=128):
        ...
    timer.step_end(step=3)        # writes one JSONL row per step with all phase times + total

Rows follow the round-1 convention (results/round1/timings.csv): script, stage, gpus, seconds, gpu_hours, start, end.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class PhaseTimer:
    def __init__(self, run_dir: str | os.PathLike, script: str, gpus: int = 0, tb_writer=None, rank: int = 0):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / ("timing.jsonl" if rank == 0 else f"timing.rank{rank}.jsonl")
        self.script, self.gpus, self.tb, self.rank = script, gpus, tb_writer, rank
        self._phases: dict[str, float] = {}
        self._extra: dict[str, float] = {}
        self._step_t0 = time.perf_counter()
        self._step_start = _now()

    @contextmanager
    def phase(self, stage: str, **extra):
        """Time one phase. Repeated phases inside a step add up. `extra` values (counts) are summed per step."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self._phases[stage] = self._phases.get(stage, 0.0) + dt
            for k, v in extra.items():
                self._extra[k] = self._extra.get(k, 0) + v

    def add(self, stage: str, seconds: float) -> None:
        self._phases[stage] = self._phases.get(stage, 0.0) + seconds

    def _write(self, row: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def step_end(self, step: int | None = None, **extra) -> dict:
        """Close the current step: one row with every phase, the untimed remainder and the total."""
        total = time.perf_counter() - self._step_t0
        phases = {k: round(v, 4) for k, v in self._phases.items()}
        row = {"script": self.script, "stage": "step", "step": step, "rank": self.rank, "gpus": self.gpus,
               "seconds": round(total, 4), "gpu_hours": round(total * self.gpus / 3600, 6),
               "start": self._step_start, "end": _now(), "phases": phases,
               "other": round(max(0.0, total - sum(self._phases.values())), 4), **self._extra, **extra}
        self._write(row)
        if self.tb is not None and step is not None:
            for k, v in phases.items():
                self.tb.add_scalar(f"time/{k}", v, step)
            self.tb.add_scalar("time/step_total", total, step)
        self._phases, self._extra = {}, {}
        self._step_t0, self._step_start = time.perf_counter(), _now()
        return row

    @contextmanager
    def stage(self, stage: str, **extra):
        """Time a one-off stage (a download, a merge, a whole benchmark) and write its own row."""
        t0, start = time.perf_counter(), _now()
        info: dict = {}
        try:
            yield info
        finally:
            dt = time.perf_counter() - t0
            self._write({"script": self.script, "stage": stage, "rank": self.rank, "gpus": self.gpus,
                         "seconds": round(dt, 3), "gpu_hours": round(dt * self.gpus / 3600, 6),
                         "start": start, "end": _now(), **extra, **info})


def eta(seconds_per_step: float, steps_left: int) -> str:
    s = int(seconds_per_step * steps_left)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"
