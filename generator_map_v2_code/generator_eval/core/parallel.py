"""Process pool for CPU-bound work (measurements, naturalness floor draws). Results come back in input order, so
they do not depend on the number of workers. Uses fork (Linux): workers inherit settings and loaded modules;
start pools before any model is loaded."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from core import settings


def cpu_map(fn, args: list[tuple], workers: int | None = None) -> list:
    """[fn(*a) for a in args], in CPU_WORKERS processes (in-process when 1, or for a single task)."""
    workers = settings.CPU_WORKERS if workers is None else workers
    if workers <= 1 or len(args) <= 1:
        return [fn(*a) for a in args]
    with ProcessPoolExecutor(min(workers, len(args)), mp_context=multiprocessing.get_context("fork")) as pool:
        return list(pool.map(_star, [(fn, a) for a in args]))


def _star(job):
    fn, a = job
    return fn(*a)
