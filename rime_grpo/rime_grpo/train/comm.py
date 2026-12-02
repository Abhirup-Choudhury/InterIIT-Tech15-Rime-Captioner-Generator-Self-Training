"""Gradient / metric exchange between the per-GPU trainer processes of one machine, over a local Unix socket.

Why not torch.distributed / NCCL: (1) each trainer process hosts an in-process vLLM engine that initialises
torch.distributed for itself (world size 1); (2) on the 2x RTX 6000 Ada box cross-GPU NCCL traffic hung and left a
GPU in "requires reset". The exchange here goes through host memory: for the 87M LoRA parameters that is 350 MB per
process per step, well under a second against steps of ~100 s.

Star topology: rank 0 listens, the other ranks connect. `reduce(obj, array)` is called by every rank at the same
point of the step and returns (list of every rank's obj in rank order, element-wise sum of the arrays).
"""
from __future__ import annotations

import os
import time
from multiprocessing.connection import Client, Listener

import numpy as np


class CommError(RuntimeError):
    pass


class Comm:
    def __init__(self, rank: int, world: int, address: str, authkey: bytes, timeout_s: float = 7200.0):
        self.rank, self.world, self.timeout_s = rank, world, timeout_s
        self.conns: dict[int, object] = {}
        self.listener = None
        self.wait_s = 0.0                      # time spent blocked in reduce() since the last take_wait()
        if world == 1:
            return
        if rank == 0:
            if os.path.exists(address):
                os.unlink(address)
            self.listener = Listener(address, family="AF_UNIX", authkey=authkey)
            while len(self.conns) < world - 1:
                c = self.listener.accept()
                self.conns[int(c.recv())] = c
        else:
            deadline = time.time() + 600
            while True:
                try:
                    c = Client(address, family="AF_UNIX", authkey=authkey)
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    if time.time() > deadline:
                        raise CommError(f"rank {rank}: rank 0 is not listening on {address}") from None
                    time.sleep(0.5)
            c.send(rank)
            self.conns[0] = c

    def _recv(self, conn, what: str):
        if not conn.poll(self.timeout_s):
            raise CommError(f"rank {self.rank}: timed out waiting for {what} (another trainer process died?)")
        try:
            return conn.recv()
        except EOFError:
            raise CommError(f"rank {self.rank}: connection closed while waiting for {what}") from None

    def reduce(self, obj, array: np.ndarray | None = None):
        """Returns (objs of all ranks in rank order, sum of the arrays or None)."""
        if self.world == 1:
            return [obj], array
        t0 = time.perf_counter()
        if self.rank == 0:
            objs = {0: obj}
            total = array.astype(np.float32, copy=True) if array is not None else None
            for r, c in sorted(self.conns.items()):
                o, has = self._recv(c, f"rank {r}")
                objs[r] = o
                if has:
                    buf = np.frombuffer(c.recv_bytes(), dtype=np.float32)
                    if total is None or buf.shape != total.shape:
                        raise CommError(f"rank {r} sent an array of {buf.shape}, expected "
                                        f"{None if total is None else total.shape}")
                    total += buf
            out = [objs[r] for r in range(self.world)]
            payload = total.tobytes() if total is not None else None
            for _, c in sorted(self.conns.items()):
                c.send((out, payload is not None))
                if payload is not None:
                    c.send_bytes(payload)
            self.wait_s += time.perf_counter() - t0
            return out, total
        c = self.conns[0]
        c.send((obj, array is not None))
        if array is not None:
            c.send_bytes(np.ascontiguousarray(array, dtype=np.float32).tobytes())
        out, has = self._recv(c, "rank 0")
        total = np.frombuffer(c.recv_bytes(), dtype=np.float32).copy() if has else None
        self.wait_s += time.perf_counter() - t0
        return out, total

    def take_wait(self) -> float:
        w, self.wait_s = self.wait_s, 0.0
        return w

    def close(self) -> None:
        for c in self.conns.values():
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        if self.listener is not None:
            self.listener.close()
