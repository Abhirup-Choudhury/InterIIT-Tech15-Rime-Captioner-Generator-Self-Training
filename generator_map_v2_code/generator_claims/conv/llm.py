"""LLM converters (main venv, GPU): description -> raw claims with generator_eval's own convert prompt
(describe_clip.CONVERT_SYSTEM + build_convert_user), the same prompt for every model, so the comparison is only
about the model.

  kind "omni"    Qwen2.5-Omni-7B, its text part (Qwen2_5OmniThinkerForConditionalGeneration), as generator_eval loads it
  kind "causal"  a plain instruction model (AutoModelForCausalLM), e.g. Qwen2.5-3B-Instruct

Decoding: greedy (no sampling), batches of `batch_size` rows (left-padded; a batch that runs out of GPU memory is split
in two and retried, counted). Token budget: `max_new_tokens` (generator_eval uses 3000 for convert); a reply that is
not readable JSON gets ONE retry with twice the budget (as generator_eval does); a row that still fails is recorded as
a conversion failure (no claims), counted in the report. Time per description = the batch's wall time / batch size."""
import gc
import time

import torch

from . import paths  # noqa: F401
from .common import log


class LLM:
    def __init__(self, kind: str, path: str, dtype: str = "bfloat16"):
        self.kind, self.path = kind, path
        dt = getattr(torch, dtype)
        t0 = time.time()
        if kind == "omni":
            from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
            self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(path, dtype=dt).to("cuda").eval()
            self.proc = Qwen2_5OmniProcessor.from_pretrained(path)
            self.tok = self.proc.tokenizer
        elif kind == "causal":
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dt).to("cuda").eval()
            self.tok = AutoTokenizer.from_pretrained(path)
            self.proc = None
        else:
            raise ValueError(f"unknown kind {kind}")
        self.tok.padding_side = "left"
        self.stop = [t for t in (self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id) if t is not None]
        self.load_s = round(time.time() - t0, 1)
        self.oom_splits = 0
        log(f"loaded {kind} model {path} in {self.load_s} s; GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB")

    def _texts(self, system: str, users: list[str]) -> list[str]:
        if self.kind == "omni":
            convs = [[{"role": "system", "content": [{"type": "text", "text": system}]},
                      {"role": "user", "content": [{"type": "text", "text": u}]}] for u in users]
            return [self.proc.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
        return [self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": u}],
                                             add_generation_prompt=True, tokenize=False) for u in users]

    @torch.inference_mode()
    def _run(self, system: str, users: list[str], max_new: int) -> list[tuple[str, int, int]]:
        texts = self._texts(system, users)
        enc = (self.proc(text=texts, return_tensors="pt", padding=True) if self.kind == "omni"
               else self.tok(texts, return_tensors="pt", padding=True)).to("cuda")
        n_pad = int(enc["input_ids"].shape[1])
        n_in = enc["attention_mask"].sum(dim=1).tolist()
        out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                                  top_k=None, eos_token_id=self.stop, pad_token_id=self.stop[0])
        res = []
        for i in range(len(users)):
            new = out[i, n_pad:].tolist()
            n_out = next((j for j, t in enumerate(new) if t in self.stop), len(new))
            res.append((self.tok.decode(new[:n_out], skip_special_tokens=True), int(n_in[i]), n_out))
        return res

    def generate(self, system: str, users: list[str], max_new: int) -> list[tuple[str, int, int]]:
        """Replies in order; on out-of-memory the batch is split in two (counted in oom_splits)."""
        failed = False
        try:
            return self._run(system, users, max_new)
        except torch.OutOfMemoryError:
            failed = True                                   # handled outside the except block so memory is freed
        if failed:
            gc.collect()
            torch.cuda.empty_cache()
            if len(users) == 1:
                raise RuntimeError("out of GPU memory on a single description")
            self.oom_splits += 1
            h = len(users) // 2
            log(f"  out of GPU memory at batch {len(users)}: split in two ({self.oom_splits} so far)")
            return self.generate(system, users[:h], max_new) + self.generate(system, users[h:], max_new)


def convert(rows: list[dict], llm: LLM, batch_size: int, max_new: int, done: set, write) -> dict:
    """Convert every row not in `done`; `write(row_out)` is called per finished row (resumable). Returns run stats."""
    from core.local_llm import parse_json
    from vendors import describe_clip as dc
    from .schema import structure
    todo = [r for r in rows if r["id"] not in done]
    todo.sort(key=lambda r: len(r["description"]))         # similar lengths per batch: less padding
    stats = {"rows": len(todo), "batches": 0, "seconds": 0.0, "retried": 0, "failed": 0}
    users = {r["id"]: dc.build_convert_user(r["description"], r["language"], r["text"], None) for r in todo}
    b0 = 0
    while b0 < len(todo):
        batch = todo[b0: b0 + batch_size]
        t0 = time.time()
        splits_before = llm.oom_splits
        replies = llm.generate(dc.CONVERT_SYSTEM, [users[r["id"]] for r in batch], max_new)
        dt = time.time() - t0
        if llm.oom_splits > splits_before and batch_size > 1:     # this size does not fit: smaller batches from now on
            batch_size = max(1, batch_size // 2)
            log(f"  batch size lowered to {batch_size} after running out of GPU memory")
        parsed, retry = {}, []
        for r, (text, n_in, n_out) in zip(batch, replies):
            try:
                parsed[r["id"]] = (parse_json(text), n_in, n_out, 1, dt / len(batch))
            except Exception:
                retry.append(r)
        if retry:                                           # one retry with twice the token room, as generator_eval
            stats["retried"] += len(retry)
            t1 = time.time()
            rep2 = llm.generate(dc.CONVERT_SYSTEM, [users[r["id"]] for r in retry], max_new * 2)
            dt2 = time.time() - t1
            for r, (text, n_in, n_out) in zip(retry, rep2):
                try:
                    parsed[r["id"]] = (parse_json(text), n_in, n_out, 2, dt / len(batch) + dt2 / len(retry))
                except Exception as e:
                    parsed[r["id"]] = (None, n_in, n_out, 2, dt / len(batch) + dt2 / len(retry), f"{type(e).__name__}: {str(e)[:120]}")
        for r in batch:
            raw, n_in, n_out, attempts, sec, *err = parsed[r["id"]]
            if raw is None:
                stats["failed"] += 1
                claims, problems = {"claims": []}, [f"conversion failed: {err[0] if err else 'unreadable reply'}"]
            else:
                claims, problems = structure(r["description"], raw, r["text"], r["language"])
            write({"id": r["id"], "claims_json": claims, "problems": problems, "seconds": round(sec, 3),
                   "tokens_in": n_in, "tokens_out": n_out, "attempts": attempts})
        stats["batches"] += 1
        stats["seconds"] += time.time() - t0
        b0 += len(batch)
        log(f"  {b0}/{len(todo)} descriptions, {stats['seconds'] / b0:.2f} s each, "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    stats["final_batch_size"] = batch_size
    stats["oom_splits"] = llm.oom_splits
    stats["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return stats
