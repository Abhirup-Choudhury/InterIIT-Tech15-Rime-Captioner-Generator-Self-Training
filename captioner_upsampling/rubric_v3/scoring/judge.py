"""Open-text judge (Qwen3-8B, bf16, temperature 0, thinking off) with a disk cache so a
re-score gives identical numbers. Used ONLY for open text (`other` notes and detail
fields). Closed enums, numbers, ages and times never reach the judge.

Backends:
  hf      - transformers on a local GPU (weights folder in BENCH_JUDGE_MODEL), optional
  lexical - deterministic content-word overlap fallback (CI, laptops). Stamped on reports.
"""
import hashlib
import json

from configs import judge_config as JC
from configs import paths
from scoring import normalize as N

RELATIONS = ["same", "compatible", "vaguer", "near", "different", "not_stated", "hedged"]

PROMPT = """You compare two short descriptions of one audio clip.
TRUTH: {truth}
CANDIDATE: {cand}
Does the CANDIDATE state the same thing as the TRUTH?
Answer with one JSON object: {{"relation": one of {rels}, "quote": exact words copied from the CANDIDATE that support your answer ("" if not stated)}}.
same = same fact; compatible = same fact in other words; vaguer = less specific but consistent;
near = close but not the same; different = a different or conflicting fact; not_stated = the candidate does not say it; hedged = only a guess."""


def _stem(w):
    return w[:5]


class LexicalJudge:
    name = "lexical"

    def relation(self, truth_note, cand_text, description=""):
        tw = N.content_words(truth_note)
        cw = {_stem(w) for w in N.content_words(cand_text)}
        if not tw or not cw:
            return "not_stated"
        share = sum(1 for w in tw if _stem(w) in cw) / len(tw)
        if share >= JC.LEXICAL["same"]:
            return "same"
        if share >= JC.LEXICAL["vaguer"]:
            return "vaguer"
        return "different" if share > 0 else "not_stated"


class HFJudge:
    name = "hf"

    def __init__(self):
        import torch  # noqa: F401  (optional)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(JC.JUDGE["model_path"])
        self.model = AutoModelForCausalLM.from_pretrained(
            JC.JUDGE["model_path"], torch_dtype="bfloat16", device_map="auto")

    def relation(self, truth_note, cand_text, description=""):
        msg = PROMPT.format(truth=truth_note, cand=cand_text, rels=RELATIONS)
        text = self.tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                            add_generation_prompt=True,
                                            enable_thinking=JC.JUDGE["enable_thinking"])
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**ids, do_sample=False, max_new_tokens=JC.JUDGE["max_new_tokens"])
        raw = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        try:
            obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except Exception:
            return "not_stated"
        rel = obj.get("relation")
        if rel not in RELATIONS:
            return "not_stated"
        if rel in ("same", "compatible", "vaguer", "near"):
            q = obj.get("quote", "")
            # quote must be exact and inside the first 300 words of the description
            if not q or N.norm_text(q) not in N.norm_text(cand_text) or \
                    (description and not N.in_first_words(q, description)):
                return "not_stated"
        return rel


class CachedJudge:
    def __init__(self, backend=None):
        backend = backend or JC.JUDGE["backend"]
        self.inner = HFJudge() if backend == "hf" else LexicalJudge()
        self.name = self.inner.name
        self.dir = paths.CACHE_DIR / "judge" / self.name
        self.dir.mkdir(parents=True, exist_ok=True)

    def relation(self, truth_note, cand_text, description=""):
        key = hashlib.sha256(json.dumps([JC.JUDGE["prompt_version"], self.name, truth_note, cand_text,
                                         N.cut_description(description)], ensure_ascii=False)
                             .encode("utf-8")).hexdigest()
        p = self.dir / f"{key}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["relation"]
        rel = self.inner.relation(truth_note, cand_text, description)
        p.write_text(json.dumps({"relation": rel}), encoding="utf-8")
        return rel
