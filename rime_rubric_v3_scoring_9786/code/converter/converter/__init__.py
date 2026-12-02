"""The frozen description -> claims converter: exactly the one that produced updated_dataset/dataset_22k.sqlite.

Contents (copied from the dataset run, behaviour unchanged; tools/verify_same_as_dataset.py proves it):
  prompts/v7/          the converter prompt (system.txt + one guide per group), hash v7-c2129505
  schema/              schema 3.2 (atoms_v3.json is the single source of truth; ATOMS.md explains every atom)
  schema.py            pydantic claim models + the response_format JSON schema sent to the API (api-3)
  parse.py             reply text -> validated claims (null keys dropped, a missing final "}" closed)
  prompt.py            the 5 system prompts (static, cached) + the per-description user message
  postprocess.py       pp-3: deterministic clean-up of the merged claims (rules R1-R11)
  calib/evaluate.py    eval-5: per-description consistency metrics (claims vs their own description)

FROZEN is the fingerprint every run checks before it makes a call (pipeline/runner.py): a benchmark conversion must
use the same converter as the ground-truth dataset, or converter differences look like captioner differences.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS_DIR = os.path.join(HERE, "prompts")
ATOMS_FILE = os.path.join(HERE, "schema", "atoms_v3.json")

# What made dataset_22k.sqlite (updated_dataset/config.toml [model] + the converter versions stamped on every row).
FROZEN = {
    "prompt_version": "v7-c2129505",
    "api_schema": "api-3",
    "postprocess": "pp-3",
    "schema_version": "3.2",
    "model": "deepseek/deepseek-v4-flash-0731",
    "provider_only": ["baidu/fp8"],
    "provider_ignore": [],
    "allow_fallbacks": False,
    "reasoning_enabled": False,
    "temperature": 0.0,
    "max_tokens": 8192,
    "seed": -1,
    "cache_control": False,
}
