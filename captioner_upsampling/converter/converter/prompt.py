"""The converter prompt: per group a static system prompt (system.txt + the group guide, identical bytes for every
description, so the provider caches it) and a per-description user message "Description:\\n<text>".

prompt_files / prompt_version are the reference converter/common/runner.py; Prompts is the reference runner/client.py.
Copied unchanged except the prompt folder location (converter/prompts/<version>).
"""
import hashlib
import os

from . import PROMPTS_DIR
from .schema import GROUPS

NON_PROMPT_FILES = {"CHANGES.md"}          # in a prompt folder but NOT part of the prompt (not hashed, not sent)


def prompt_files(pdir):
    return sorted(f for f in os.listdir(pdir) if f not in NON_PROMPT_FILES and os.path.isfile(os.path.join(pdir, f)))


def prompt_version(pdir):
    """<folder>-<hash of the prompt files>; CHANGES.md is not part of the prompt."""
    h = hashlib.sha256()
    for f in prompt_files(pdir):
        h.update(f.encode() + open(os.path.join(pdir, f), "rb").read())
    return os.path.basename(os.path.normpath(pdir)) + "-" + h.hexdigest()[:8]


def prompt_number(version):
    """'v7', '7' or 'prompts_7' -> '7'."""
    v = str(version)
    for p in ("prompts_", "v"):
        if v.startswith(p):
            v = v[len(p):]
    return v


class Prompts:
    """The 5 system prompts of converter/prompts/<version>: system.txt + <group>.txt. Identical for every
    description, so the provider caches them."""
    def __init__(self, version: str):
        self.version = "v" + prompt_number(version)
        self.dir = os.path.join(PROMPTS_DIR, self.version)
        if not os.path.isdir(self.dir):
            raise SystemExit(f"no prompt folder {self.dir}")
        missing = [f for f in ["system.txt"] + [f"{g}.txt" for g in GROUPS] if not os.path.exists(os.path.join(self.dir, f))]
        if missing:
            raise SystemExit(f"prompt folder {self.dir} is missing {missing}")
        self.pv = prompt_version(self.dir)
        system = open(os.path.join(self.dir, "system.txt"), encoding="utf-8").read()
        self.system = {g: system + "\n\n" + open(os.path.join(self.dir, f"{g}.txt"), encoding="utf-8").read()
                       for g in GROUPS}

    def messages(self, group: str, description: str, cache_control: bool) -> list[dict]:
        sys_text = self.system[group]
        sys_content = ([{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]
                       if cache_control else sys_text)
        return [{"role": "system", "content": sys_content},
                {"role": "user", "content": "Description:\n" + description.strip()}]

    @staticmethod
    def correction(messages: list[dict], reply: str, error: str) -> list[dict]:
        """The one retry after invalid JSON / truncation: the bad reply shown to the model with the error."""
        return messages + [{"role": "assistant", "content": reply[:4000]},
                           {"role": "user", "content": f"That was not valid ({error}). Output only the JSON object."}]
