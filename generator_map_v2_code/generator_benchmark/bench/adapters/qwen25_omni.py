"""Qwen/Qwen2.5-Omni-3B used as a TTS: its talker speaks the answer of the thinker, and the prompt asks it to read the text aloud
(the description goes in as a voice hint). Speakers: Chelsie (female) / Ethan (male) by gender. Hindi / Tamil are not among the
languages the model was built for, so expect weak speech; it is here as the Qwen2.5 baseline."""
import numpy as np

from ..paths import MODELS
from ..textutil import guess_gender
from ._common import device, local_or_id
from .base import Adapter

SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual "
          "inputs, as well as generating text and speech.")


class Qwen25OmniAdapter(Adapter):
    name = "qwen2.5-omni-3b"
    uses_description = True
    note = "Qwen2.5-Omni talker; speaker Chelsie / Ethan by gender; Hindi/Tamil not officially supported"

    def load(self):
        import torch
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
        self.torch, self.dev = torch, device()
        base = local_or_id("qwen2.5-omni-3b", "Qwen/Qwen2.5-Omni-3B")
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16).to(self.dev).eval()
        self.proc = Qwen2_5OmniProcessor.from_pretrained(base)

    def synth(self, text, description, lang, k, seed, item_id):
        torch = self.torch
        torch.manual_seed(seed)
        ask = (f"Read the following sentence aloud exactly as written, in the same language, adding nothing. "
               f"Voice: {description}\n\n{text}")
        conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "text", "text": ask}]}]
        prompt = self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = self.proc(text=prompt, return_tensors="pt", padding=True).to(self.dev)
        speaker = "Chelsie" if guess_gender(description) == "female" else "Ethan"
        with torch.inference_mode():
            out = self.model.generate(**inputs, speaker=speaker, use_audio_in_video=False, thinker_max_new_tokens=300, talker_max_new_tokens=800)   # 800 codec tokens ~ 32 s of speech; the default 4096 lets a babbling row run for minutes
        audio = out[1] if isinstance(out, (tuple, list)) else None
        if audio is None or audio.numel() == 0:
            raise RuntimeError("the model returned no audio")
        return audio.detach().float().cpu().numpy().squeeze().astype(np.float32), 24000

    batched = True

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        torch = self.torch
        torch.manual_seed(seed)
        ask = (f"Read the following sentence aloud exactly as written, in the same language, adding nothing. "
               f"Voice: {description}\n\n{text}")
        conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "text", "text": ask}]}]
        prompt = self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = self.proc(text=[prompt] * len(ks), return_tensors="pt", padding=True).to(self.dev)      # same prompt: no padding
        speaker = "Chelsie" if guess_gender(description) == "female" else "Ethan"
        with torch.inference_mode():
            out = self.model.generate(**inputs, speaker=speaker, use_audio_in_video=False, thinker_max_new_tokens=300, talker_max_new_tokens=800)   # 800 codec tokens ~ 32 s of speech; the default 4096 lets a babbling row run for minutes
        audio = out[1] if isinstance(out, (tuple, list)) else None
        if audio is None:
            raise RuntimeError("the model returned no audio")
        rows = list(audio) if isinstance(audio, (list, tuple)) else [audio[i] for i in range(audio.shape[0])]
        return [(a.detach().float().cpu().numpy().squeeze().astype(np.float32), 24000) for a in rows]
