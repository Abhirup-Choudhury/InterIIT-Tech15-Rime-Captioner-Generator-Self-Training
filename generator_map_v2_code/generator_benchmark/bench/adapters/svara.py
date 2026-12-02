"""kenpath/svara-tts-v1 (Orpheus-style LM + SNAC codec). Prompt = "<Language> (<Gender>): text". No description input; the gender
comes from the description. Prompt layout follows Kenpath/svara-tts-inference (tts_engine/encoder.py)."""
import numpy as np

from ..paths import MODELS
from ..textutil import guess_gender
from ._common import device, snac_codes
from .base import Adapter

BOS, EOT, SOH, EOH, SOA, SOS, EOS_SPEECH, AUDIO = 128000, 128009, 128259, 128260, 128261, 128257, 128258, 156939
LANG_NAME = {"hi": "Hindi", "ta": "Tamil"}


class SvaraAdapter(Adapter):
    name = "svara"
    uses_description = False
    note = "speaker = '<Language> (<Gender>)', gender from the description"
    max_new_tokens = 2520        # about 30 s

    def load(self):
        import torch
        from snac import SNAC
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.dev = torch, device()
        path = str(MODELS / "svara")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.dev).eval()
        snac = MODELS / "snac-24khz"
        self.snac = SNAC.from_pretrained(str(snac) if snac.is_dir() else "hubertsiuzdak/snac_24khz").to(self.dev).eval()

    def synth(self, text, description, lang, k, seed, item_id):
        torch = self.torch
        torch.manual_seed(seed)
        speaker = f"{LANG_NAME[lang]} ({guess_gender(description).capitalize()})"
        ids = self.tok(f"{speaker}: {text}", add_special_tokens=False).input_ids
        prompt = [BOS, SOH, AUDIO, *ids, EOH, EOT, SOA, SOS]
        x = torch.tensor([prompt], device=self.dev)
        with torch.inference_mode():
            gen = self.lm.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=self.max_new_tokens,
                                   do_sample=True, temperature=0.6, top_p=0.9, repetition_penalty=1.1,
                                   eos_token_id=EOS_SPEECH, pad_token_id=EOS_SPEECH)
            codes = [c.to(self.dev) for c in snac_codes(gen[0].tolist()[len(prompt):])]
            wav = self.snac.decode(codes)
        return wav.float().cpu().numpy().squeeze().astype(np.float32), 24000

    batched = True

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        torch = self.torch
        torch.manual_seed(seed)
        speaker = f"{LANG_NAME[lang]} ({guess_gender(description).capitalize()})"
        ids = self.tok(f"{speaker}: {text}", add_special_tokens=False).input_ids
        prompt = [BOS, SOH, AUDIO, *ids, EOH, EOT, SOA, SOS]
        x = torch.tensor([prompt] * len(ks), device=self.dev)          # same prompt, so no padding; sampling makes the rows differ
        out = []
        with torch.inference_mode():
            gen = self.lm.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=self.max_new_tokens,
                                   do_sample=True, temperature=0.6, top_p=0.9, repetition_penalty=1.1,
                                   eos_token_id=EOS_SPEECH, pad_token_id=EOS_SPEECH)
            for row in gen:
                try:
                    codes = [c.to(self.dev) for c in snac_codes(row.tolist()[len(prompt):])]
                    out.append((self.snac.decode(codes).float().cpu().numpy().squeeze().astype(np.float32), 24000))
                except ValueError as e:
                    out.append(e)
        return out
