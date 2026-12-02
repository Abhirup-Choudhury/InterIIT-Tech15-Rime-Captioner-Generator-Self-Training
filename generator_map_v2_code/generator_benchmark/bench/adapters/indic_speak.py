"""bodhan-ai/indic-speak, through the inference.py that ships with the checkpoint. Speaker by language and gender (the description
only chooses the gender); style left at the default."""
import sys

from ..paths import MODELS
from ..textutil import guess_gender
from .base import Adapter

SPEAKER = {("hi", "female"): "Kavya", ("hi", "male"): "Amit", ("ta", "female"): "Anitha", ("ta", "male"): "Arun"}


class IndicSpeakAdapter(Adapter):
    name = "indic-speak"
    uses_description = False
    note = "speaker by language and gender from the description"

    def load(self):
        root = MODELS / "indic-speak"
        sys.path.insert(0, str(root))
        import inference                                        # the checkpoint's own inference code
        snac = MODELS / "snac-24khz"
        if snac.is_dir():
            inference.SNAC_REPO = str(snac)                     # load the codec from models/, not the hub
        self.inference = inference
        self.tts = inference.TTS(str(root))

    def synth(self, text, description, lang, k, seed, item_id):
        return self.tts(text, speaker=SPEAKER[(lang, guess_gender(description))], seed=seed), 24000

    batched = True

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        import torch
        t, inf = self.tts, self.inference
        torch.manual_seed(seed)
        prompt = inf.build_prompt(t.tok, text, SPEAKER[(lang, guess_gender(description))], "")
        ids = torch.tensor([prompt] * len(ks), device=t.device)
        out = []
        with torch.no_grad():
            gen = t.lm.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=2520,
                                eos_token_id=[t._eos, t.tok.eos_token_id], pad_token_id=t.tok.eos_token_id,
                                do_sample=True, temperature=0.6, top_p=0.9, top_k=50)
            for row in gen:
                try:
                    codes = inf.ids_to_codes(row.tolist()[len(prompt):], t._base, t.device)
                    wav = t.vocos(t.snac.quantizer.from_codes(codes).float())
                    out.append((wav[0, 0].clamp(-1, 1).float().cpu().numpy(), 24000))
                except ValueError as e:
                    out.append(e)
        return out
