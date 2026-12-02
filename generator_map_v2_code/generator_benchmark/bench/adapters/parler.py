"""ai4bharat/indic-parler-tts: description-controlled TTS. Text = the prompt, description = the voice description."""
import numpy as np

from ..paths import MODELS
from ._common import device
from .base import Adapter


class ParlerAdapter(Adapter):
    name = "indic-parler-tts"
    uses_description = True

    def model_dir(self):
        return MODELS / "indic-parler-tts"

    def load(self):
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        self.torch, self.dev = torch, device()
        path = str(self.model_dir())
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(path).to(self.dev).eval()
        self.tok = AutoTokenizer.from_pretrained(path)
        t5 = MODELS / "flan-t5-tokenizer"                      # the description encoder's tokenizer (flan-t5-large)
        self.dtok = AutoTokenizer.from_pretrained(str(t5) if t5.is_dir() else self.model.config.text_encoder._name_or_path)

    def synth(self, text, description, lang, k, seed, item_id):
        self.torch.manual_seed(seed)
        d = self.dtok(description, return_tensors="pt").to(self.dev)
        p = self.tok(text, return_tensors="pt").to(self.dev)
        with self.torch.inference_mode():
            out = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                      prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        return out.float().cpu().numpy().squeeze().astype(np.float32), int(self.model.config.sampling_rate)

    batched = True

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        self.torch.manual_seed(seed)
        n = len(ks)
        d = self.dtok([description] * n, return_tensors="pt", padding=True).to(self.dev)
        p = self.tok([text] * n, return_tensors="pt", padding=True).to(self.dev)
        with self.torch.inference_mode():
            out = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask, prompt_input_ids=p.input_ids,
                                      prompt_attention_mask=p.attention_mask, return_dict_in_generate=True)
        wavs = out.sequences.float().cpu().numpy().reshape(n, -1)
        lens = np.asarray([int(x) for x in out.audios_length]).reshape(-1)       # the batch is padded to the longest; cut each row back
        return [(w[:max(l, 1)].astype(np.float32), int(self.model.config.sampling_rate)) for w, l in zip(wavs, lens)]


class ParlerFTAdapter(ParlerAdapter):
    """The fine-tuned model of generator_fine_tune (LoRA merged into the weights). Folder: env FT_MODEL_DIR, else checkpoints/full/merged."""
    name = "indic-parler-tts-ft"

    def model_dir(self):
        import os
        from pathlib import Path
        return Path(os.environ.get("FT_MODEL_DIR") or Path(__file__).resolve().parents[3] / "generator_fine_tune" / "checkpoints" / "full" / "merged")


class ParlerVoicesAdapter(ParlerFTAdapter):
    """generator_raft arm E: the fine-tuned model + learned voice tokens (FT_MODEL_DIR/voice_tokens.pt, one vector per
    voice). Sample k of an item gets voice token k (mod the number of tokens), appended to the description's T5 vectors
    exactly as in training; the K samples of a description therefore use K different voice vectors."""
    name = "indic-parler-tts-voices"

    def load(self):
        super().load()
        self.voices = self.torch.load(self.model_dir() / "voice_tokens.pt").to(self.dev)

    def _encoder(self, d, ks):
        from transformers.modeling_outputs import BaseModelOutput
        m = self.model
        hs = m.text_encoder(input_ids=d.input_ids, attention_mask=d.attention_mask).last_hidden_state
        if m.text_encoder.config.hidden_size != m.decoder.config.hidden_size and m.decoder.config.cross_attention_hidden_size is None:
            hs = m.enc_to_dec_proj(hs)
        hs = hs * d.attention_mask[..., None]
        v = self.voices[[k % len(self.voices) for k in ks]].to(hs.dtype)[:, None, :]
        mask = self.torch.cat([d.attention_mask, self.torch.ones_like(d.attention_mask[:, :1])], dim=1)
        return BaseModelOutput(last_hidden_state=self.torch.cat([hs, v], dim=1)), mask

    def synth(self, text, description, lang, k, seed, item_id):
        return self.synth_batch(text, description, lang, [k], seed, item_id)[0]

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        self.torch.manual_seed(seed)
        n = len(ks)
        d = self.dtok([description] * n, return_tensors="pt", padding=True).to(self.dev)
        p = self.tok([text] * n, return_tensors="pt", padding=True).to(self.dev)
        with self.torch.inference_mode():
            enc, mask = self._encoder(d, ks)
            out = self.model.generate(input_ids=d.input_ids, attention_mask=mask, encoder_outputs=enc,
                                      prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
                                      return_dict_in_generate=True)
        wavs = out.sequences.float().cpu().numpy().reshape(n, -1)
        lens = np.asarray([int(x) for x in out.audios_length]).reshape(-1)
        return [(w[:max(l, 1)].astype(np.float32), int(self.model.config.sampling_rate)) for w, l in zip(wavs, lens)]
