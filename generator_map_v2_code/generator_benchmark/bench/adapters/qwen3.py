"""Qwen3-TTS 1.7B. NOTE: the model card lists 10 languages and neither Hindi nor Tamil is one of them; language='Auto' is used.
  CustomVoice: preset speakers (none is Hindi / Tamil) + an instruction (the description).
  VoiceDesign: the voice comes from the description."""
import numpy as np

from ..textutil import guess_gender, pick
from ._common import device, local_or_id
from .base import Adapter

SPEAKERS = {"female": ["Vivian", "Serena", "Ono_Anna", "Sohee"], "male": ["Ryan", "Aiden", "Uncle_Fu", "Dylan", "Eric"]}


class _Qwen3(Adapter):
    folder = ""
    hub = ""
    uses_description = True

    def load(self):
        import torch
        from qwen_tts import Qwen3TTSModel
        self.torch = torch
        try:
            import flash_attn  # noqa: F401
            attn = "flash_attention_2"
        except ImportError:
            attn = "sdpa"
        self.model = Qwen3TTSModel.from_pretrained(local_or_id(self.folder, self.hub), device_map=device() + (":0" if device() == "cuda" else ""),
                                                   dtype=torch.bfloat16, attn_implementation=attn)

    @staticmethod
    def _first(wavs, sr):
        return np.asarray(wavs[0], dtype=np.float32).squeeze(), int(sr)


class Qwen3CustomAdapter(_Qwen3):
    name = "qwen3-tts"
    folder, hub = "qwen3-tts", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    note = "no Hindi/Tamil in the model's language list; speaker chosen by gender"

    def synth(self, text, description, lang, k, seed, item_id):
        self.torch.manual_seed(seed)
        spk = pick(SPEAKERS[guess_gender(description)], k, item_id)
        wavs, sr = self.model.generate_custom_voice(text=text, language="Auto", speaker=spk,
                                                    instruct=description)
        return self._first(wavs, sr)


    batched = True

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        self.torch.manual_seed(seed)
        spks = [pick(SPEAKERS[guess_gender(description)], k, item_id) for k in ks]
        wavs, sr = self.model.generate_custom_voice(text=[text] * len(ks), language=["Auto"] * len(ks), speaker=spks,
                                                    instruct=[description] * len(ks))
        return [(np.asarray(w, dtype=np.float32).squeeze(), int(sr)) for w in wavs]


class Qwen3DesignAdapter(_Qwen3):
    name = "qwen3-tts-voicedesign"
    folder, hub = "qwen3-tts-voicedesign", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    note = "no Hindi/Tamil in the model's language list"

    def synth(self, text, description, lang, k, seed, item_id):
        self.torch.manual_seed(seed)
        wavs, sr = self.model.generate_voice_design(text=text, language="Auto", instruct=description)
        return self._first(wavs, sr)

    batched = True

    def synth_batch(self, text, description, lang, ks, seed, item_id):
        self.torch.manual_seed(seed)
        wavs, sr = self.model.generate_voice_design(text=[text] * len(ks), language=["Auto"] * len(ks),
                                                    instruct=[description] * len(ks))
        return [(np.asarray(w, dtype=np.float32).squeeze(), int(sr)) for w in wavs]
