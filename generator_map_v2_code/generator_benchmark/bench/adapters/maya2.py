"""maya-research/maya2-native: built-in voices (no description input). The voice is chosen by the gender in the description and
rotates with the sample index k, so the K samples of one item use different voices of that gender."""
import numpy as np

from ..textutil import guess_gender, pick
from ._common import local_or_id
from .base import Adapter

VOICES = {   # voices whose model card lists the language among the >= 1 h training languages
    "hi": {"female": ["Ahana", "Vaidehi", "Malini", "Charvi", "Jahnavi", "Ishwari", "Vrinda", "Nivedita", "Tanushree"],
           "male": ["Anirban", "Nakul", "Vasant", "Siddhant", "Satvik", "Abhay", "Ritvik", "Sreekar", "Shaunak", "Akshat"]},
    "ta": {"female": ["Ahana", "Vaidehi", "Malini", "Charvi", "Jahnavi", "Kayal"],
           "male": ["Anirban", "Nakul", "Vasant", "Siddhant", "Satvik"]},
}


class Maya2Adapter(Adapter):
    name = "maya2"
    uses_description = False
    note = "voice picked by gender from the description, rotating with k"

    def load(self):
        import torch
        from maya3 import Maya3TTS            # the package keeps the old name "maya3"
        self.torch = torch
        self.tts = Maya3TTS.from_pretrained(local_or_id("maya2", "maya-research/maya2-native"), max_seats=1)

    def synth(self, text, description, lang, k, seed, item_id):
        self.torch.manual_seed(seed)
        voice = pick(VOICES[lang][guess_gender(description)], k, item_id)
        wav = self.tts.generate(text, lang=lang, voice=voice, normalize=True)
        return np.asarray(wav, dtype=np.float32), 24000

    def close(self):
        self.tts.close()
