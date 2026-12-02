"""The real recording of each item, returned as if it were generated: the CEILING any generator can reach on these items
(real speech, real transcript, the claims written from this very audio). Not a candidate: run it once to read the other models against.
Also exercises the whole evaluation pipeline with audio the judge can actually hear."""
import soundfile as sf

from ..paths import DATA
from .base import Adapter


class OracleAdapter(Adapter):
    name = "oracle"
    uses_description = True
    note = "returns the real clip: the upper bound"

    def load(self):
        self.dirs = [d / "audio" for d in (DATA / "benchmark_100", DATA / "eval_500", DATA / "val_400") if (d / "audio").is_dir()]

    def synth(self, text, description, lang, k, seed, item_id):
        for d in self.dirs:
            p = d / f"{item_id}.wav"
            if p.exists():
                y, sr = sf.read(p, dtype="float32")
                return y, sr
        raise FileNotFoundError(f"no real audio for {item_id} in {[str(d) for d in self.dirs]}")
