"""Registry: model name -> (module, class, environment group). Imports are lazy so one model's missing packages never break another."""
import importlib

REGISTRY = {
    "indic-parler-tts": ("parler", "ParlerAdapter", "parler"),
    "maya2": ("maya2", "Maya2Adapter", "maya2"),
    "qwen3-tts": ("qwen3", "Qwen3CustomAdapter", "qwen3"),
    "qwen3-tts-voicedesign": ("qwen3", "Qwen3DesignAdapter", "qwen3"),
    "indic-parler-tts-ft": ("parler", "ParlerFTAdapter", "parler"),   # generator_fine_tune output; not part of "all"
    "indic-parler-tts-voices": ("parler", "ParlerVoicesAdapter", "parler"),   # generator_raft arm E (voice tokens); not in "all"
    "indic-parler-tts-cfg": ("parler_cfg", "ParlerCFGAdapter", "parler"),     # generator_cfg: guidance on the description; not in "all"
    "spring-f5-noref": ("f5", "SpringF5NoRef", "f5"),        # generator_f5 phase 0: SPRING_F5 zero-shot, no reference
    "spring-f5-clone": ("f5", "SpringF5Clone", "f5"),        # generator_f5 phase 0: SPRING_F5 zero-shot voice cloning
    "f5-desc": ("f5", "F5Desc", "f5"),                       # generator_f5 phase 1: description-conditioned F5
    "f5-desc-ref": ("f5", "F5DescRef", "f5"),                # generator_f5_ref: the same + a reference clip per sample
    "f5-sdedit": ("f5", "F5SDEdit", "f5"),                   # generator_f5_ctrl part 1: SDEdit of a DSP-edited template
    "f5-ctrl": ("f5", "F5Ctrl", "f5"),                       # generator_f5_ctrl part 2: the control-map model
    "svara": ("svara", "SvaraAdapter", "main"),
    "indic-speak": ("indic_speak", "IndicSpeakAdapter", "main"),
    "voxcpm2": ("voxcpm2", "VoxCPM2Adapter", "voxcpm2"),
    "qwen2.5-omni-3b": ("qwen25_omni", "Qwen25OmniAdapter", "main"),
    "oracle": ("oracle", "OracleAdapter", "main"),          # the real clip: the ceiling; run once with --models oracle (not in "all")
    "dummy": ("dummy", "DummyAdapter", "main"),            # pipeline test only; not part of "all"
}
ALL = [m for m in REGISTRY if m not in ("dummy", "oracle", "indic-parler-tts-ft", "indic-parler-tts-voices",
                                        "indic-parler-tts-cfg", "spring-f5-noref", "spring-f5-clone", "f5-desc",
                                        "f5-desc-ref", "f5-sdedit", "f5-ctrl")]


def get(name: str):
    mod, cls, _ = REGISTRY[name]
    return getattr(importlib.import_module(f".{mod}", __package__), cls)()


def env_group(name: str) -> str:
    return REGISTRY[name][2]
