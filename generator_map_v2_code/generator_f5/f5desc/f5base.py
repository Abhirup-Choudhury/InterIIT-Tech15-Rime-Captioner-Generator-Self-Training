"""SPRING_F5 exactly as its own inference code builds it (models/SPRING_F5/model.py + f5_tts/infer/utils_infer.py),
without importing that inference module (it pulls in gradio / whisper / pydub) or the trainer (wandb / accelerate):
f5_tts.model.trainer is replaced by an empty stub before f5_tts.model is imported. F5 env only.

  load_cfm      the CFM + DiT (dim 1024, depth 22, heads 16, ff_mult 2, text_dim 512, conv_layers 4), weights from
                model_170000.pt: "model" = what SPRING_F5's own forward() loads (use_ema=False), or "ema"
  load_vocos    Vocos mel 24 kHz from the local copy (the same loader as utils_infer.load_vocoder)
  prep_text     SPRING_F5's text path: digits -> words in the language (indic_numtowords, its num2vec), then its
                character split (convert_char_to_pinyin, ';' -> ',' etc.)
  oov           characters the vocabulary does not have (F5 maps them to index 0 = space): counted, never hidden
  mel_of        a 24 kHz waveform -> (frames, 100) log-mel, the CFM's own MelSpec"""
import re
import sys
import types

from . import paths

SR, HOP, N_MELS = 24000, 256, 100
FPS = SR / HOP                                          # 93.75 mel frames per second
ARCH = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)   # SPRING_F5 model.py
DEFAULTS = dict(nfe=32, cfg=2.0, sway=-1.0, target_rms=0.1)                         # utils_infer defaults
LANG = {"hi": "hi", "ta": "ta", "hindi": "hi", "tamil": "ta"}


def import_f5():
    if "f5_tts.model" in sys.modules:
        return
    if str(paths.SPRING) not in sys.path:
        sys.path.insert(0, str(paths.SPRING))
    stub = types.ModuleType("f5_tts.model.trainer")
    stub.Trainer = None
    sys.modules["f5_tts.model.trainer"] = stub
    import f5_tts.model  # noqa: F401


def vocab():
    import_f5()
    from f5_tts.model.utils import get_tokenizer
    return get_tokenizer(str(paths.SPRING_VOCAB), "custom")


def load_cfm(device, weights: str = "model"):
    import torch
    import_f5()
    from f5_tts.model import CFM, DiT
    vmap, vsize = vocab()
    cfm = CFM(transformer=DiT(**ARCH, text_num_embeds=vsize, mel_dim=N_MELS),
              mel_spec_kwargs=dict(n_fft=1024, hop_length=HOP, win_length=1024, n_mel_channels=N_MELS,
                                   target_sample_rate=SR, mel_spec_type="vocos"),
              odeint_kwargs=dict(method="euler"), vocab_char_map=vmap)
    ck = torch.load(paths.SPRING_CKPT, map_location="cpu", weights_only=True)
    if weights == "ema":
        sd = {k.replace("ema_model.", ""): v for k, v in ck["ema_model_state_dict"].items() if k not in ("initted", "step")}
        for k in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
            sd.pop(k, None)
    elif weights == "model":
        sd = ck["model_state_dict"]
    else:
        raise ValueError(f"weights must be 'model' or 'ema', not {weights!r}")
    cfm.load_state_dict(sd)
    del ck
    return cfm.to(device).eval()


def load_vocos(device):
    import torch
    from vocos import Vocos
    v = Vocos.from_hparams(str(paths.VOCOS / "config.yaml"))
    v.load_state_dict(torch.load(paths.VOCOS / "pytorch_model.bin", map_location="cpu", weights_only=True))
    return v.eval().to(device)


def numbers_to_words(text: str, lang: str) -> str:
    from indic_numtowords import num2words
    lg = LANG[lang]
    return re.sub(r"\d+", lambda m: num2words(int(m.group()), lang=lg).replace(",", "").strip(), text)


def prep_text(text: str, lang: str) -> list[str]:
    import_f5()
    from f5_tts.model.utils import convert_char_to_pinyin
    return convert_char_to_pinyin([numbers_to_words(text, lang)])[0]


def oov(chars: list[str], vmap: dict) -> list[str]:
    return [c for c in chars if c not in vmap]


def mel_of(cfm, wav_24k):
    """(samples,) float tensor at 24 kHz -> (frames, 100) float32 log-mel (the CFM's own extractor)."""
    m = cfm.mel_spec(wav_24k.unsqueeze(0).to(cfm.device))          # (1, 100, frames)
    return m[0].transpose(0, 1).float()
