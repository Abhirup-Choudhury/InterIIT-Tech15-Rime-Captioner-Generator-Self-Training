"""Transcribe one wav with IndicConformer and print its CER against a reference.
Run as: python -m scripts.try_asr <wav> <hindi|tamil> --ref "<text that was spoken>" """
import argparse

import soundfile as sf

from core import settings
from core.data import reference_text
from metrics import cer
from vendors import describe_clip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav")
    p.add_argument("language", choices=list(settings.ASR_LANG))
    p.add_argument("--ref", help="the spoken text; bracket tags are removed as for the CER reference")
    args = p.parse_args(argv)
    y, sr = sf.read(args.wav, dtype="float32", always_2d=True)
    hyp = cer.transcribe(describe_clip._resample(y.mean(axis=1), int(sr)), args.language)
    print(f"file sample rate: {sr} Hz")
    print(f"transcript:       {hyp}")
    print(f"normalised:       {cer.normalise(hyp)}")
    if args.ref:
        ref = reference_text(args.ref)
        print(f"reference:        {cer.normalise(ref)}")
        print(f"CER:              {cer.cer(ref, hyp)}")


if __name__ == "__main__":
    main()
