"""Download the converters' models that are not on disk yet (main venv, needs the internet; the eval environment is
offline, so this runs in its own process without HF_HUB_OFFLINE).

    venv/bin/python -m conv.download --config configs/parsers.json"""
import argparse
import os

from .common import load_cfg, log
from .convert import model_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import snapshot_download
    for name, spec in load_cfg(a.config)["converters"].items():
        if spec["kind"] == "rules":
            continue
        p = model_path(spec)
        if os.path.isdir(p) and any(f.endswith(".safetensors") for f in os.listdir(p)):
            log(f"{name}: {p} is there")
            continue
        if not spec.get("hub_id"):
            raise SystemExit(f"{name}: {p} is missing and the config gives no hub_id to download it from")
        log(f"{name}: downloading {spec['hub_id']} -> {p}")
        snapshot_download(spec["hub_id"], local_dir=p, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                                                                         "merges.txt", "vocab.json", "tokenizer*"])
        log(f"{name}: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
