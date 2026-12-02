"""Download the pinned models into MODELS_DIR as plain files (no HF cache), so the folder can be copied to a
machine without fast internet. Run as: python -m scripts.fetch_models [--only indicconformer|ecapa|mhubert|judge]"""
import argparse

from huggingface_hub import HfApi, snapshot_download

from core import settings

MODELS = {
    # name: (repo, revision, local folder, files to fetch; None = the whole repo)
    "indicconformer": (settings.INDICCONFORMER_ID, settings.INDICCONFORMER_REVISION, settings.INDICCONFORMER_DIR, None),
    "ecapa": (settings.ECAPA_ID, settings.ECAPA_REVISION, settings.ECAPA_DIR, None),
    # the mHuBERT repo also holds a fairseq checkpoint, a faiss index and training manifests (~9 GB); not needed
    "mhubert": (settings.MHUBERT_ID, settings.MHUBERT_REVISION, settings.MHUBERT_DIR,
                ["config.json", "preprocessor_config.json", "model.safetensors"]),
    # the local ~8B audio LLM that judges (core/local_llm.py); ~22 GB for Qwen2.5-Omni-7B (its talker shares the shards).
    # Revision: set GENEVAL_LOCAL_LLM_REVISION to a commit to pin it; the commit that was fetched is printed below.
    "judge": (settings.LOCAL_LLM_ID, settings.LOCAL_LLM_REVISION, settings.LOCAL_LLM_DIR, None),
}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=list(MODELS), help="fetch one model (default: all)")
    args = p.parse_args(argv)
    for name in [args.only] if args.only else MODELS:
        repo, rev, local_dir, files = MODELS[name]
        if rev is None:                      # unpinned (the judge): pin to the commit that is current right now
            rev = HfApi().model_info(repo).sha
        # local_dir: real files are written straight into models/<name>/ (not into ~/.cache/huggingface)
        path = snapshot_download(repo, revision=rev, local_dir=local_dir, allow_patterns=files)
        print(f"{name}: {repo}@{rev[:12]} -> {path}")
        if name == "judge":
            print(f"  full commit: {rev}\n  record it for freeze.txt and export GENEVAL_LOCAL_LLM_REVISION={rev}")


if __name__ == "__main__":
    main()
