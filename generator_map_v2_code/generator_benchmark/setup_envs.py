"""Create the isolated Python environments some models need (their packages pin conflicting versions of transformers / torch).

    python generator_benchmark/setup_envs.py --list
    python generator_benchmark/setup_envs.py parler qwen3        # build these
    python generator_benchmark/setup_envs.py all
    python generator_benchmark/setup_envs.py main                # just installs snac into the main venv/

Each environment lives in generator_benchmark/envs/<group>/ and is found automatically by run_benchmark.py. It contains torch (CUDA 12.8
build), numpy, soundfile, scipy (all the worker needs) and the model's own packages from requirements/<group>.txt. Uses `uv`."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "venv" / "bin" / "python"
GROUPS = {   # group -> (python version, torch index, torch pin)
    "main": (None, None, None),
    "parler": ("3.11", "cu128", "torch==2.11.0 torchaudio==2.11.0"),   # = the round-0 environment (requirements/parler.lock.txt)
    "qwen3": ("3.12", "cu128", "torch torchaudio"),
    "maya2": ("3.12", "cu128", "torch torchaudio"),
    "voxcpm2": ("3.12", "cu128", "torch torchaudio"),
    "f5": ("3.12", "cu128", "torch torchaudio"),
}
MODELS_OF = {"main": "svara, indic-speak, qwen2.5-omni-3b", "parler": "indic-parler-tts", "qwen3": "qwen3-tts, qwen3-tts-voicedesign",
             "maya2": "maya2", "voxcpm2": "voxcpm2",
             "f5": "spring-f5-clone, spring-f5-noref, f5-desc, f5-desc-ref (generator_f5, generator_f5_ref)"}


def sh(cmd: list[str]) -> None:
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build(group: str) -> None:
    py_ver, cuda, torch_spec = GROUPS[group]
    req = HERE / "requirements" / f"{group}.txt"
    lock = HERE / "requirements" / f"{group}.lock.txt"     # exact pins of the environment the reported results used
    if lock.is_file():
        req = lock
    if group == "main":
        sh(["uv", "pip", "install", "--python", str(MAIN), "-r", str(req)])
        return
    env = HERE / "envs" / group
    py = env / "bin" / "python"
    if not py.exists():
        sh(["uv", "venv", "--python", py_ver, str(env)])
    sh(["uv", "pip", "install", "--python", str(py), *torch_spec.split(), "--index-url", f"https://download.pytorch.org/whl/{cuda}"])
    # a lock is the exact installed set of the environment that produced the results (it pins numpy / soundfile /
    # scipy itself): installed as it is, without re-resolving (--no-deps). That environment had protobuf 7.36.2 although
    # descript-audiotools declares protobuf<5, so a resolver would refuse it.
    extra = ["--no-deps"] if req.name.endswith(".lock.txt") else ["numpy", "soundfile", "scipy"]
    sh(["uv", "pip", "install", "--python", str(py), *extra, "-r", str(req)])
    sh([str(py), "-c", "import torch, soundfile, sys; print('ok: python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="*", help=f"{', '.join(GROUPS)} or all")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.groups:
        for g in GROUPS:
            built = "main venv" if g == "main" else ("built" if (HERE / "envs" / g / "bin" / "python").exists() else "not built")
            print(f"{g:10} {built:10} python {GROUPS[g][0] or '-':5} models: {MODELS_OF[g]}")
        return
    todo = list(GROUPS) if a.groups == ["all"] else a.groups
    for g in todo:
        if g not in GROUPS:
            sys.exit(f"unknown group {g}; choose from {list(GROUPS)}")
        print(f"\n=== {g}  ({MODELS_OF[g]})", flush=True)
        try:
            build(g)
        except subprocess.CalledProcessError as e:
            print(f"!!! {g} failed: {e}. The models of this group will be reported as failed; the others are unaffected.")


if __name__ == "__main__":
    main()
