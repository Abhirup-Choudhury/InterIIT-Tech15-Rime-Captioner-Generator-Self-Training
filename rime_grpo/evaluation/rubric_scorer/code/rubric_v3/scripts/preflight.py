"""Offline preflight (run first on Kaggle, internet OFF). Checks files, imports and weights paths
without downloading anything.

    python -m scripts.preflight
"""
import importlib
import os
import sys

from configs import judge_config as JC
from configs import paths
from configs import rubric_config as RC


def main():
    ok = True

    def check(name, cond, hint=""):
        nonlocal ok
        print(f"[{'ok' if cond else 'MISSING'}] {name}{'' if cond else '  -> ' + hint}")
        ok &= bool(cond)
    check("registry " + str(paths.ATOMS_FILE), paths.ATOMS_FILE.exists(), "copy schema/atoms_v3.json")
    check("clips " + str(paths.CLIPS_FILE), paths.CLIPS_FILE.exists(), "set BENCH_DATA_ROOT")
    for mod in ("numpy",):
        try:
            importlib.import_module(mod)
            check("import " + mod, True)
        except Exception:
            check("import " + mod, False, "add to the Kaggle image (no pip mid-run)")
    try:
        importlib.import_module("converter_api")
        check("converter_api package", True)
    except Exception:
        check("converter_api package", False, "copy the team converter_api/ next to scoring/ (INTEGRATION.md)")
    if JC.JUDGE["backend"] == "hf":
        check("judge weights " + JC.JUDGE["model_path"], os.path.isdir(JC.JUDGE["model_path"]), "attach as Kaggle input")
    check("verifier calibration", paths.CALIBRATION_FILE.exists(),
          "python -m scripts.calibrate_verifiers (else false-other checks stay inconclusive)")
    check("rubric built", paths.RUBRIC_FILE.exists(), "python -m scripts.build_gt")
    print("config_hash", RC.config_hash())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
