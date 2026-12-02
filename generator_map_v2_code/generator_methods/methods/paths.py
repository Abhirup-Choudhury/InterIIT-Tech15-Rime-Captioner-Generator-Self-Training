"""Every path of the round-1 method comparison in one place.

This folder holds what the methods SHARE: the evaluation set (100 eval_500 descriptions x 4 samples, raw and with
the DSP stage), the paired comparisons against the stored base / RAFT runs, the runner and the cross-method report.
Each method lives in its own folder (generator_cfg, generator_spin, generator_grpo, generator_spin_diffusion,
generator_parser_stress) with its code, configs, data, checkpoints, runs, logs and reports.
Reused code (never copied): generator_raft_dsp (rdsp.system: benchmark generation, the converter's claims, DSP render
+ scoring), generator_claims (conv), generator_eval (the scorer), generator_benchmark, generator_fine_tune (ft)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # generator_methods/
REPO = ROOT.parent
BENCH = REPO / "generator_benchmark"
EVAL = REPO / "generator_eval"
RAFT_DSP = REPO / "generator_raft_dsp"
CLAIMS = REPO / "generator_claims"
RAFT = REPO / "generator_raft"
DPO = REPO / "generator_dpo"
FT = REPO / "generator_fine_tune"
FLOW = REPO / "generator_flow"
MAIN_PY = REPO / "venv" / "bin" / "python"
PY = BENCH / "envs" / "parler" / "bin" / "python"     # the Parler environment (training, merging, sampling)
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"

METHOD_DIRS = {                                        # method key -> its folder (and its package inside it)
    "parser": (REPO / "generator_parser_stress", "pstress"),
    "cfg": (REPO / "generator_cfg", "guide"),
    "spin": (REPO / "generator_spin", "spin"),
    "spind": (REPO / "generator_spin_diffusion", "spind"),
    "grpo": (REPO / "generator_grpo", "grpo"),
    "parser3": (REPO / "generator_parser3", "p3"),
    "f5": (REPO / "generator_f5", "f5desc"),
    "f5ref": (REPO / "generator_f5_ref", "f5ref"),
    "f5ctrl": (REPO / "generator_f5_ctrl", "f5ctrl"),
    "r2": (REPO / "generator_ablations", "r2"),
}
F5_PY = BENCH / "envs" / "f5" / "bin" / "python"      # the F5 environment (generator_benchmark/setup_envs.py f5)

# stored runs the methods are compared with (K = 10 on the 200 final-eval items; the comparison uses samples 0..K-1)
COMPARATORS = {
    "base": BENCH / "runs" / "ft_eval500_base_v2" / "indic-parler-tts",
    "raft_b": BENCH / "runs" / "raft_full_eval_B" / "indic-parler-tts-ft",
    "raft_a": BENCH / "runs" / "raft_full_eval_A" / "indic-parler-tts-ft",
    "base_dsp": RAFT_DSP / "runs" / "raft_dsp_v2" / "baseline_base",
    "raft_b_dsp": RAFT_DSP / "runs" / "raft_dsp_v2" / "baseline_RAFT-full-B",
    "raft_a_dsp": RAFT_DSP / "runs" / "raft_dsp_v2" / "baseline_RAFT-full-A",
}
PROBE_BASE = BENCH / "runs" / "raft_full_probe_base" / "indic-parler-tts"     # the base model's probe (val_400, 30 x 4)


def setup() -> None:
    """generator_raft_dsp's package on sys.path; its paths module puts generator_claims, generator_raft, generator_dpo,
    generator_eval, generator_dsp, generator_fine_tune and generator_benchmark there too."""
    for p in (RAFT_DSP, ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import rdsp.paths  # noqa: F401
    from conv import paths as cp
    cp.eval_env_defaults()          # the benchmark's eval environment, before generator_eval reads its settings
    for d, _ in METHOD_DIRS.values():
        if str(d) not in sys.path:
            sys.path.append(str(d))
