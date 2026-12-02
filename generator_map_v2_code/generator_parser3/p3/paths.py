"""Every path of generator_parser3 (the rule parser v3, converter "cp3") in one place.

The parser itself (p3.parser) needs nothing but `re`. The development and evaluation code reuses, never copies:
generator_claims (conv: schema validation, claim matching, converter CLI), generator_eval (the scorer's database of
gold claims), generator_parser_stress (the held-out rewrites and the end-to-end render), generator_methods (paths)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # generator_parser3/
REPO = ROOT.parent
CLAIMS = REPO / "generator_claims"
PSTRESS = REPO / "generator_parser_stress"
METHODS = REPO / "generator_methods"
TRAIN = REPO / "data" / "train_25k"
TEST_SET = REPO / "test_set_data_csv"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"


def setup() -> None:
    """generator_methods' path setup (generator_claims, generator_eval, generator_raft_dsp, ... on sys.path)."""
    if str(METHODS) not in sys.path:
        sys.path.insert(0, str(METHODS))
    from methods import paths as MP
    MP.setup()
    for p in (ROOT, PSTRESS):
        if str(p) not in sys.path:
            sys.path.append(str(p))
