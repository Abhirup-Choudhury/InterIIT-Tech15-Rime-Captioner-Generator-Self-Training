"""All evaluator settings: paths (env-overridable), pins, tolerances, thresholds, model IDs, profiles."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Paths (SPEC 3.6). Empty means "not set yet"; code that needs one raises until it is given.
DB_PATH = os.environ.get("GENEVAL_DB", "")
DATASET_DIR = os.environ.get("GENEVAL_DATASET_DIR", "")
RUN_DIR = os.environ.get("GENEVAL_RUN_DIR", "")
CACHE_DIR = Path(os.environ.get("GENEVAL_CACHE_DIR", ROOT / "cache"))
DUNE_DIR = Path(os.environ.get("GENEVAL_DUNE_DIR", ROOT.parent / "dune"))

# Reused code, pinned by SHA-256 (SPEC 4). The evaluator refuses to run if one changed.
PINS: dict[Path, str] = {
    ROOT / "vendors/describe_clip.py": "5ad76ddf37c892e17620a3c0b598fb73e0e51607a6cef5fa3e372ff7ad110528",
    ROOT / "proxy/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ROOT / "proxy/audio.py": "1e378d564e0cefa3f6d3a0ce2bad6cb8b392fa596f9610fc0dc75c6922e2c2f3",
    ROOT / "proxy/augment.py": "b3ab82adc618425f6b0be0783a0fb41298ce0b6c4082d6ccdc315113008b9ddf",
    ROOT / "proxy/distance.py": "461e70e325d9d80a2f447456a8eb6377c34f02f1f84bbb5cd02f7c7bbc9ada87",
    ROOT / "proxy/dsp.py": "1e8e3df226b864c84cbb585c3034fa5da1ad06d6a7bf526488f284626f6626fd",
    ROOT / "proxy/embed.py": "d63932802ab24be432029505f4d34059357bbc1abb1984e2e28dc493d6888952",
    ROOT / "proxy/model.py": "f864477ec3ca21d2be8891c7fa6d74a5017306c59f65283a413718a971e9c529",
    ROOT / "proxy/thresholds.py": "a195e53a02f736549f4bb2069be0ef34e8d2d81d94cf451a462fc9c42558b085",
    DUNE_DIR / "artifacts/models/proxy_v1.npz": "0d72a30d39ee0be20568b3831a213749bef7279d880c26e0539b86c931caef8f",
}

# Relevance checks (SPEC 6.2). Starting values, not validated; tuned here only.
TIME_TOL_S = 0.25
TOL = {
    "loudness_quieter_vs_loudest_db": -7.0,  # matched segment at or below this vs the clip's loudest frames
                                             # (describe_clip marks "quieter than the rest" below -8; 1 dB slack)
    "loudness_louder_db": 1.0,        # within this of the loudest
    "loudness_change_db": 3.0,        # steady, or a stated drop / rise
    "final_move_st": 1.0,             # rise >= +x, fall <= -x, level within +-x
    "final_move_value_st": 1.5,       # phrase-final move with a stated value
    "f0_rel": 0.10,                   # median_f0, pitch_level
    "pitch_range_st": 1.5,
    "pitch_move_st": 1.5,             # pitch_rise / pitch_fall with a value
    "contour_share": 0.5,             # share of segments moving the stated way
    "breath_group_count": 1,
    "rate_rel": 0.20,                 # speaking_rate, syllables_per_second, rate_change
    "rate_change_dir_rel": 0.10,      # slower / faster than the clip mean
    "pause_min_ms": 200,              # pause_presence
    "pause_duration_ms": 100,         # pause_duration: +-max(ms, rel)
    "pause_duration_rel": 0.25,
    "pause_count": 1,
    "duration_rel": 0.10,
    "cutoff_khz": 0.4,
    "noise_floor_db": 6.0,
    "reverb_decay_rel": 0.40,
    "semitone_hz_below": 24,          # pitch_rise/fall/jump in "Hz" below this are semitones (SPEC 4.1)
    "rate_change_syll_range": (1, 15),  # rate_change "pct" in this range is syllables per second
}

# Naturalness (SPEC 10.2)
N_MIN = 20
N_FLOOR_DRAWS = 200
NAT_SEED = 0        # floor draws and reference sampling
TOP_FEATURES = 3

# Format, CER and broken samples (SPEC 1, 8)
MIN_SR = 24000
MAX_DURATION_S = 30.0
MAX_WORDS = 300
CER_BROKEN = 0.6
MIN_SPEECH_S = 0.3

# Models, stored as plain files under MODELS_DIR (fetched once by scripts/fetch_models.py, copyable to a USB stick)
MODELS_DIR = Path(os.environ.get("GENEVAL_MODELS_DIR", ROOT / "models"))
INDICCONFORMER_ID = "ai4bharat/indic-conformer-600m-multilingual"
INDICCONFORMER_REVISION = "2a77d305038dfc502fd9464e7d028b90381976cb"
INDICCONFORMER_CODE_SHA256 = "700f1897493f68fc522ce73dd7f91aa39b28fc20285d3d635e92de241b3910ae"  # model_onnx.py
INDICCONFORMER_DIR = MODELS_DIR / "indic-conformer-600m-multilingual"
ASR_LANG = {"hindi": "hi", "tamil": "ta"}
ASR_DECODING = "ctc"
MHUBERT_ID = "utter-project/mHuBERT-147"
MHUBERT_REVISION = "7ad3fc0bc5106c58c9c13526abccad527150d135"  # as in dune/runs/mango_report/run_manifest.json
MHUBERT_DIR = MODELS_DIR / "mHuBERT-147"

# Diversity (SPEC 9)
ECAPA_ID = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
ECAPA_DIR = MODELS_DIR / "spkrec-ecapa-voxceleb"
ECAPA_THRESHOLD = 0.25  # SpeechBrain 1.1.2 verify_batch default
DIVERSITY_PASS_RULES = {"strict": 1.0, "0.8": 0.8}  # minimum share_pess for a sample to count
# (linkage method, pass rule) behind the diversity points. 2026-11-28: single -> complete ("generous": a group is one
# speaker only if EVERY pair in it passes the SV threshold). The PS does not say how pairwise decisions become a count;
# single linkage chains 10 real different speakers into 1.43 on eval_500, complete gives 4.67. Runs scored before this
# date have single-linkage points in their run_report.json until rescored; every report / compare built from the
# tables after it (score.headline, bootstrap) uses complete.
HEADLINE_DIVERSITY = ("complete", "0.8")
PS_DIVERSITY_SAMPLES = 10                           # the "/ 10" of the PS formula: points = 2 x mean count / 10

PROXY_MODEL = DUNE_DIR / "artifacts/models/proxy_v1.npz"  # round vs round (SPEC 10.3)

# LLM layer (SPEC 13). "local" (default): the judge and convert calls run on this machine with an ~8B audio LLM
# (core/local_llm.py), no network, no key, cost 0. "openrouter": the original hosted calls (describe_clip.call).
LLM_BACKEND = os.environ.get("GENEVAL_LLM_BACKEND", "local")
LOCAL_LLM_ID = os.environ.get("GENEVAL_LOCAL_LLM", "Qwen/Qwen2.5-Omni-7B")   # or Qwen/Qwen2-Audio-7B-Instruct
LOCAL_LLM_REVISION = os.environ.get("GENEVAL_LOCAL_LLM_REVISION") or "ae9e1690543ffd5c0221dc27f79834d0294cba00"  # commit fetched into models/
LOCAL_LLM_DIR = MODELS_DIR / LOCAL_LLM_ID.split("/")[-1]                       # plain files, like the other models
LOCAL_LLM_BATCH = int(os.environ.get("GENEVAL_JUDGE_BATCH", "8"))      # judge calls answered together in one generate (1 = one at a time)
LOCAL_LLM_BATCH_WAIT = float(os.environ.get("GENEVAL_JUDGE_BATCH_WAIT", "0.5"))   # seconds to wait for more calls before running a partial batch
LOCAL_LLM_MAX_NEW_TOKENS = {"judge": 1500, "convert": 3000}                    # a retry doubles it
# Request settings of the hosted backend stay as describe_clip.REQUEST sets them.
ENV_FILE = ROOT / ".env"            # OPENROUTER_API_KEY=... (an exported variable wins); hosted backend only
JUDGE_PROMPT = ROOT / "prompts/judge_v1.txt"
# Cost per call until a real call has been seen; an upper bound, so parallel reservations cannot overshoot the budget.
# From OpenRouter's prices (2026-11-07): omni-flash $0.15 / $0.47 per M in / out, ~1.8k in (prompt 1.1k, checks 0.5k,
# 7.5 s audio) + ~300 out -> ~$0.0004 expected; convert (3.7-flash, $0.03 / $0.13) ~3k in + 1.5k out -> ~$0.0003.
LLM_COST_GUESS_USD = {"judge": 0.001, "convert": 0.001} if LLM_BACKEND != "local" else {"judge": 0.0, "convert": 0.0}
PILOT_CLIPS = 25
PILOT_BUDGET_USD = 0.50

# Fixed natural-speech checks (SPEC 11)
ZERO_RUN_MS = 300                   # exact-zero run inside speech
LONG_PAUSE_S = 2.0                  # unrequested internal pause
TRUNCATION_CER = 0.5                # CER on the last two words of the text

# Parallelism. Results never depend on these (tests compare 1 worker with many).
CPU_WORKERS = max(1, (os.cpu_count() or 2) - 1)   # processes: measurements, naturalness floor draws
# Concurrent judge calls. Hosted: OpenRouter rate limits (describe_clip backs off on 429). Local: one GPU runs one
# generation at a time (core/local_llm.py locks it), so 2 threads only keep the queue full while the main thread does ASR.
LLM_WORKERS = 16 if LLM_BACKEND != "local" else 12      # local: enough waiting calls to fill a batch of 8 and have the next one ready
FLOOR_CHUNKS = 16                   # floor draws are split into this many seeded chunks (fixed: same draws for any worker count)

# How many items a run (and estimate) scores at most, after the profile's own cap; None = all.
# 1 runs a single item end to end. `--limit N` on the command line overrides it for one command.
ITEM_LIMIT = None

# Profiles. items: cap on descriptions; judged: samples judged per description, picked by item id (the same
# positions every round), the others take their judge checks from these (scoring.score.expected_mets); None = all.
# dev: 500 descriptions x 2 judged = 1000 calls, ~$0.40 a run expected (estimate prints the $0.001 upper bound). 2 (not 1) so sibling_agreement can be measured.
PROFILES = {
    "smoke": {"items": 20, "judged": 1, "budget_usd": 0.05},
    "dev": {"items": None, "judged": 2, "budget_usd": 1.00},
    "dev1": {"items": None, "judged": 1, "budget_usd": 1.00},      # like dev with 1 judged sample per item (half the judge time)
    "full": {"items": None, "judged": None, "budget_usd": None},
    "nojudge": {"items": None, "judged": 0, "budget_usd": None},   # measured checks + CER only (generator_ablations night runs: the
                                                                  # judge needs ~29 GB and cannot share a GPU with training)
}
