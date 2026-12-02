"""Every rule of the selection step. Values can be overridden by environment variables (config.sh sets them).
The config hash is stamped on every output, so two runs with different settings are never confused."""
import hashlib
import json
import os

VERSION = "select-1"

# share of the scored data points, counted from the LOWEST captioner score up, that is upsampled
UPSAMPLE_FRACTION = float(os.environ.get("UPSAMPLE_FRACTION", "0.05"))
# copies of each upsampled data point in the next round's training list (2 = doubled)
UPSAMPLE_FACTOR = int(os.environ.get("UPSAMPLE_FACTOR", "2"))
# optional: upsample exactly this many data points instead of the fraction (0 = use the fraction)
UPSAMPLE_COUNT = int(os.environ.get("UPSAMPLE_COUNT", "0"))

# captioner score of a data point = the rubric's UNCLIPPED clip score x SCORE_SCALE.
# raw = (sum of weighted credits + penalties) / (sum of weighted maximum credits); it can fall below 0 when the
# captioner contradicts the truth more than it gets right. The reported benchmark score clips it at 0; here the raw
# value is kept so that badly wrong data points still rank below merely weak ones.
SCORE_FIELD = "raw"
SCORE_SCALE = 10.0

# ties at the cut: lower score first, then clip_id (alphabetical) -> deterministic
TIE_BREAK = "clip_id"


def config_dict():
    return {k: v for k, v in globals().items() if k.isupper()}


def config_hash():
    return "sel-" + hashlib.sha256(json.dumps(config_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:12]
