"""Every gate limit, tier cut-off and constant from SPEC.md. No magic numbers elsewhere."""
SEED = 0
TARGET_DBFS = -26.0

# Gates (SPEC section 9)
G3_MAX_FLIP_RATE = 0.10
G5_MIN_ACC = 0.60
G6_MIN_REAL_WINS = 0.90
G6_MAX_OOD_RATE = 0.20
G2_MIN_SPEARMAN = 0.8
BT_MIN_SPEARMAN = 0.7

# Decision tiers: (min LOSO accuracy, min lower CI bound)
TIER_A = (0.65, 0.58)
TIER_B = (0.58, 0.52)

# Features / OOD
OOD_PCTL = (0.5, 99.5)

# Validation
TEST_SHARE = 0.4
N_BOOT = 1000
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1)

# MANGO labels
MANGO_TIE_SD = 0.25
MANGO_SCALE = 1.5
MANGO_P_CLIP = (0.1, 0.9)

# CMOS calibration
CMOS_RANGE = (-3.0, 3.0)

# Reserved sentences (held out of the G2/G3 model) and held-out-condition sample
RESERVED_SHARE = 0.1
HELDOUT_SAMPLE = 300
G1_MIN_ACC = 0.5

# Published human CMOS on MANGO (SPEC section 8): (language, system_a, system_b, CMOS of a vs b)
MANGO_CMOS = [("hi", "ST2", "REF", -0.11), ("hi", "VITS", "REF", -0.10), ("hi", "FS2", "REF", -0.66),
              ("ta", "ST2", "REF", 0.24), ("ta", "VITS", "REF", -0.57), ("ta", "FS2", "REF", -0.60),
              ("ta", "FS2", "VITS", 0.13)]

# One-sided ablation A3: conditions mild enough (15 dB SNR or gentler) to apply to one clip of a pair
MILD_CONDITIONS = {("white", 20), ("pink", 18), ("hum", 18), ("reverb", 0.35), ("mulaw", 8)}
