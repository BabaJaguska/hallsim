"""The composite's specification, transcribed by hand.

Every number here was copied from the published specification of the
three-model composite (its build file, its calibration script and its
calibration notes). Nothing is imported from it.
"""

import math

T_UNIT = "day"  # one composite time unit

# ── the three deposits and their own time units, in composite units ──
MODELS = {
    "dp14": dict(biomodels="BIOMD0000000582", per_day=1.0),  # declares days
    "gz06": dict(biomodels="BIOMD0000000157", per_day=24.0),  # declares hours
    # Proctor 2007 declares no time unit; its notes give native protein a
    # half-life of about ten hours, which k2*ROS = 2e-5 matches in seconds.
    "p07": dict(biomodels="BIOMD0000000105", per_day=86400.0),
}

# ── parameter overrides applied to the deposits ──
DOSE_WINDOW = (0.0, 2.0)  # etoposide, days
DP14_SBML_IRRADIATION_RATE = 9237.72311545872
DP14_NATIVE_IRRADIATION_EXPOSURE = 0.003375
DP14_IRRADIATION_RATE = (
    DP14_SBML_IRRADIATION_RATE
    * DP14_NATIVE_IRRADIATION_EXPOSURE
    / (DOSE_WINDOW[1] - DOSE_WINDOW[0])
)
DP14_MTOR_PHOS_RATE = 162.471039450073
DP14_MTOR_PHOS_RATE_NAME = "mTORC1_S2448_phos_by_AA_n_Akt_pS473"
RAPA_DAY = DOSE_WINDOW[1]
RAPA_INTENSITY = 0.5  # rate after the step = (1 - intensity) * published

OVERRIDES = {
    "dp14": {"DNA_damaged_by_irradiation": DP14_IRRADIATION_RATE},
    "gz06": {"psi": 1.0},
    "p07": {"k69": 1.0e-3},
}

# ── the four coupling edges ──
# 1. DNA damage (dp14) -| p53 degradation alpha_x (gz06): a Hill level.
ALPHA_X_HOPF = 0.1662
ALPHA_X_CONTROL = 4 * ALPHA_X_HOPF
ALPHA_X_DAMAGED = 0.0
DAMAGE_N = 2.0
DAMAGE_OFF, DAMAGE_ON = 9.59, 12.13
_h = (ALPHA_X_HOPF - ALPHA_X_CONTROL) / (ALPHA_X_DAMAGED - ALPHA_X_CONTROL)
_r = (_h / (1.0 - _h)) ** (1.0 / DAMAGE_N)
DAMAGE_K = math.sqrt((DAMAGE_OFF / _r) * (DAMAGE_ON / _r))
# 2. p53 (gz06 x) -> CDKN1A (dp14): a Hill flux, per day.
P21_BASAL, P21_HI, P21_K, P21_N = 0.0, 10.0, 0.3, 1.8
# 3. ROS (dp14) -> ROS (p07): one entity on two scales, gain = ratio of the
#    declared reference levels (10 / 10).
ROS_GAIN = 10.0 / 10.0
# 4. phospho-mTORC1 (dp14) -> synthesis rate k1 (p07): a line through
#    (0, (1-f) k1) and (reference mTORC1, k1), f = 0.5.
K1_PUBLISHED, MTOR_REF, SYNTH_FRACTION = 0.01, 10.0, 0.5
K1_OFFSET = (1.0 - SYNTH_FRACTION) * K1_PUBLISHED
K1_GAIN = (K1_PUBLISHED - K1_OFFSET) / MTOR_REF

# ── readouts: reporter gene -> (model, species, summary, smoothing days) ──
REPORTERS = {
    "CDKN1A": ("dp14", "CDKN1A", "mean", 2.0),
    "GLB1": ("dp14", "SA_beta_gal", "mean", 2.0),
    "BNIP3": ("dp14", "FoxO3a", "mean", 2.0),
    "DDB2": ("gz06", "x", "rms", 0.75),
    "MDM2": ("gz06", "y0", "rms", 0.75),
    "HSPA1A": ("p07", "MisP", "mean", 2.0),
}

# ── the fit ──
FIT = {  # name -> (model, SBML parameter, prior centre, clamp)
    "sa_beta_gal_decay": ("dp14", "sen_ass_beta_gal_dec", 0.1548, None),
    "CDKN1A_transcr": (
        "dp14",
        "CDKN1A_transcr_by_FoxO3a_n_DNA_damage",
        0.085,
        None,
    ),
    "mdm2_degradation": (
        "gz06",
        "alpha_y",
        0.8,
        (0.020478789599215185, 0.9729015771705144),
    ),
    "dna_repair": ("dp14", "DNA_repair", 0.325724769122274, None),
}
PRIOR_SIGMA_LOG10 = 0.5
PRIOR_WEIGHT = 0.03
FIT_T_START, FIT_T_END, FIT_N_SAVE = -1.0, 14.0, 150
QUERY_DAYS = (7.0, 14.0)
CONDITIONS = {  # exposure level, rapamycin on/off
    "ctrl": dict(exposure=0.0, rapa=False),
    "DDIS": dict(exposure=1.0, rapa=False),
    "RAPA": dict(exposure=1.0, rapa=True),
}
