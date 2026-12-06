"""The frozen XSEC-1 contract. Every number a fit could otherwise be tuned against lives here.

Nothing in this module may be changed after the universe freeze is written. Two design
points deserve their reasoning in the source rather than only in the report, because both
are places where an obvious-looking choice is mathematically empty.

Rank degeneracy of the target. For an equal-weight leave-one-out market,

    r_i - mean_{j != i} r_j = N / (N - 1) * (r_i - mean_all r),

a positive affine map of r_i inside one timestamp. Ranking the demeaned return therefore
produces exactly the ranking of the raw return, so the primary target ranks the raw forward
return and the market factor is not involved in it at all.

Rank degeneracy of two features. The same argument removes a plain excess return from the
feature set: under cross-sectional rank normalisation, return_24h - market_24h has the same
ranks as return_24h, so the pair would be perfectly collinear after normalisation. The
beta-adjusted residual does not collapse that way, because beta varies across assets and the
subtracted quantity is therefore not common to the cross-section. For the same reason a
volatility ratio against the cross-sectional median is dropped: it is rank-identical to the
volatility itself.
"""

HORIZON_HOURS = 12
DECISION_OFFSET_HOURS = 1
PURGE_HOURS = HORIZON_HOURS + DECISION_OFFSET_HOURS

# --- universe (frozen, section 2 of the pre-fit freeze) ----------------------------
VOLUME_FLOOR_USDT = 5_000_000.0
MIN_HISTORY_DAYS = 90
TRAILING_WINDOW_DAYS = 30
MIN_COVERAGE = 0.9
MAX_INACTIVE_DAYS = 2
RESET_AFTER_GAP_DAYS = 2
DECISION_LAG_DAYS = 1
MIN_CROSS_SECTION = 20

# --- features (frozen, 13) ---------------------------------------------------------
RETURN_SPANS = (1, 6, 24, 168)
BETA_WINDOW = 720
RESIDUAL_SPANS = (24, 168)
VOLATILITY_WINDOW = 24
IDIOSYNCRATIC_WINDOW = 168
VOLUME_WINDOW = 720
HIGH_WINDOW = 168
FEATURES = [
    "return_1h",
    "return_6h",
    "return_24h",
    "return_168h",
    "residual_return_24h",
    "residual_return_168h",
    "market_beta_720h",
    "idiosyncratic_volatility_168h",
    "volatility_24h",
    "log_quote_volume_z_720h",
    "turnover_rank",
    "distance_from_high_168h",
    "trade_count_z_720h",
]
SOURCE = {"turnover_rank": "turnover"}


def ranked(name):
    """Column holding the cross-sectional rank of a feature.

    `turnover_rank` is already the rank of a raw liquidity column, so it is its own
    ranked name; the frozen feature list in the universe freeze uses that spelling and
    the code follows the freeze rather than the other way round.
    """
    return name if name.endswith("_rank") else f"{name}_rank"


WARMUP_HOURS = max(BETA_WINDOW, VOLUME_WINDOW, HIGH_WINDOW, max(RETURN_SPANS)) + 1
NORMALISATION = "cross_section"

# --- target and anchors ------------------------------------------------------------
PRIMARY_TARGET = "cross-sectional percentile rank of the raw 12h forward log return"
ANCHORS = {"B1_MOMENTUM": ("return_24h", 1.0), "B2_REVERSAL": ("return_1h", -1.0)}

# --- models ------------------------------------------------------------------------
RIDGE_ALPHA = 1.0
HGB_PARAMS = dict(
    max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=200, random_state=0
)

# --- evaluation --------------------------------------------------------------------
BOOTSTRAP_BLOCK_HOURS = 168
DEOVERLAP_PHASES = HORIZON_HOURS
CENSORING_LIMIT = 0.001

MAX_YEAR = 2025
HOLDOUT_START = "2026-01-01"
