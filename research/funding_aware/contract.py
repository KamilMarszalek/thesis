"""FUNDING-AWARE-DESIGN-0: every frozen number of the funding-aware design, in one place.

Clock (accepted, not re-derived here): kline row u is the bar with open_time u; its close is
C_u = u + 1h - 1ms; the tracker acts at C_u. A decision row t uses information through C_t, its
desired weight enters rows t+2..t+13, and the first trade it can cause is at C_{t+2}
(ALLOC-EXEC-ALIGN-0, META-TB-DESIGN-0 execution_clock_audit).

Funding label: a unit LONG exposure established at C_{t+2} and closed at C_{t+74} is held through
exactly the settlements s with C_{t+2} < s <= C_{t+74} under the canonical held-through rule of
FUNDING-CORRECTION-DESIGN-0, i.e. the 72 canonical step cells u = t+3 .. t+74.

Feature cut-off: a settlement may enter a decision-t feature only if calc_time <= C_{t-1}, i.e.
it settled strictly before the decision bar opened (>= ~1 h publication slack; the archive has no
separate publication timestamp, so the cut-off is deliberately one step conservative).

Sign: F > 0 means LONG PAYS. Long contribution -F, short contribution +F.
"""

# ruff: noqa: E501

PHASE = "FUNDING-AWARE-DESIGN-0"
PROGRAMME = "FUNDING-AWARE"

HOUR_NS = 3_600_000_000_000
MS_NS = 1_000_000
CLOSE_OFFSET_NS = HOUR_NS - MS_NS

HORIZON_HOURS = 72
ENTRY_STEP_OFFSET = 2          # first executable trade at C_{t+2}
EXIT_STEP_OFFSET = ENTRY_STEP_OFFSET + HORIZON_HOURS   # C_{t+74}
LABEL_FIRST_CELL = ENTRY_STEP_OFFSET + 1               # t+3
LABEL_LAST_CELL = EXIT_STEP_OFFSET                     # t+74
FEATURE_LAST_CELL_OFFSET = -1  # usable settlements: calc_time <= C_{t-1}

# purge: the last training decision t must have its whole label known by the first evaluation
# decision under the same cut-off: C_{t+74} <= C_{start-1}  <=>  t <= start - 75h
PURGE_LAST_TRAIN_OFFSET_HOURS = LABEL_LAST_CELL + 1    # 75
TRAIN_END_EXCLUSIVE_OFFSET_HOURS = PURGE_LAST_TRAIN_OFFSET_HOURS - 1   # start - 74h, exclusive

CORE_WINDOW_HOURS = 168        # every core feature and the persistence baseline need this window
LONG_WINDOW_HOURS = 720        # optional window, explicit missing indicator
GAP_TOLERANCE = 1.5            # canonical FundingEvents rule
MIN_CROSS_SECTION = 20

PERSISTENCE_LOOKBACK_HOURS = 168
PERSISTENCE_FORMULA = "f_P(i,t) = (72 / 168) * sum of settlement rates with C_{t-169} < s <= C_{t-1}"

FEATURES = [
    "last_rate_72h_runrate",   # last usable settlement rate * 72 / its funding_interval_hours
    "cum_24h",                 # sum of rates, cells t-24 .. t-1
    "cum_72h",                 # cells t-72 .. t-1
    "cum_168h",                # cells t-168 .. t-1
    "vol_168h",                # sample std (ddof 1) of rate / interval_hours over the 168 h events
    "pos_frac_168h",           # share of the 168 h settlements with rate > 0
    "cum_720h",                # cells t-720 .. t-1; missing -> training median + indicator
    "z_720h",                  # (mean72 - mean720) / std720 of rate / interval_hours; std 0 -> 0
    "xs_rank_cum_72h",         # pct rank (average ties) of cum_72h in the hour-t funding cross-section
    "xs_spread_cum_72h",       # cum_72h minus the hour-t cross-sectional median of cum_72h
    "missing_720h",            # 1.0 if the 720 h window is not PIT-complete, else 0.0
]
CORE_FEATURES = FEATURES[:6]
LONG_FEATURES = ["cum_720h", "z_720h"]
CROSS_SECTIONAL_FEATURES = ["xs_rank_cum_72h", "xs_spread_cum_72h"]
INDICATOR = "missing_720h"
FEATURE_CAP = 12

RIDGE = dict(estimator="sklearn.linear_model.Ridge", alpha=1.0, fit_intercept=True, solver="cholesky",
             sample_weight="1 / N_t over the training rows of hour t, scaled once to mean 1 (w * n / sum w)")
WINSOR_PERCENTILES = (1.0, 99.0)
KURTOSIS_RULE = 3.0            # training-label excess kurtosis above this -> programme winsor convention

BOOTSTRAP = dict(function="research.xsec.metrics.block_bootstrap_ic", resamples=1000, seed=0, quantiles=[0.025, 0.975])
BLOCK_RULE = dict(default_hours=336, conservative_hours=720, statistic="autocorrelation at lag 336 h of the hourly cross-sectional mean 72 h funding label",
                  threshold=0.20, rule="block = 720 h if the lag-336 h autocorrelation exceeds 0.20, else 336 h")

COVERAGE_THRESHOLDS = dict(
    T1_rows_with_features_or_explicit_fallback=0.95,
    T2_primary_rows_with_valid_feature_vector_pooled=0.90,
    T2w_primary_rows_with_valid_feature_vector_each_window=0.90,
    T3_feature_valid_rows_with_complete_label_pooled=0.90,
    T3w_feature_valid_rows_with_complete_label_each_window=0.90,
    T4w_funding_training_decision_hours_each_window=2160,
    T5w_calibration_training_decision_hours_each_window=2160,
    T6_perp_symbols_with_funding_archive_share=0.95,
    T6r_perp_rows_with_funding_archive_share=0.95,
)

COMBINATION_COEFFICIENT = 1.0
COST_ONE_WAY = 0.0015
