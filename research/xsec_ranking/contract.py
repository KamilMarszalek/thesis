"""XSEC-RANKING-OBJECTIVE-DESIGN-0: every frozen number of the objective-only experiment.

The single scientific variable is the training objective. Everything else is inherited from the
frozen XSEC-DL-1 contract (artifacts/xsec_dl1/contract_freeze.json, contract_sha256 f279f2e2...)
and is read from that file at run time; the constants below are only the things this programme
adds (the batch packer, the pair loss, the gates) or the things it must pin to detect drift.

Historical facts this design depends on (resolved from source, not memory):
  * features: 13 cross-sectional percentile ranks from artifacts/xsec1/universe_freeze.json,
    list hash 9d6f47e7...; panel data/processed/xsec4/xsec4-YYYY.parquet.
  * target: magnitude_raw = log(close[t+72h]/close[t]) minus its own timestamp's median (float64);
    magnitude_train = magnitude_raw clipped at the 1st/99th percentile of the training partition.
  * evaluation: Spearman IC per timestamp of score against execution_72h minus its timestamp
    median, min 20 assets; paired block bootstrap 336 h, 1000 resamples, seed 0.
  * stopping: early stopping on inner-validation weighted MSE -- a regression-only criterion, so
    this programme replaces it by the contract's fixed epoch budget for both arms.
"""

# ruff: noqa: E501

PROGRAMME = "XSEC-RANKING-OBJECTIVE"
PHASE = "XSEC-RANKING-OBJECTIVE-DESIGN-0"
NEXT_PHASE = "XSEC-RANKING-PREDICT-1"
SCIENTIFIC_STATUS = "POST-HOC DEVELOPMENT"
SCIENTIFIC_VARIABLE = "TRAINING OBJECTIVE"
EXCLUDED_PROGRAMME = "FEATURE-EXPANSION"

# ---- inherited, pinned so that drift is detected rather than absorbed ---------------------
XSEC_DL1_CONTRACT_PATH = "artifacts/xsec_dl1/contract_freeze.json"
XSEC_DL1_CONTRACT_SHA256 = "f279f2e28d2631853e86913ae1e6956523d61a593dc102929d2889adfb927640"
XSEC_DL1_CONTRACT_FILE_SHA256 = "8563e9a7ef009824300e952d900bc4b37053e51cccc01badf92aefc6b3cc795f"
FEATURE_LIST_SHA256 = "9d6f47e709dbd1442416aca21b6d7a06388fdfd26283e1de37432c3fdf2a84b1"
FEATURE_COUNT = 13
EXPECTED_PARAMETERS = 3009
PRIMARY_SEED = 1729
HISTORICAL_SELECTED_EPOCHS = [11, 8, 9, 8, 7, 15]
HISTORICAL_PREDICTION_ROWS = 2_674_158
HOLDOUT_START = "2026-01-01 00:00:00+00:00"
MIN_CROSS_SECTION = 20

# ---- training budget (section 28) ------------------------------------------------------------
# The historical stopping rule is inner-validation weighted MSE, which is the regression loss and
# therefore not objective-neutral. Both arms train for the contract's fixed budget max_epochs = 50,
# no inner validation, no early stopping, no checkpoint selection: the final-epoch weights score.
FIXED_EPOCHS = 50
CHECKPOINT_RULE = "FINAL_EPOCH"

# ---- timestamp-aware batch packer (sections 19-22) ------------------------------------------
# Row budget = the historical XSEC-DL-1 minibatch size, chosen from the contract (hardware is not
# the binding constraint, see gpu_feasibility.json), never from predictive results.
ROW_BUDGET = 16384
PACKER_SEED = PRIMARY_SEED
PACKER_RNG = "numpy.random.default_rng(numpy.random.SeedSequence([PACKER_SEED, epoch]))"
PACKER_RULE = (
    "per epoch: permute the window's training timestamps with the epoch's own numpy PCG64 stream; "
    "walk the permutation and append whole timestamps to the open batch while its row count stays "
    "<= ROW_BUDGET; otherwise close it and open a new one. A timestamp larger than ROW_BUDGET "
    "forms a batch on its own. Rows inside a timestamp keep canonical (timestamp, symbol) order. "
    "No timestamp is ever split; the last partial batch is kept."
)

# ---- losses -----------------------------------------------------------------------------------
REG_LOSS = "L_REG = mean_t in batch [ mean_i in t (s_i - y_i)^2 ]"
RANK_LOSS = "L_RANK = mean_t in batch with >=1 valid pair [ mean_(i<j) valid in t softplus(-sign(y_i - y_j) * (s_i - s_j)) ]"
RANK_MARGIN = None
RANK_TEMPERATURE = 1.0
RANK_PAIR_WEIGHT = "UNIFORM"
TIMESTAMP_WEIGHT = "EQUAL"
TIE_POLICY = "EXCLUDE"
PAIR_SAMPLING = None

# ---- evaluation (sections 33-44) --------------------------------------------------------------
BOOTSTRAP_BLOCK = 336
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0
BOOTSTRAP_QUANTILES = (0.025, 0.975)
R3_REQUIRED_WINDOWS = 4
WINDOWS = 6

# real-fit tripwire: this phase may never train on real XSEC rows
PHASE_ALLOWS_REAL_FIT = False
