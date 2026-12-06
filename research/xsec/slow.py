"""The frozen XSEC-4 constants: one research dimension changes, the horizon.

Every timing number below is derived from the horizon rather than copied from XSEC-1, which
is the point: a 73 hour purge is not a 13 hour purge with a different label, and a 336 hour
bootstrap block exists so that a block contains several target horizons rather than a
fraction of one.

The feature list is deliberately not written here. It is read from the frozen XSEC-1
contract at run time and its hash is pinned, so a slip of memory cannot quietly change the
inputs while the horizon changes.
"""

import hashlib
import json
from pathlib import Path

HORIZON_HOURS = 72
DECISION_OFFSET_HOURS = 1
PURGE_HOURS = HORIZON_HOURS + DECISION_OFFSET_HOURS
ENTRY_OFFSET_HOURS = DECISION_OFFSET_HOURS
EXIT_OFFSET_HOURS = DECISION_OFFSET_HOURS + HORIZON_HOURS
DEOVERLAP_PHASES = HORIZON_HOURS
BOOTSTRAP_BLOCK_HOURS = 336
MIN_CROSS_SECTION = 20
RIDGE_ALPHA = 1.0
CENSORING_LIMIT = 0.02
PHASE_SHARE_REQUIRED = 2 / 3
WINDOWS_REQUIRED = 4

XSEC1 = Path("artifacts/xsec1")
ANCHORS = {
    "B1_MOMENTUM": ("return_24h", 1.0),
    "B2_REVERSAL": ("return_1h", -1.0),
    "B3_WEEKLY": ("return_168h", 1.0),
}
PRIMARY_ANCHOR = "B2_REVERSAL"


def frozen_features():
    """The thirteen features, read from the XSEC-1 freeze and returned with their hash."""
    contract = json.loads((XSEC1 / "universe_freeze.json").read_text())["contract"]
    features = list(contract["features"])
    if len(features) != 13:
        raise ValueError(f"The frozen contract holds {len(features)} features, not thirteen")
    digest = hashlib.sha256(json.dumps(features).encode("utf-8")).hexdigest()
    return features, digest, contract["normalisation"]


def ranked(name):
    return name if name.endswith("_rank") else f"{name}_rank"


def timing():
    """Every offset spelled out, so the report can show the derivation rather than assert it."""
    return dict(
        horizon_hours=HORIZON_HOURS,
        decision_offset_hours=DECISION_OFFSET_HOURS,
        purge_hours=PURGE_HOURS,
        purge_derivation=(
            "horizon + decision offset, so a training label closes before the first "
            "scored decision"
        ),
        signal_time_target="log(close[t+72h] / close[t])",
        execution_aligned_outcome="log(close[t+73h] / close[t+1h])",
        entry_offset_hours=ENTRY_OFFSET_HOURS,
        exit_offset_hours=EXIT_OFFSET_HOURS,
        deoverlap_phases=DEOVERLAP_PHASES,
        bootstrap_block_hours=BOOTSTRAP_BLOCK_HOURS,
        bootstrap_rationale="a 336 hour block spans between four and five target horizons",
    )
