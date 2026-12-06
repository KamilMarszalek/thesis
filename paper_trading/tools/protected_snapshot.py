"""Hash the existing artefacts and code this application reads, so their integrity can be proven later.

Usage:  python paper_trading/tools/protected_snapshot.py <output.json>
        python paper_trading/tools/protected_snapshot.py --verify <snapshot.json>

The application never writes to any of these paths. The snapshot is taken before
implementation and verified at the end (acceptance criterion 19).
"""

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
CODEX = Path.home() / ".codex" / "worktrees"

ROOTS = [
    MAIN / "artifacts/TCN_L24_CAUSAL_EXECUTION_V1",
    MAIN / "artifacts/TCN_L24_FULL_CAUSALITY_AUDIT",
    MAIN / "artifacts/tcn_l24_final_2026_equity1/checkpoint",
    MAIN / "research/xsec",
    MAIN / "research/tcn_l24_final_2026",
]
FILES = [
    MAIN / "artifacts/tcn_l24_final_2026_equity1/tcn_2026_predictions.parquet",
    MAIN / "artifacts/tcn_l24_final_2026_equity1/FINAL_TCN_TRAINING_PROTOCOL.json",
    MAIN / "artifacts/tcn_l24_final_2026_equity1/training_completed.json",
    MAIN / "artifacts/tcn_l24_final_2026_equity1/_work/daily_returns.parquet",
    MAIN / "data/processed/tcn_l24_final/market_regime_features_2020_2026.parquet",
    MAIN / "data/processed/tcn_l24_final/final_rows.parquet",
    MAIN / "data/processed/tcn_l24_final/final_source_values.npy",
    MAIN / "data/processed/tcn_l24_final/final_window_indices.npy",
    MAIN / "data/processed/holdout1/features.parquet",
    MAIN / "data/processed/holdout1/warmup_features.parquet",
    CODEX / "tcn_history_ablation/thesis/research/xsec_tcn_history_ablation/models.py",
    CODEX / "xsec-tcn-l24-causal-sequence-repair1/thesis/research/xsec_tcn_l24_causal_sequence_repair1/sequences.py",
    CODEX / "50b8/thesis/research/carry/trend.py",
    CODEX / "50b8/thesis/research/carry/engine.py",
    CODEX / "50b8/thesis/forward/append_only/core.py",
    CODEX / "50b8/thesis/forward/run_forward.py",
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect():
    paths = list(FILES)
    for root in ROOTS:
        paths.extend(p for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts)
    return {str(p): sha(p) for p in paths if p.is_file()}


def main(argv):
    if argv and argv[0] == "--verify":
        recorded = json.loads(Path(argv[1]).read_text(encoding="utf-8"))["sha256"]
        current = {p: (sha(Path(p)) if Path(p).is_file() else None) for p in recorded}
        changed = {p: (recorded[p], current[p]) for p in recorded if recorded[p] != current[p]}
        print(json.dumps({"files": len(recorded), "changed": changed}, indent=1))
        return 1 if changed else 0
    out = Path(argv[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    body = {"taken_utc": datetime.now(UTC).isoformat(), "sha256": collect()}
    with out.open("x", encoding="utf-8") as handle:
        json.dump(body, handle, indent=1)
    print(f"{len(body['sha256'])} files hashed -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
