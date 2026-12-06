"""Byte-identical copies of research code that lives outside the main repository.

The final TCN architecture, the verified sequence builder and the TREND sleeve were written in
Codex worktrees. The application must not depend on those worktrees existing (Docker, another
machine), and it must not run a *different* version of that code. So each file here is a
byte-for-byte copy whose SHA-256 is pinned to the digest recorded by the research audits
(`TCN_L24_FULL_CAUSALITY_AUDIT/input_clock_and_identity.json`). Any edit breaks the pin and the
module refuses to load.
"""

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODEX = Path.home() / ".codex" / "worktrees"

PINS = {
    "tcn_ranknet.py": (
        "6cba152c022739668563fbc5ea4cc56f494860ecf5db295cab6e6e535dd213a0",
        CODEX / "tcn_history_ablation/thesis/research/xsec_tcn_history_ablation/models.py",
    ),
    "sequences.py": (
        "06ae267002363660428e8d09379ffdced8eab2e549e3c98b3d1226e322602ee1",
        CODEX / "xsec-tcn-l24-causal-sequence-repair1/thesis/research/"
        "xsec_tcn_l24_causal_sequence_repair1/sequences.py",
    ),
    "forward_core.py": (
        "2ec7d1bc9a940b97425706ae4d93d14e8c71c9bcd68c5e68a4f764a75c2d56ad",
        CODEX / "50b8/thesis/forward/append_only/core.py",
    ),
    "carry/trend.py": (
        "7f5496c241770a46ab0396ce1837fb96f732afb38ec6a3b0fc9b70b8a339b1b0",
        CODEX / "50b8/thesis/research/carry/trend.py",
    ),
    "carry/engine.py": (
        "9f174cf1db8fcb04531757505e52d3224b313a98fe6360efecbf984200e3a424",
        CODEX / "50b8/thesis/research/carry/engine.py",
    ),
}


class VendorIntegrityError(RuntimeError):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    """Digest of every vendored file against its pin; raises on the first mismatch."""
    report = {}
    for name, (digest, origin) in PINS.items():
        actual = sha256(HERE / name)
        if actual != digest:
            raise VendorIntegrityError(f"{name}: {actual} != pinned {digest}")
        report[name] = {
            "sha256": actual,
            "origin": str(origin),
            "origin_present": origin.is_file(),
            "origin_matches": origin.is_file() and sha256(origin) == digest,
        }
    return report


def _load(name, module_name):
    digest, _ = PINS[name]
    path = HERE / name
    if sha256(path) != digest:
        raise VendorIntegrityError(f"{name} does not match its pinned digest")
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def tcn_ranknet():
    return _load("tcn_ranknet.py", "paper_trading.vendor.tcn_ranknet")


def sequences():
    return _load("sequences.py", "paper_trading.vendor.sequences")


def trend():
    """TREND-DESIGN-0 under its original module names (`research.carry.*`), as the forward runner loads it."""
    import research  # the main checkout package

    package = sys.modules.get("research.carry")
    if package is None:
        package = types.ModuleType("research.carry")
        package.__path__ = [str(HERE / "carry")]
        sys.modules["research.carry"] = package
        research.carry = package
    for name in ("engine", "trend"):
        _load(f"carry/{name}.py", f"research.carry.{name}")
        setattr(package, name, sys.modules[f"research.carry.{name}"])
    return sys.modules["research.carry.trend"]


def trend_continue():
    """`forward.append_only.core.trend_continue`: the TREND loop body started from carried weights."""
    return _load("forward_core.py", "paper_trading.vendor.forward_core").trend_continue
