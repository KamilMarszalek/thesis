"""Typed C16 inputs and deterministic, immutable verification receipts."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Literal

HOUR_NS = 3_600_000_000_000
CELL_ATOL = 1e-12
SUMMARY_ATOL = 1e-9
SCHEMA = "CRYPTO_QUANT_C16_VERIFICATION_REPORT_V1"
type Status = Literal["PASS", "FAIL", "INCOMPLETE"]
type SourcePins = tuple[tuple[str, str], ...]

LIMITATIONS = (
    "Synthetic verification only",
    "Historical custody and closed target reproduction require their own receipts",
    "Historical production C12 and economic parity unverified",
    "STRICT_PIT=UNVERIFIED",
    "Executable fills and account-level financing unverified",
)


@dataclass(frozen=True, slots=True)
class FoldScope:
    fold: int
    start_ns: int
    end_ns: int


@dataclass(frozen=True, slots=True)
class VerificationScope:
    producer_id: str
    model_id: str
    arm_id: str
    target_policy_id: str | None
    folds: tuple[FoldScope, ...]
    source_availability: str


@dataclass(frozen=True, slots=True)
class VerificationBinding[T]:
    """Expected pins must come from an independently trusted fixture manifest.

    Actual source hashes are supplied custody receipts. The verifier recomputes the
    logical payload digest in memory. It has no filesystem or acquisition API.
    """

    scope: VerificationScope
    expected_sources: SourcePins | None
    actual_sources: SourcePins | None
    expected_payload_sha256: str | None
    evidence: T | None


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    status: Status
    detail: str = ""
    compared: int = 0
    max_absolute_error: float | None = None
    tolerance: float | None = None


@dataclass(frozen=True, slots=True)
class VerificationReport:
    verifier_id: str
    scope: VerificationScope
    expected_source_hashes: SourcePins
    source_hashes: SourcePins
    expected_payload_sha256: str | None
    observed_payload_sha256: str | None
    checks: tuple[Check, ...]
    counts: tuple[tuple[str, int], ...]
    funding: str
    disposition: Status
    schema: str = SCHEMA
    schema_version: int = 1
    cell_absolute_tolerance: float = CELL_ATOL
    summary_absolute_tolerance: float = SUMMARY_ATOL
    relative_tolerance: float = 0.0
    limitations: tuple[str, ...] = LIMITATIONS

    def manifest_bytes(self) -> bytes:
        """Serialize a receipt without ambient clocks or filesystem side effects."""
        return json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")

    @property
    def manifest_sha256(self) -> str:
        return hashlib.sha256(self.manifest_bytes()).hexdigest()


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _scope_valid(scope: VerificationScope) -> bool:
    if (
        type(scope) is not VerificationScope
        or not all(
            isinstance(value, str) and value
            for value in (
                scope.producer_id,
                scope.model_id,
                scope.arm_id,
                scope.source_availability,
            )
        )
        or (
            scope.target_policy_id is not None
            and (not isinstance(scope.target_policy_id, str) or not scope.target_policy_id)
        )
        or type(scope.folds) is not tuple
        or not scope.folds
    ):
        return False
    prior = None
    seen = set()
    for fold in scope.folds:
        if (
            type(fold) is not FoldScope
            or type(fold.fold) is not int
            or fold.fold < 0
            or fold.fold in seen
            or type(fold.start_ns) is not int
            or type(fold.end_ns) is not int
            or fold.start_ns % HOUR_NS != 0
            or fold.end_ns % HOUR_NS != 0
            or not -(2**63) < fold.start_ns < fold.end_ns < 2**63
            or (prior is not None and prior > fold.start_ns)
        ):
            return False
        prior = fold.end_ns
        seen.add(fold.fold)
    return True


class Audit[T]:
    """One invocation's checks. FAIL takes precedence over INCOMPLETE."""

    def __init__(
        self,
        binding: VerificationBinding[T],
        verifier_id: str,
        required_sources: frozenset[str],
    ) -> None:
        if type(binding) is not VerificationBinding or type(binding.scope) is not VerificationScope:
            raise ValueError("Expected a typed C16 verification binding and scope")
        self._checks: list[Check] = []
        self._binding = binding
        self._verifier_id = verifier_id
        self._observed_sha: str | None = None
        self.require("scope.schema", _scope_valid(binding.scope))
        self.require(
            "scope.source_availability",
            binding.scope.source_availability == "SYNTHETIC_VERIFIED",
            "Expected an explicitly verified synthetic source scope",
            status="INCOMPLETE",
        )
        self._expected = self._pins("expected", binding.expected_sources, required_sources)
        self._actual = self._pins("actual", binding.actual_sources, required_sources)
        if self._expected and self._actual:
            a, b = dict(self._expected), dict(self._actual)
            differences = sorted(k for k in a.keys() & b.keys() if a[k] != b[k])
            self.require("custody.source_hashes", not differences, ", ".join(differences))
            self.require(
                "custody.source_population",
                a.keys() == b.keys(),
                "Source receipt keys differ",
                status="INCOMPLETE",
            )
        self.require(
            "custody.payload_pin_present",
            binding.expected_payload_sha256 is not None,
            status="INCOMPLETE",
        )
        if binding.expected_payload_sha256 is not None:
            self.require("custody.payload_pin_schema", is_sha256(binding.expected_payload_sha256))
        self.require("binding.evidence", binding.evidence is not None, status="INCOMPLETE")

    def _pins(self, label: str, raw: SourcePins | None, required: frozenset[str]) -> SourcePins:
        self.require(f"custody.{label}_present", raw is not None, status="INCOMPLETE")
        if raw is None:
            return ()
        valid = type(raw) is tuple and all(
            type(pair) is tuple
            and len(pair) == 2
            and isinstance(pair[0], str)
            and bool(pair[0])
            and is_sha256(pair[1])
            for pair in raw
        )
        if not self.require(f"custody.{label}_schema", valid):
            return ()
        entries = dict(raw)
        self.require(f"custody.{label}_unique", len(entries) == len(raw))
        missing = required - entries.keys()
        self.require(
            f"custody.{label}_required",
            not missing,
            ", ".join(sorted(missing)),
            status="INCOMPLETE",
        )
        return tuple(sorted(raw))

    @property
    def ready(self) -> bool:
        return all(check.status == "PASS" for check in self._checks)

    def require(
        self,
        name: str,
        valid: bool,
        detail: str = "",
        status: Status = "FAIL",
        *,
        compared: int = 0,
        max_absolute_error: float | None = None,
        tolerance: float | None = None,
    ) -> bool:
        self._checks.append(
            Check(
                name, "PASS" if valid else status, detail, compared, max_absolute_error, tolerance
            )
        )
        return valid

    def payload(self, computed_digest: str) -> bool:
        self._observed_sha = computed_digest
        return self.require(
            "custody.logical_payload",
            computed_digest == self._binding.expected_payload_sha256,
            "Independent logical digest comparison",
        )

    def source(self, name: str) -> str | None:
        return dict(self._expected).get(name)

    def report(
        self,
        counts: dict[str, int] | None = None,
        funding: str = "NOT_APPLICABLE",
    ) -> VerificationReport:
        states = {check.status for check in self._checks}
        disposition: Status = (
            "FAIL" if "FAIL" in states else ("INCOMPLETE" if "INCOMPLETE" in states else "PASS")
        )
        return VerificationReport(
            self._verifier_id,
            self._binding.scope,
            self._expected,
            self._actual,
            self._binding.expected_payload_sha256,
            self._observed_sha,
            tuple(self._checks),
            tuple(sorted((counts or {}).items())),
            funding,
            disposition,
        )
