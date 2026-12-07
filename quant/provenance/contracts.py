"""Portable supplied-evidence contracts; no artifact access or authentication."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from typing import Literal


@dataclass(frozen=True, slots=True)
class ArtifactBindingV1:
    schema_version: int
    experiment_id: str
    source_kind: Literal["GIT_BLOB", "ZIP_MEMBER"]
    source_commit: str
    source_path: str
    blob: str
    source_sha256: str | None
    container: str | None
    member: str | None
    unit: str
    verification_status: Literal["UNVERIFIED", "VERIFIED"]
    accessibility: Literal["ACCESSIBLE", "INACCESSIBLE", "MISSING", "UNKNOWN"]
    feature_schema_id: str | None
    sequence_id: str | None
    trainer_id: str | None
    checkpoint_sha256: str | None
    oof_sha256: str | None
    accounting_id: str | None
    period_id: str


ArtifactBinding = ArtifactBindingV1


def _portable_path(value: str) -> None:
    if (
        not value
        or "\\" in value
        or ":" in value
        or any(ord(c) < 32 or ord(c) == 127 for c in value)
        or any(s in {"", ".", ".."} or s != s.strip() or s.endswith(".") for s in value.split("/"))
    ):
        raise ValueError("Expected an unambiguous relative POSIX path")


def validate_binding(binding: ArtifactBinding) -> None:
    """Validate shape and supplied claims, never authenticate historical bytes.

    VERIFIED is a binder assertion: this pure function cannot prove availability
    or compare source bytes with the asserted hash.
    """
    if type(binding) is not ArtifactBindingV1:
        raise ValueError("Expected exactly ArtifactBindingV1")
    optional = {
        "source_sha256",
        "container",
        "member",
        "feature_schema_id",
        "sequence_id",
        "trainer_id",
        "checkpoint_sha256",
        "oof_sha256",
        "accounting_id",
    }
    for field in fields(binding):
        value = getattr(binding, field.name)
        if field.name == "schema_version":
            if type(value) is not int or value != 1:
                raise ValueError("Unsupported schema_version")
        elif value is None and field.name in optional:
            continue
        elif type(value) is not str or not value:
            raise ValueError(f"Invalid string field: {field.name}")
    for name in ("source_commit", "blob"):
        if re.fullmatch("[0-9a-f]{40}", getattr(binding, name)) is None:
            raise ValueError(f"Invalid Git SHA1: {name}")
    for name in ("source_sha256", "checkpoint_sha256", "oof_sha256"):
        value = getattr(binding, name)
        if value is not None and re.fullmatch("[0-9a-f]{64}", value) is None:
            raise ValueError(f"Invalid SHA256: {name}")
    if binding.unit not in {"source_bytes", "dimensionless", "fraction", "percent", "currency"}:
        raise ValueError("Unknown unit")
    if binding.verification_status not in {"UNVERIFIED", "VERIFIED"}:
        raise ValueError("Invalid verification_status")
    if binding.accessibility not in {"ACCESSIBLE", "INACCESSIBLE", "MISSING", "UNKNOWN"}:
        raise ValueError("Invalid accessibility")
    if binding.verification_status == "VERIFIED" and (
        binding.accessibility != "ACCESSIBLE" or binding.source_sha256 is None
    ):
        raise ValueError("VERIFIED requires ACCESSIBLE and a source SHA256")
    _portable_path(binding.source_path)
    if binding.source_kind == "GIT_BLOB":
        if binding.container is not None or binding.member is not None:
            raise ValueError("GIT_BLOB cannot have container/member")
    elif binding.source_kind == "ZIP_MEMBER":
        if binding.container is None or binding.member is None:
            raise ValueError("ZIP_MEMBER requires container and member")
        _portable_path(binding.container)
        _portable_path(binding.member)
    else:
        raise ValueError("Invalid source_kind")


def canonical_metadata_bytes(value: dict) -> bytes:
    """Canonical UTF-8 JSON used for versioned provenance identities."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def binding_id(binding: ArtifactBinding) -> str:
    """SHA256 of validated canonical UTF-8 JSON, without a trailing newline."""
    validate_binding(binding)
    return "sha256:" + hashlib.sha256(canonical_metadata_bytes(asdict(binding))).hexdigest()
