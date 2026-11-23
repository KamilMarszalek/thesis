"""Explicit read-only catalog lookup; never execute historical research code."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from crypto_quant.provenance.contracts import ArtifactBinding, ArtifactBindingV1, validate_binding


@dataclass(frozen=True, slots=True)
class HistoricalBinding:
    state_id: str
    experiment_label: str
    ref: str
    commit: str
    parent: str | None
    tree: str
    source_paths: tuple[str, ...]
    artifact_bindings: tuple[ArtifactBinding, ...]
    status: dict
    security: str


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _record(raw: dict, identifier: str) -> HistoricalBinding:
    keys = {
        identifier,
        "experiment_label",
        "ref",
        "commit",
        "parent",
        "tree",
        "source_paths",
        "artifact_bindings",
        "status",
        "security",
    }
    if type(raw) is not dict or set(raw) != keys:
        raise ValueError("Invalid historical record fields")
    pattern = r"WT(?:0[0-9]|1[0-9]|2[0-5])" if identifier == "state_id" else r"SP_[0-9a-f]{16}"
    if type(raw[identifier]) is not str or re.fullmatch(pattern, raw[identifier]) is None:
        raise ValueError("Invalid historical identifier")
    for key in ("experiment_label", "ref", "security"):
        if type(raw[key]) is not str or not raw[key]:
            raise ValueError(f"Invalid {key}")
    ref = raw["ref"]
    if (
        not ref.startswith("refs/heads/archive/")
        or any(c in ref for c in " ~^:?*[\\")
        or ".." in ref
        or "@{" in ref
        or ref.endswith(".")
        or any(not s or s.startswith(".") or s.endswith(".lock") for s in ref.split("/"))
        or any(ord(c) < 32 or ord(c) == 127 for c in ref)
    ):
        raise ValueError("Invalid archive ref")
    for key in ("commit", "parent", "tree"):
        if key == "parent" and raw[key] is None:
            continue
        if type(raw[key]) is not str or re.fullmatch("[0-9a-f]{40}", raw[key]) is None:
            raise ValueError(f"Invalid {key}")
    if type(raw["source_paths"]) is not list or type(raw["artifact_bindings"]) is not list:
        raise ValueError("Expected source_paths/artifact_bindings lists")
    if type(raw["status"]) is not dict:
        raise ValueError("Expected status object")
    if identifier == "state_id" and type(raw["status"].get("empty_diff")) is not bool:
        raise ValueError("Historical state requires explicit boolean empty_diff marker")
    bindings = []
    for value in raw["artifact_bindings"]:
        if type(value) is not dict:
            raise ValueError("Invalid artifact binding")
        try:
            binding = ArtifactBindingV1(**value)
        except TypeError as error:
            raise ValueError("Invalid artifact binding fields") from error
        validate_binding(binding)
        if binding.source_commit != raw["commit"]:
            raise ValueError("Artifact binding belongs to a different archival commit")
        bindings.append(binding)
    # Reuse the C00 path contract with an explicit unverified synthetic envelope.
    for path in raw["source_paths"]:
        validate_binding(
            ArtifactBindingV1(
                schema_version=1,
                experiment_id=raw["experiment_label"],
                source_kind="GIT_BLOB",
                source_commit=raw["commit"],
                source_path=path,
                blob=raw["tree"],
                source_sha256=None,
                container=None,
                member=None,
                unit="source_bytes",
                verification_status="UNVERIFIED",
                accessibility="UNKNOWN",
                feature_schema_id=None,
                sequence_id=None,
                trainer_id=None,
                checkpoint_sha256=None,
                oof_sha256=None,
                accounting_id=None,
                period_id="CATALOG_PATH_ONLY",
            )
        )
    return HistoricalBinding(
        state_id=raw[identifier],
        experiment_label=raw["experiment_label"],
        ref=ref,
        commit=raw["commit"],
        parent=raw["parent"],
        tree=raw["tree"],
        source_paths=tuple(raw["source_paths"]),
        artifact_bindings=tuple(bindings),
        status=raw["status"],
        security=raw["security"],
    )


def lookup_state(state_id: str, catalog_path: Path) -> HistoricalBinding:
    """Validate the whole supplied catalog before lookup; no cache or fallback.

    Filesystem availability of external payloads is not inferred from a manifest.
    Missing files raise FileNotFoundError; malformed records raise ValueError;
    unknown historical identifiers raise KeyError. Synthetic subsets are allowed.
    """
    if type(state_id) is not str:
        raise ValueError("state_id must be a string")
    data = json.loads(catalog_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if type(data) is not dict or set(data) != {"schema_version", "worktrees", "packages"}:
        raise ValueError("Invalid catalog schema")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported catalog schema_version")
    records = {}
    for collection, identifier in (("worktrees", "state_id"), ("packages", "package_id")):
        if type(data[collection]) is not list:
            raise ValueError("Expected catalog lists")
        for raw in data[collection]:
            record = _record(raw, identifier)
            if record.state_id in records:
                raise ValueError("Duplicate historical identifier")
            records[record.state_id] = record
    return records[state_id]
