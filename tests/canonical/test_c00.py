import hashlib
import json
from dataclasses import asdict, fields, replace
from typing import cast

import pytest

from crypto_quant.provenance.contracts import (
    ArtifactBinding,
    ArtifactBindingV1,
    binding_id,
    validate_binding,
)


def fixture(**changes):
    data = dict(
        schema_version=1,
        experiment_id="SYNTHETIC",
        source_kind="GIT_BLOB",
        source_commit="a" * 40,
        source_path="synthetic/źródło.py",
        blob="b" * 40,
        source_sha256="c" * 64,
        container=None,
        member=None,
        unit="source_bytes",
        verification_status="VERIFIED",
        accessibility="ACCESSIBLE",
        feature_schema_id=None,
        sequence_id=None,
        trainer_id=None,
        checkpoint_sha256=None,
        oof_sha256=None,
        accounting_id=None,
        period_id="SYNTHETIC_PERIOD",
    )
    return ArtifactBindingV1(**(data | changes))


def test_binding_roundtrip():
    original = fixture()
    assert ArtifactBinding is ArtifactBindingV1
    assert validate_binding(original) is None
    restored = ArtifactBindingV1(**json.loads(json.dumps(asdict(original))))
    assert restored == original
    assert binding_id(restored) == binding_id(original)
    zipped = fixture(
        source_kind="ZIP_MEMBER", container="sources/export.zip", member="run/source.py"
    )
    assert validate_binding(zipped) is None
    assert binding_id(zipped) != binding_id(original)
    assert len(fields(original)) == 19
    for unit in ["source_bytes", "dimensionless", "fraction", "percent", "currency"]:
        validate_binding(replace(original, unit=unit))
    validate_binding(
        fixture(verification_status="UNVERIFIED", accessibility="UNKNOWN", source_sha256=None)
    )
    with pytest.raises((TypeError, ValueError)):
        ArtifactBindingV1(**(asdict(original) | {"unexpected": 1}))
    for field in asdict(original):
        data = asdict(original)
        del data[field]
        with pytest.raises((TypeError, ValueError)):
            ArtifactBindingV1(**data)


def test_identity_canonical_order():
    binding = fixture()
    reverse = ArtifactBindingV1(**dict(reversed(list(asdict(binding).items()))))
    raw = json.dumps(
        asdict(binding), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    expected = "sha256:" + hashlib.sha256(raw).hexdigest()
    assert binding_id(binding) == expected == binding_id(reverse)
    assert binding_id(binding) != "sha256:" + hashlib.sha256(raw + b"\n").hexdigest()
    assert binding_id(binding) == binding_id(binding)


def test_identity_changes_unit_period_hash():
    original = fixture()
    variants = [
        dict(unit="fraction"),
        dict(unit="percent"),
        dict(period_id="OTHER"),
        dict(source_sha256="d" * 64),
        dict(blob="e" * 40),
        dict(source_commit="f" * 40),
        dict(source_path="other.py"),
    ]
    ids = [binding_id(replace(original, **v)) for v in variants]
    assert len(set(ids + [binding_id(original)])) == len(variants) + 1


@pytest.mark.parametrize(
    "changes",
    [
        {"accessibility": "INACCESSIBLE"},
        {"accessibility": "MISSING"},
        {"accessibility": "UNKNOWN"},
        {"source_sha256": None},
        {"source_sha256": "f" * 63},
        {"verification_status": "PASS"},
    ],
)
def test_reject_invalid_verification(changes):
    binding = fixture(**changes)
    with pytest.raises(ValueError):
        validate_binding(binding)
    with pytest.raises(ValueError):
        binding_id(binding)


@pytest.mark.parametrize(
    "changes",
    [
        {"source_commit": "A" * 40},
        {"blob": "g" * 40},
        {"blob": "a" * 39},
        {"source_commit": None},
        {"source_commit": 1},
        {"source_sha256": "A" * 64},
        {"checkpoint_sha256": "z" * 64},
        {"oof_sha256": 42},
        {"schema_version": True},
        {"schema_version": 2},
        {"schema_version": 1.0},
        {"experiment_id": ""},
        {"period_id": None},
        {"period_id": 1},
        {"trainer_id": []},
        {"unit": "bps"},
        {"unit": 1},
        {"accessibility": "YES"},
        {"source_kind": "FILE"},
        {"container": "archive.zip"},
        {"member": "file.py"},
        {"source_kind": "ZIP_MEMBER", "container": "a.zip"},
        {"source_kind": "ZIP_MEMBER", "member": "a.py"},
        *[
            {"source_path": p}
            for p in [
                "/root.py",
                "C:/root.py",
                "C:root.py",
                "../a",
                "a/../b",
                "a/./b",
                "a//b",
                "a/",
                "",
                "a\\b",
                "a\x00b",
                "a:b",
                "a/ b",
            ]
        ],
        *[
            {"source_kind": "ZIP_MEMBER", "container": c, "member": m}
            for c, m in [
                ("../a.zip", "a.py"),
                ("a.zip", "/a.py"),
                ("a.zip", "../a.py"),
                ("C:/a.zip", "a.py"),
            ]
        ],
    ],
)
def test_reject_oid_hash_path_schema(changes):
    with pytest.raises(ValueError):
        validate_binding(fixture(**changes))
    with pytest.raises(ValueError):
        binding_id(fixture(**changes))
    with pytest.raises(ValueError):
        validate_binding(cast(ArtifactBindingV1, asdict(fixture())))
