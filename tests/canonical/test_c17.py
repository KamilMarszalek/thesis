import builtins
import importlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from crypto_quant.historical.catalog.contracts import HistoricalBinding, lookup_state
from crypto_quant.provenance.contracts import binding_id, validate_binding

CATALOG = Path(__file__).parents[2] / "src/crypto_quant/historical/catalog/catalog.json"
EXPECTED = {
    "WT00": [
        "facb27e50507477d9ebc1cd2672c61c3d079e604",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "1f14f86330d8842f0f29940500efd55d78e8d98a",
        False,
    ],
    "WT01": [
        "68c1c0d989db78ac3ecd6fed077c419149348ce2",
        "bef4435029975dbcd067d25157cc644a5e4880d9",
        "31c5079c3b49eb869e4b572c478f958f17f6cf22",
        False,
    ],
    "WT02": [
        "5a6bead56d29e23efe633df4d4b990e68cedfb9c",
        "38bc8a06f2b1761c54db337c92ceabcf32e7a267",
        "2c60f0bd71313f4a05b07138f20d715b48bfa24e",
        True,
    ],
    "WT03": [
        "3645be23410af311f9da1be894a7e3ae0999aa61",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "9b3f5994021b6499212025c571eee706a0132ea0",
        False,
    ],
    "WT04": [
        "0dca443e37c936401334d784bc7db004952632c5",
        "275cd11f9997dc88d1d8e77f6bfbe3c049ae0133",
        "09eb5fa8d7799d209c7cd3846743bcd0f35573d6",
        True,
    ],
    "WT05": [
        "0b127a3201443819bb57d306e226f1d1dbc4494d",
        "332dad9ed03a9f53a0fc74184033c6888e300315",
        "797b5cc2aebc9547ccc8ff06d9143b2d15ee27cb",
        True,
    ],
    "WT06": [
        "4727fbc0cc760f8ee801b232a600f78694d6a6f8",
        "9a11dbc8f66ccda555dcd78dbff13516070bcf71",
        "00041ad322669c1a9119dcc255215f97bea55c18",
        True,
    ],
    "WT07": [
        "36ad1a38b53862c56cc18feda7d877997c9273aa",
        "553f22da5a0fe64852e98b85c3a5949222cb30d8",
        "8879f5112ae75075c83553e24bb60587a0398564",
        True,
    ],
    "WT08": [
        "3650809904621aa3f7e37bd95efeaa880bf9ceab",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "46b08aec9dcf6aa4bd01dfa456a64b8ac41c0777",
        False,
    ],
    "WT09": [
        "834d1c570436db7e5e79f867fde5091e33ca6b25",
        "2d4660b41abc235c23496a0a0929e044a1817632",
        "e835991419055a38655b73a817e04d2f38cf9025",
        True,
    ],
    "WT10": [
        "bf5665aa88428b9f18690d71125899eb6c9ab312",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "e48d32bf846ca1159c36633980923fc8ac394255",
        False,
    ],
    "WT11": [
        "78dd6058dd3c7abd73d2c782a51eea10cc86db69",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "2855a381b5b1759d1cf26a1eb0cdb32f89338634",
        False,
    ],
    "WT12": [
        "021582670f8eaa107c3e8eaec54ebce4ae1c67b8",
        "b99e5e65cf747bafffcbf38b195b1d69665faeba",
        "d539d9772f516ef7d96c2e6ead1d52cf070910b4",
        True,
    ],
    "WT13": [
        "9168e1202c07e97b730fd3614ad63de06f57581e",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "2f4e630df5e69e9505f41bae4f47b8dd4e04df29",
        False,
    ],
    "WT14": [
        "eb3bb718370ad3ec930bde4f750f6fc01281d2fa",
        "cc3bff72071c4b80cb06723a8feda4a721f0e4fe",
        "4debe6c617e71b4cc88de93d5faa4e753815f870",
        True,
    ],
    "WT15": [
        "b6178c93cfacb18507fc45aa6208d0013b7ed77b",
        "cb840a571fb86b38209bbe8a903f3a4cc7d983b2",
        "3f706a821f236f89dbecbc5043c23a81e71f7f89",
        True,
    ],
    "WT16": [
        "68494c46df8affb8049fa7d4d7debbd352566728",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "e49bf3932882b0bcc10c0241957183e407700d0e",
        False,
    ],
    "WT17": [
        "5352d6ea9d1b9142c4e773c59bb405698772a44c",
        "fc035a9c461f395145578e93049b1b677b65f7e1",
        "3a65534f69ffcc60f4a26345baeb6857f12cecc8",
        True,
    ],
    "WT18": [
        "a6ff89582fc3a6f4a97db7d46f0b27c1343efe8e",
        "86d3f7a29a8c8945188d5670e7bc8d39667223c4",
        "8911f8d628b45a7b39b7be41c57bb145392b8462",
        True,
    ],
    "WT19": [
        "afaba815e0e0750b540990d6060549c35f6d2b74",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "1e7fdf0a93c15e47885008539b305a4f60c7d7a2",
        False,
    ],
    "WT20": [
        "aebeb1691308b48c9888c436eb92c417ced31be2",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "0315408b319c6f754d18165f3f25eed206325992",
        False,
    ],
    "WT21": [
        "76f857bfc0d28927dbf8c54eea3f902a60e9036a",
        "3398549ee3385a412550e76fce0abe760287676d",
        "937a487f5bc4f3d792ddaf3d13d7680b04a94477",
        True,
    ],
    "WT22": [
        "5543640356fb01fa3a93f963a8e0588e988fa7e8",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "e6c20b7d0dc9e3793c3d8bb9bf11ee87f2aa3508",
        False,
    ],
    "WT23": [
        "21d52275d442a8dbfa02216b77250de20f8b7992",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "34103750b155068dd6a2065e0c221e9fd96f00a6",
        False,
    ],
    "WT24": [
        "1d2898d57911fdfb031cf39de7ce6a40cc6ef836",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "183d78fbcf9fdcc1b544ea89bfaa0e519ce14b0e",
        False,
    ],
    "WT25": [
        "e008e7f31a3be571d89c29d641593d8cfc9715f7",
        "d9bc821358d911f0dce3b440c423ea5e2375856e",
        "b640eff50b6c4300ed178d019839791199839503",
        False,
    ],
}
PACKAGES = {
    "SP_34b55b03516573da",
    "SP_3c57049390ecd11a",
    "SP_550a19b500d4232b",
    "SP_68706dbb30d74cce",
    "SP_72a51abe526e6663",
    "SP_72ed698db84ad52a",
    "SP_8bf52ec48226078b",
    "SP_f76f7ba7c50f7e9d",
}


def synthetic_catalog():
    record = dict(
        state_id="WT00",
        experiment_label="SYNTHETIC",
        ref="refs/heads/archive/synthetic",
        commit="a" * 40,
        parent="b" * 40,
        tree="c" * 40,
        source_paths=[],
        artifact_bindings=[],
        status={"empty_diff": False},
        security="SYNTHETIC_ONLY",
    )
    return dict(schema_version=1, worktrees=[record], packages=[])


def test_catalog_all26and8():
    original = CATALOG.read_bytes()
    data = json.loads(original)
    assert data["schema_version"] == 1
    assert len(data["worktrees"]) == 26 and len(data["packages"]) == 8
    assert {r["state_id"] for r in data["worktrees"]} == set(EXPECTED)
    assert {r["package_id"] for r in data["packages"]} == PACKAGES
    empty = []
    for state_id, expected in EXPECTED.items():
        record = lookup_state(state_id, CATALOG)
        assert isinstance(record, HistoricalBinding)
        assert [record.commit, record.parent, record.tree, record.status["empty_diff"]] == expected
        assert record.ref.startswith("refs/heads/archive/research/")
        assert record.experiment_label and record.security
        if record.status["empty_diff"]:
            empty.append(state_id)
        for binding in record.artifact_bindings:
            validate_binding(binding)
            assert binding.source_commit == record.commit
            assert binding_id(binding).startswith("sha256:")
    assert len(empty) == 12
    for package_id in PACKAGES:
        record = lookup_state(package_id, CATALOG)
        assert record.commit == "0e3743f99a02fbda36ac06b163f5a08168dc3d5a"
        assert record.parent == "bef4435029975dbcd067d25157cc644a5e4880d9"
        assert record.status["original_scientific_parent"] is None
        assert record.status["payload_accessibility"] == "UNKNOWN"
        assert record.status["payload_verification"] == "UNVERIFIED"
        assert record.artifact_bindings
        for binding in record.artifact_bindings:
            validate_binding(binding)
    assert CATALOG.read_bytes() == original


def test_catalog_duplicate_unknown(tmp_path):
    path = tmp_path / "catalog.json"
    data = synthetic_catalog()
    # Repeated descriptive labels are explicitly legitimate.
    data["worktrees"].append(data["worktrees"][0] | {"state_id": "WT01"})
    path.write_text(json.dumps(data))
    assert lookup_state("WT01", path).experiment_label == "SYNTHETIC"
    with pytest.raises(KeyError):
        lookup_state("WT02", path)
    mutations = [
        data | {"worktrees": data["worktrees"] * 2},
        data | {"schema_version": True},
        data | {"schema_version": 2},
        data | {"extra": 1},
        data | {"packages": {}},
        data | {"worktrees": [data["worktrees"][0] | {"ref": "main"}]},
        data | {"worktrees": [data["worktrees"][0] | {"commit": "A" * 40}]},
        data | {"worktrees": [data["worktrees"][0] | {"source_paths": ["../source.py"]}]},
        data | {"worktrees": [data["worktrees"][0] | {"extra": 1}]},
        data | {"worktrees": [data["worktrees"][0] | {"artifact_bindings": [{}]}]},
        data | {"packages": [dict(data["worktrees"][0], package_id="SP_" + "a" * 16)]},
    ]
    package = dict(data["worktrees"][0])
    del package["state_id"]
    package["package_id"] = "SP_" + "a" * 16
    mutations.append(data | {"packages": [package, package]})
    for invalid in mutations:
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            lookup_state("WT00", path)
    path.write_text('{"schema_version":1,"schema_version":1,"worktrees":[],"packages":[]}')
    with pytest.raises(ValueError):
        lookup_state("WT00", path)
    with pytest.raises(FileNotFoundError):
        lookup_state("WT00", tmp_path / "absent.json")


def test_imports_no_side_effects(tmp_path, monkeypatch):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(synthetic_catalog()))
    original = path.read_bytes()
    modules = [
        "crypto_quant",
        "crypto_quant.provenance",
        "crypto_quant.provenance.contracts",
        "crypto_quant.historical",
        "crypto_quant.historical.catalog",
        "crypto_quant.historical.catalog.contracts",
    ]
    for name in reversed(modules):
        monkeypatch.delitem(sys.modules, name, raising=False)
    active = True
    phase = "import"
    blocked = []
    reads = []

    def audit(event, args):
        if not active:
            return
        forbidden = event.startswith(
            ("socket.", "subprocess.", "os.spawn", "os.exec")
        ) or event in {
            "os.system",
            "os.remove",
            "os.rename",
            "os.mkdir",
            "os.rmdir",
            "os.chmod",
            "os.link",
            "os.symlink",
        }
        if event == "open":
            name, mode, flags = args
            forbidden |= bool(
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            )
            if not forbidden:
                reads.append((phase, str(name)))
                if phase == "binding" or (phase == "lookup" and Path(name) != path):
                    forbidden = True
        if forbidden:
            blocked.append(event)
            raise AssertionError("Forbidden side effect: " + event)

    # The hook is scoped by an explicit active flag; exceptions are never swallowed.
    sys.addaudithook(audit)
    import_original = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name.split(".")[0] not in {"research", "torch", "requests"}
        return import_original(name, *args, **kwargs)

    def denied(*args, **kwargs):
        raise AssertionError("Network/subprocess call")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(socket, "socket", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(os, "system", denied)
    try:
        loaded = {name: importlib.import_module(name) for name in modules}
        phase = "lookup"
        record = loaded[modules[-1]].lookup_state("WT00", path)
        assert record.state_id == "WT00"
        phase = "binding"
        provenance = loaded["crypto_quant.provenance.contracts"]
        data = dict(
            schema_version=1,
            experiment_id="SYNTHETIC",
            source_kind="GIT_BLOB",
            source_commit="a" * 40,
            source_path="a.py",
            blob="b" * 40,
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
            period_id="SYNTHETIC",
        )
        binding = provenance.ArtifactBindingV1(**data)
        provenance.validate_binding(binding)
        assert provenance.binding_id(binding) == provenance.binding_id(binding)
    finally:
        active = False
    assert not blocked
    assert [name for part, name in reads if part == "lookup"] == [str(path)]
    assert not [name for part, name in reads if part == "binding"]
    assert path.read_bytes() == original


def test_wheel_catalog_resource():
    """Offline distribution regression; supply a locally built wheel fixture."""
    import hashlib
    import zipfile

    wheel = os.environ.get("W0_TEST_WHEEL")
    if wheel is None:
        pytest.skip("Requires explicit offline W0_TEST_WHEEL fixture")
    assert wheel is not None
    with zipfile.ZipFile(wheel) as archive:
        assert "crypto_quant/historical/catalog/catalog.json" in archive.namelist()
        payload = archive.read("crypto_quant/historical/catalog/catalog.json")
        assert payload == CATALOG.read_bytes()
        assert hashlib.sha256(payload).digest() == hashlib.sha256(CATALOG.read_bytes()).digest()
        for member in [
            "crypto_quant/__init__.py",
            "crypto_quant/provenance/__init__.py",
            "crypto_quant/provenance/contracts.py",
            "crypto_quant/historical/__init__.py",
            "crypto_quant/historical/catalog/__init__.py",
            "crypto_quant/historical/catalog/contracts.py",
        ]:
            assert member in archive.namelist()


def test_installed_catalog_resource(tmp_path):
    """Verify explicit-path lookup from an isolated local wheel installation."""
    import hashlib

    target = os.environ.get("W0_INSTALLED_TARGET")
    if target is None:
        pytest.skip("Requires explicit offline W0_INSTALLED_TARGET fixture")
    assert target is not None
    script = r"""
import hashlib, importlib.resources, json, os, pathlib, sys
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
def guard(event,args):
    forbidden = {"os.system", "os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.chmod"}
    if event.startswith(("socket.", "subprocess.")) or event in forbidden:
        raise AssertionError("Unexpected side effect: "+event)
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    if event == "open" and args[2] & write_flags:
        raise AssertionError("Unexpected filesystem write")
    if event == "import" and args[0].split(".")[0] in {"research","torch","requests"}:
        raise AssertionError("Historical/pipeline import")
sys.addaudithook(guard)
import crypto_quant
import crypto_quant.provenance.contracts as c00
import crypto_quant.historical.catalog.contracts as c17
for module in [crypto_quant,c00,c17]:
    assert pathlib.Path(module.__file__).resolve().is_relative_to(root),module.__file__
resource=importlib.resources.files("crypto_quant.historical.catalog").joinpath("catalog.json")
with importlib.resources.as_file(resource) as catalog:
    before=catalog.read_bytes()
    assert hashlib.sha256(before).hexdigest()==sys.argv[2]
    data=json.loads(before)
    assert len(data["worktrees"])==26 and len(data["packages"])==8
    assert sum(r["status"]["empty_diff"] for r in data["worktrees"])==12
    assert c17.lookup_state("WT00",catalog).state_id=="WT00"
    assert c17.lookup_state("SP_550a19b500d4232b",catalog).state_id=="SP_550a19b500d4232b"
    try:c17.lookup_state("UNKNOWN",catalog)
    except KeyError:pass
    else:raise AssertionError("Expected KeyError")
    try:c17.lookup_state(123,catalog)
    except ValueError:pass
    else:raise AssertionError("Expected ValueError")
    assert catalog.read_bytes()==before
print(json.dumps({
    "status": "PASS", "module_paths": [m.__file__ for m in [crypto_quant, c00, c17]],
    "catalog_sha256": sys.argv[2], "worktrees": 26, "packages": 8,
    "empty_diff": 12, "network_subprocess_writes": 0,
}))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            script,
            target,
            hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(result.stdout)
    assert data["status"] == "PASS" and data["network_subprocess_writes"] == 0
    print(result.stdout)
