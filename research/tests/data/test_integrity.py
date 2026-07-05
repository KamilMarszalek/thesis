import hashlib

import pytest

from research.data import integrity

HELLO_SHA256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


class _FakeResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        pass


def _patch_checksum_response(monkeypatch, text: str) -> None:
    monkeypatch.setattr(integrity.requests, "get", lambda url, timeout: _FakeResponse(text))


class TestIsSha256Hex:
    def test_accepts_64_hex_characters(self):
        assert integrity.is_sha256_hex(HELLO_SHA256)

    def test_rejects_wrong_length(self):
        assert not integrity.is_sha256_hex("abc123")

    def test_rejects_non_hex_characters(self):
        assert not integrity.is_sha256_hex("g" * 64)


class TestCalcHash:
    def test_matches_hashlib_digest(self, tmp_path):
        path = tmp_path / "file.bin"
        path.write_bytes(b"hello")

        assert integrity.calc_hash(path) == HELLO_SHA256

    def test_chunked_read_produces_same_hash(self, tmp_path):
        payload = b"x" * (1024 * 10)
        path = tmp_path / "file.bin"
        path.write_bytes(payload)

        assert integrity.calc_hash(path, chunk_size=8) == hashlib.sha256(payload).hexdigest()


class TestFetchExpectedChecksum:
    def test_extracts_hash_from_checksum_line(self, monkeypatch):
        _patch_checksum_response(monkeypatch, f"{HELLO_SHA256}  BTCUSDT-1h-2024-03.zip\n")

        assert integrity.fetch_expected_checksum("http://x") == HELLO_SHA256

    def test_raises_on_invalid_hex(self, monkeypatch):
        _patch_checksum_response(monkeypatch, "not-a-valid-hash  file.zip\n")

        with pytest.raises(ValueError, match="not valid HEX"):
            integrity.fetch_expected_checksum("http://x")


class TestVerifyChecksum:
    def test_matches_case_insensitively(self, monkeypatch):
        _patch_checksum_response(monkeypatch, f"{HELLO_SHA256}  file.zip")

        assert integrity.verify_checksum(HELLO_SHA256.upper(), "http://x")

    def test_returns_false_on_mismatch(self, monkeypatch):
        _patch_checksum_response(monkeypatch, f"{'a' * 64}  file.zip")

        assert not integrity.verify_checksum(HELLO_SHA256, "http://x")


class TestFileExistsAndHasValidChecksum:
    def test_false_when_file_missing(self, tmp_path, monkeypatch):
        _patch_checksum_response(monkeypatch, f"{HELLO_SHA256}  file.zip")

        assert not integrity.file_exists_and_has_valid_checksum(
            tmp_path / "missing.bin", "http://x"
        )

    def test_true_when_file_present_and_checksum_matches(self, tmp_path, monkeypatch):
        path = tmp_path / "file.bin"
        path.write_bytes(b"hello")
        _patch_checksum_response(monkeypatch, f"{HELLO_SHA256}  file.zip")

        assert integrity.file_exists_and_has_valid_checksum(path, "http://x")
