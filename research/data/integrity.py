import hashlib
import re
from functools import partial
from pathlib import Path

import requests

from research.data.constants import TIMEOUT

HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
DEFAULT_CHUNK_SIZE = 1024 * 1024


def is_sha256_hex(s: str) -> bool:
    return bool(HEX_RE.fullmatch(s))


def calc_hash(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    computed_hash = hashlib.sha256()

    with path.open("rb") as file_handle:
        for chunk in iter(partial(file_handle.read, chunk_size), b""):
            computed_hash.update(chunk)

    return computed_hash.hexdigest()


def fetch_expected_checksum(checksum_url: str) -> str:
    resp = requests.get(checksum_url, timeout=TIMEOUT)
    resp.raise_for_status()
    valid_checksum = resp.text.split()[0].strip()
    if not is_sha256_hex(valid_checksum):
        raise ValueError("Retrieved checksum is not valid HEX format")
    return valid_checksum


def verify_checksum(computed_hash: str, checksum_url: str) -> bool:
    valid_checksum = fetch_expected_checksum(checksum_url)
    return valid_checksum.lower() == computed_hash.lower()


def verify_file_checksum(path: Path, checksum_url: str) -> bool:
    return verify_checksum(calc_hash(path), checksum_url)


def file_exists_and_has_valid_checksum(path: Path, checksum_url: str) -> bool:
    return path.exists() and verify_file_checksum(path, checksum_url)
