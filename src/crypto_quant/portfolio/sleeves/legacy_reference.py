"""Frozen desired books for retrospective SP550 verification."""

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

LEGACY_TIE_POLICY_ID = "SP550_B1_LEGACY_FOLD_WIDE_TIES_V1"
_FROZEN_SHA256 = {
    "B1_STANDALONE_XSEC_w0.npz": "c8df0706dc750c6684a3a1da9c370f5824b3fc7223c757ef73d866c790dcd992",
    "B1_STANDALONE_XSEC_w1.npz": "672cae5d8d82615c69040abdb7046091b5b36d4df6856d79eb9143760a86bbeb",
    "B1_STANDALONE_XSEC_w2.npz": "8b71e670daca63516f53b426ac24f1fb280bdcc60a5d392f20ef748f8ca2c3ef",
    "B1_STANDALONE_XSEC_w3.npz": "7f4454d8451076b5f9487ce1ed877cd3a3cb2af947b3210948933d4223a9f2c5",
    "B1_STANDALONE_XSEC_w4.npz": "3a8a3b435b8bb19baa928431b3de0a90d1ecd31583d775f5f5b3e8231406f844",
    "B1_STANDALONE_XSEC_w5.npz": "4c5cf1e7662ce4f61f43928a4138dea1bf7e3e16daac4b07a42c114ab0892cb0",
    "B1_XSEC_B3_w0.npz": "fe1606b1d152508eb31b44a94c3b8d4b150d66b84fdf47b571337d27d4849f03",
    "B1_XSEC_B3_w1.npz": "490b2cfae6762c1393c5dac9c11392ef1b1e997a4a582f3b1fa55588feda2592",
    "B1_XSEC_B3_w2.npz": "623ecb9488b0a045e47dd21f7f460583d5d1f017469d85cfaa9bf9a658ef201f",
    "B1_XSEC_B3_w3.npz": "c41abfbaaf920761aa64d6b2f6959d56d3b43919d614dd16e9ad928b78ed8a76",
    "B1_XSEC_B3_w4.npz": "8807d65b176d33edb084dc066b5c7157db9b6ceb143ac3a6b6f89fc9ab678606",
    "B1_XSEC_B3_w5.npz": "8edc39780fc4d9c80f93f264eb7771f17afbec3efd88effb75e0d462dbcf893e",
}


@dataclass(frozen=True, slots=True)
class LegacyDesiredReference:
    policy_id: ClassVar[str] = LEGACY_TIE_POLICY_ID
    grid_ns: np.ndarray
    symbols: np.ndarray
    desired: np.ndarray


def read_retrospective_desired_reference(path: Path) -> LegacyDesiredReference:
    """Read just the authenticated frozen target arrays, for retrospective comparison."""
    expected = _FROZEN_SHA256.get(path.name)
    if expected is None:
        raise ValueError("Unknown frozen SP550 desired reference")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Invalid frozen SP550 desired reference digest")
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        return LegacyDesiredReference(arrays["grid_ns"], arrays["symbols"], arrays["desired"])
