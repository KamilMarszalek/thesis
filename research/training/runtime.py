"""Explicit process initialization for deterministic research fits."""

import csv
import os
import platform
import random
import subprocess
from typing import ClassVar

import numpy as np
import torch

CUBLAS_WORKSPACE_CONFIG = ":4096:8"
CUBLAS_WORKSPACE_BYTES = 4096 * 1024 * 8
_MODE = "deterministic"


def _select_device(requested: str) -> torch.device:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Training device must be auto, cpu or cuda, got {requested!r}")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.version.hip is not None:
        raise RuntimeError("Deterministic training supports CPU and NVIDIA CUDA. Select cpu.")
    if torch.version.cuda is not None:
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA is already initialized. Start training in a fresh process.")
        inherited = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if inherited is not None and inherited != CUBLAS_WORKSPACE_CONFIG:
            raise RuntimeError(f"CUBLAS_WORKSPACE_CONFIG must be {CUBLAS_WORKSPACE_CONFIG}")
        # is_available() can initialize the driver. Set the workspace even before probing.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
        if torch.cuda.is_available():
            return torch.device("cuda")
        if inherited is None:
            del os.environ["CUBLAS_WORKSPACE_CONFIG"]
    if requested == "cuda":
        raise RuntimeError("CUDA was requested for training and is unavailable")
    return torch.device("cpu")


def _numerical_settings(device: torch.device) -> dict[str, object]:
    settings: dict[str, object] = {
        "default_dtype": str(torch.get_default_dtype()),
        "autocast": torch.is_autocast_enabled(device.type),
        "autocast_dtype": str(torch.get_autocast_dtype(device.type)),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cpu_threads": torch.get_num_threads(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
    }
    if device.type == "cuda":
        settings |= {
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "preferred_blas": str(torch.backends.cuda.preferred_blas_library()),
            "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "torch_allow_tf32_cublas_override": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
            "cublaslt_workspace_bytes": torch.backends.cuda.cublaslt_workspace_size(),
        }
    return settings


def _cuda_driver_version(uuid: str | None) -> str | None:
    """Bind a driver version only when nvidia-smi reports the selected device UUID."""
    if uuid is None:
        return None
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except OSError, subprocess.SubprocessError:
        return None
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) == 2 and row[0].lower() == f"gpu-{uuid.lower()}":
            version = row[1].strip()
            return version if version and version != "N/A" else None
    return None


class TrainingRuntime:
    """Initialize once, before building any models or iterating data loaders.

    Use a fresh process for CUDA. This class owns the process-wide deterministic
    flags and global RNG seeding. Callers own any explicitly created generators.
    """

    _active: ClassVar[TrainingRuntime | None] = None

    def __init__(self, *, seed: int = 0, device: str = "auto") -> None:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Training seed must be an integer in [0, 2**32)")
        self._seed = seed
        self._requested_device = device
        self._device = _select_device(device)
        TrainingRuntime._active = None
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if self._device.type == "cuda":
            torch.cuda.init()
            self._device = torch.device("cuda", torch.cuda.current_device())

        self._numerics = _numerical_settings(self.device)
        self._validate_settings()
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        TrainingRuntime._active = self

    @property
    def device(self) -> torch.device:
        return self._device

    def _deterministic_settings(self) -> dict[str, object]:
        return {
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        }

    def validate(self) -> None:
        if TrainingRuntime._active is not self:
            raise RuntimeError("Training runtime was superseded by another initialization")
        self._validate_settings()

    def _validate_settings(self) -> None:
        required = {
            "deterministic_algorithms": True,
            "warn_only": False,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
        }
        for key, actual in self._deterministic_settings().items():
            if actual != required[key]:
                raise RuntimeError(f"Deterministic training requires {key}={required[key]}")
        if self.device.type == "cuda":
            if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG:
                raise RuntimeError(f"CUBLAS_WORKSPACE_CONFIG must be {CUBLAS_WORKSPACE_CONFIG}")
            if torch.backends.cuda.cublas_workspace_size() != CUBLAS_WORKSPACE_BYTES:
                raise RuntimeError("Effective cuBLAS workspace size conflicts with :4096:8")
        for key, actual in _numerical_settings(self.device).items():
            if actual != self._numerics[key]:
                raise RuntimeError(
                    f"Training numerical setting changed after initialization: {key}"
                )

    def receipt(self) -> dict[str, object]:
        """Return JSON-compatible observations for the initialized process."""
        self.validate()
        device: dict[str, object] = {"torch_device": str(self.device)}
        settings = self._deterministic_settings() | self._numerics
        cudnn_version = None
        driver_version = None
        if self.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.device)
            uuid = getattr(properties, "uuid", None)
            uuid_str = str(uuid) if uuid is not None else None
            device |= {
                "name": properties.name,
                "uuid": uuid_str,
                "compute_capability": [properties.major, properties.minor],
            }
            settings |= {
                "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "cublas_workspace_bytes": torch.backends.cuda.cublas_workspace_size(),
            }
            cudnn_version = torch.backends.cudnn.version()
            driver_version = _cuda_driver_version(uuid_str)
        return {
            "requested_mode": _MODE,
            "effective_mode": _MODE,
            "requested_device": self._requested_device,
            "device": device,
            "seed": self._seed,
            "seed_policy": {
                "boundary": "before model and loader construction",
                "python_random": "global",
                "numpy": "legacy global RandomState",
                "torch_cpu": "default generator",
                "torch_cuda": "all default device generators"
                if self.device.type == "cuda"
                else None,
            },
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": str(torch.__version__),
            "cuda_build_version": torch.version.cuda,
            "cudnn_version": cudnn_version,
            "cuda_driver_version": driver_version,
            "cuda_driver_source": "nvidia-smi by CUDA device UUID" if driver_version else None,
            "settings": settings,
        }
