"""Paths, frozen source bindings and small helpers shared by the ablation stages.

Every stage reads frozen inputs by SHA-256 and writes only below ART / DATA with
exclusive-create semantics, so no existing checkpoint, input, prediction or report can be
overwritten.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

MAIN = Path(__file__).resolve().parents[2]
ART = MAIN / "artifacts" / "TCN_L24_INPUT_REPRESENTATION_ABLATION"
DATA = MAIN / "data" / "processed" / "tcn_input_ablation"

# Frozen historical six-fold replication (inputs, folds, labels, per-fold winsor bounds).
REPL = Path(
    "C:/Users/kamil/.codex/visualizations/2026/10/20/01a15b5d-ce29-7d10-ad04-48aa7d145c3c/"
    "XSEC-TCN-L24-CONTROL-COMPLETION-AND-FROZEN-REPLICATION-1/artifacts/"
    "xsec_tcn_l24_control_completion_replication1"
)
REPL_CODE = REPL.parents[1] / "research" / "xsec_tcn_l24_control_completion_replication1"
REPL_CONTRACT = REPL / "exploratory_replication_contract_v1.json"
REPL_CONTRACT_SHA = "45b751709d69b7ffbe4fd51f14e9196cfb7d94d7eb6489991cee381385b1423c"

# Frozen final deployment fit (window 6) and its 2026 inputs.
FINAL_ART = MAIN / "artifacts" / "tcn_l24_final_2026_equity1"
FINAL_DATA = MAIN / "data" / "processed" / "tcn_l24_final"
FINAL_PROTO_SHA = "a4718c7117143b356160b9a611882530ae3455a47c1aaf3b91a581451a953cd6"
REGIME_PARQUET = FINAL_DATA / "market_regime_features_2020_2026.parquet"
REGIME_PARQUET_SHA = "f2d3c64c87a48744260fdb168cfe47047785b5c4da268fae9e5ec25629627ece"
REGIME_ORIGINAL_SHA = "10b3b286"  # prefix recorded in regime_build.json (full value read there)

MODEL_SOURCE = Path(
    "C:/Users/kamil/.codex/worktrees/tcn_history_ablation/thesis/research/"
    "xsec_tcn_history_ablation/models.py"
)
LOSS_SOURCE = MODEL_SOURCE.with_name("losses.py")
SEQ_SOURCE = Path(
    "C:/Users/kamil/.codex/worktrees/xsec-tcn-l24-causal-sequence-repair1/thesis/research/"
    "xsec_tcn_l24_causal_sequence_repair1/sequences.py"
)
SEQ_SHA = "06ae267002363660428e8d09379ffdced8eab2e549e3c98b3d1226e322602ee1"

FOLDS = range(6)
FOLD_EPOCHS = [11, 8, 9, 8, 7, 15]
FINAL_EPOCHS = 9
FINAL_WINDOW = 6
# Seed set k: model_seed = 1729 + window + 1000 * k.  k = 0 is the historical schedule.
SEED_SETS = [0, 1, 2, 3, 4]
BATCH_SEED = 1729
ROW_BUDGET = 16384
EVAL_BATCH = 4096


def model_seed(window, seed_set):
    return 1729 + int(window) + 1000 * int(seed_set)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    """Exclusive create: a second write of the same record is an error, never an overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str, allow_nan=False)
        f.write("\n")
    return path


def save_npy(path, array):
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.save(f, array, allow_pickle=False)
    return path


def save_parquet(path, frame, index=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        frame.to_parquet(f, index=index)
    return path


def module_at(path, name, expected_sha=None):
    if expected_sha is not None and sha(path) != expected_sha:
        raise ValueError(f"Frozen module differs from its binding: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def torch_settings(torch):
    """Identical to the historical training/runtime record (train_six.py / train.py)."""
    return dict(
        device_index=torch.cuda.current_device(),
        gpu_name=torch.cuda.get_device_name(),
        compute_capability=list(torch.cuda.get_device_capability()),
        torch=str(torch.__version__),
        cuda_build_runtime=torch.version.cuda,
        cudnn_runtime=torch.backends.cudnn.version(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        autocast_cuda_enabled=torch.is_autocast_enabled("cuda"),
        default_dtype=str(torch.get_default_dtype()),
        cpu_threads=torch.get_num_threads(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
        preferred_blas=str(torch.backends.cuda.preferred_blas_library()),
    )
