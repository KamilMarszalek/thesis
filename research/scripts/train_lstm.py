import argparse
import logging
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from research.models.constants import SEQUENCE_LENGTH
from research.models.dataset import (
    LABELED_DATA_DIR,
    SCALERS_DIR,
    TEST_START_DATE,
    VAL_START_DATE,
    create_datasets,
)
from research.models.lstm_config import LSTMArchConfig, LSTMTrainingConfig
from research.models.lstm_model import LSTMModel
from research.training.provenance import RecordedBatchSampler, configuration_id, tensor_identity
from research.training.runtime import TrainingRuntime
from research.training.train import train_model

ARTIFACTS_MODELS_DIR = Path("artifacts/models")
BATCH_SIZE = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one LSTM per symbol over one split.")
    parser.add_argument("--labeled-dir", type=Path, default=LABELED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=ARTIFACTS_MODELS_DIR)
    parser.add_argument("--scalers-dir", type=Path, default=SCALERS_DIR)
    parser.add_argument("--train-start", default=None)
    parser.add_argument("--val-start", default=VAL_START_DATE)
    parser.add_argument("--test-start", default=TEST_START_DATE)
    parser.add_argument("--embargo-bars", type=int, default=0)
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=LSTMTrainingConfig.seed)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default=LSTMTrainingConfig.device
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    arch_config = LSTMArchConfig()
    training_config = LSTMTrainingConfig(seed=args.seed, device=args.device)
    runtime = TrainingRuntime(seed=training_config.seed, device=training_config.device)
    datasets = create_datasets(
        seq_length=SEQUENCE_LENGTH,
        labeled_dir=args.labeled_dir,
        scalers_dir=args.scalers_dir,
        val_start=args.val_start,
        test_start=args.test_start,
        embargo_bars=args.embargo_bars,
        symbols=args.symbols,
        train_start=args.train_start,
    )
    args.models_dir.mkdir(parents=True, exist_ok=True)
    symbols_in_fit_order = sorted(datasets)
    for symbol in symbols_in_fit_order:
        splits = datasets[symbol]
        runtime.validate()
        for split_name, dataset in splits.items():
            logging.info("%s %s: %d samples", symbol, split_name, len(dataset))
        train_data, val_data = splits["train"], splits["val"]
        train_batches = RecordedBatchSampler(RandomSampler(train_data), BATCH_SIZE, False)
        val_batches = RecordedBatchSampler(SequentialSampler(val_data), BATCH_SIZE, False)
        train_loader = DataLoader(train_data, batch_sampler=train_batches)
        val_loader = DataLoader(val_data, batch_sampler=val_batches)
        inputs = {
            name: {
                "features": tensor_identity(data.features),
                "targets": tensor_identity(data.targets),
            }
            for name, data in (("train", train_data), ("val", val_data))
        }
        input_size = train_data.features.shape[1]

        model = LSTMModel(
            input_size=input_size,
            hidden_size=arch_config.hidden_size,
            num_layers=arch_config.num_layers,
            dropout=arch_config.dropout,
            output_size=arch_config.output_size,
        )
        trained_model = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=training_config.num_epochs,
            learning_rate=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
            patience=training_config.patience,
            min_delta=training_config.min_delta,
            threshold=training_config.threshold,
            runtime=runtime,
        )

        runtime_receipt = runtime.receipt()
        config: dict[str, object] = {
            "symbol": symbol,
            "symbols_in_fit_order": symbols_in_fit_order,
            "train_start": args.train_start,
            "val_start": args.val_start,
            "test_start": args.test_start,
            "embargo_bars": args.embargo_bars,
            "seq_length": SEQUENCE_LENGTH,
            "input_size": input_size,
            "architecture": asdict(arch_config),
            "training": asdict(training_config),
            "optimizer": "AdamW",
            "runtime_mode": runtime_receipt["requested_mode"],
            "loader": {
                "batch_size": BATCH_SIZE,
                "train_sampler": "random without replacement",
                "val_sampler": "sequential",
                "num_workers": 0,
                "drop_last": False,
                "seed_policy": "PyTorch default CPU generator, shared global stream",
            },
        }
        model_path = args.models_dir / f"{symbol}_lstm.pt"
        torch.save(
            {
                "state_dict": trained_model.state_dict(),
                "arch_config": asdict(arch_config),
                "training_provenance": {
                    "runtime": runtime_receipt,
                    "config": config,
                    "config_sha256": configuration_id(config),
                    "inputs": inputs,
                    "batch_order": {
                        "encoding": "per epoch, per batch: count and indices as little-endian u64",
                        "train_epoch_sha256": train_batches.epoch_sha256,
                        "val_epoch_sha256": val_batches.epoch_sha256,
                    },
                },
            },
            model_path,
        )
        logging.info("Saved model to %s", model_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    main(parse_args())
