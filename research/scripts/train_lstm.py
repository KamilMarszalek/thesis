import argparse
import logging
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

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
from research.training.train import train_model

ARTIFACTS_MODELS_DIR = Path("artifacts/models")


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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="cuda fails fast when unavailable, instead of quietly training on the CPU.",
    )
    return parser.parse_args()



def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(args: argparse.Namespace) -> None:
    set_random_seed(args.seed)
    arch_config = LSTMArchConfig()
    training_config = LSTMTrainingConfig()
    if args.learning_rate is not None:
        training_config.learning_rate = args.learning_rate
    if args.patience is not None:
        training_config.patience = args.patience
    logging.info(
        "Training config: lr=%s patience=%s weight_decay=%s",
        training_config.learning_rate,
        training_config.patience,
        training_config.weight_decay,
    )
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
    for symbol, splits in sorted(datasets.items()):
        set_random_seed(args.seed)
        for split_name, dataset in splits.items():
            logging.info("%s %s: %d samples", symbol, split_name, len(dataset))
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = torch.utils.data.DataLoader(
            splits["train"], batch_size=64, shuffle=True, generator=generator
        )
        val_loader = torch.utils.data.DataLoader(splits["val"], batch_size=64, shuffle=False)

        model = LSTMModel(
            input_size=splits["train"].features.shape[1],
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
            device=args.device,
        )

        model_path = args.models_dir / f"{symbol}_lstm.pt"
        torch.save(
            {"state_dict": trained_model.state_dict(), "arch_config": asdict(arch_config)},
            model_path,
        )
        logging.info("Saved model to %s", model_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    main(parse_args())
