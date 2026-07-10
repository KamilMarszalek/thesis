import logging
from dataclasses import asdict
from pathlib import Path

import torch

from research.models.dataset import create_datasets
from research.models.lstm_config import LSTMArchConfig, LSTMTrainingConfig
from research.models.lstm_model import LSTMModel
from research.scripts.constants import SEQUENCE_LENGTH, TRAIN_STRIDE
from research.training.train import train_model

ARTIFACTS_MODELS_DIR = Path("artifacts/models")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    arch_config = LSTMArchConfig()
    training_config = LSTMTrainingConfig()
    datasets = create_datasets(seq_length=SEQUENCE_LENGTH, train_stride=TRAIN_STRIDE)
    ARTIFACTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for symbol, splits in datasets.items():
        for split_name, dataset in splits.items():
            logging.info("%s %s: %d samples", symbol, split_name, len(dataset))
        train_loader = torch.utils.data.DataLoader(splits["train"], batch_size=64, shuffle=True)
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
            max_grad_norm=training_config.max_grad_norm,
        )

        model_path = ARTIFACTS_MODELS_DIR / f"{symbol}_lstm.pt"
        torch.save(
            {"state_dict": trained_model.state_dict(), "arch_config": asdict(arch_config)},
            model_path,
        )
        logging.info("Saved model to %s", model_path)
