import logging
from pathlib import Path

import torch

from research.models.constants import SEQUENCE_LENGTH
from research.models.dataset import create_datasets
from research.models.lstm_model import LSTMModel
from research.training.train import train_model

ARTIFACTS_MODELS_DIR = Path("artifacts/models")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )

    datasets = create_datasets(seq_length=SEQUENCE_LENGTH)
    ARTIFACTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for symbol, splits in datasets.items():
        for split_name, dataset in splits.items():
            logging.info("%s %s: %d samples", symbol, split_name, len(dataset))
        train_loader = torch.utils.data.DataLoader(splits["train"], batch_size=64, shuffle=True)
        val_loader = torch.utils.data.DataLoader(splits["val"], batch_size=64, shuffle=False)

        model = LSTMModel(
            input_size=splits["train"].features.shape[1],
            hidden_size=64,
            num_layers=2,
            dropout=0.2,
            output_size=1,
        )
        trained_model = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=100,
            learning_rate=0.001,
            weight_decay=1e-4,
            patience=10,
            min_delta=1e-4,
            threshold=0.5,
        )

        model_path = ARTIFACTS_MODELS_DIR / f"{symbol}_lstm.pt"
        torch.save(trained_model.state_dict(), model_path)
        logging.info("Saved model to %s", model_path)
