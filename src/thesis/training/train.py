import copy
import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    num_epochs: int,
    learning_rate: float,
    patience: int = 10,
    min_delta: float = 1e-4,
) -> nn.Module:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_val_loss = float("inf")
    best_model_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * features.size(0)

        avg_train_loss = train_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for features, targets in val_loader:
                features, targets = features.to(device), targets.to(device)
                logits = model(features)
                loss = criterion(logits, targets)
                val_loss += loss.item() * features.size(0)

        avg_val_loss = val_loss / len(val_loader.dataset)
        if avg_val_loss < best_val_loss - min_delta:
            best_val_loss = avg_val_loss
            best_model_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        logger.info(
            "Epoch %d/%d, Train Loss: %.4f, Val Loss: %.4f, Best Val Loss: %.4f",
            epoch + 1,
            num_epochs,
            avg_train_loss,
            avg_val_loss,
            best_val_loss,
        )

        if epochs_without_improvement >= patience:
            logger.info("Early stopping triggered after %d epochs without improvement.", patience)
            logger.info("Best Val Loss: %.4f", best_val_loss)
            break

    model.load_state_dict(best_model_dict)
    return model
