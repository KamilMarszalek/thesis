from dataclasses import dataclass

HIDDEN_SIZE = 32
NUM_LAYERS = 1
DROPOUT = 0.35
OUTPUT_SIZE = 1

NUM_EPOCHS = 100
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-3
PATIENCE = 12
MIN_DELTA = 1e-4
THRESHOLD = 0.5
MAX_GRAD_NORM = 1.0


@dataclass(frozen=True)
class LSTMArchConfig:
    hidden_size: int = HIDDEN_SIZE
    num_layers: int = NUM_LAYERS
    dropout: float = DROPOUT
    output_size: int = OUTPUT_SIZE


@dataclass(frozen=True)
class LSTMTrainingConfig:
    num_epochs: int = NUM_EPOCHS
    learning_rate: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    patience: int = PATIENCE
    min_delta: float = MIN_DELTA
    threshold: float = THRESHOLD
    max_grad_norm: float = MAX_GRAD_NORM
