from dataclasses import dataclass

HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
OUTPUT_SIZE = 1

NUM_EPOCHS = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
PATIENCE = 10
MIN_DELTA = 1e-4
THRESHOLD = 0.5


@dataclass
class LSTMArchConfig:
    hidden_size: int = HIDDEN_SIZE
    num_layers: int = NUM_LAYERS
    dropout: float = DROPOUT
    output_size: int = OUTPUT_SIZE


@dataclass
class LSTMTrainingConfig:
    num_epochs: int = NUM_EPOCHS
    learning_rate: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    patience: int = PATIENCE
    min_delta: float = MIN_DELTA
    threshold: float = THRESHOLD
    seed: int = 0
    device: str = "auto"
