import logging

from research.models.constants import SEQUENCE_LENGTH
from research.models.dataset import create_datasets

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )

    datasets = create_datasets(seq_length=SEQUENCE_LENGTH)

    for symbol, splits in datasets.items():
        for split_name, dataset in splits.items():
            logging.info("%s %s: %d samples", symbol, split_name, len(dataset))
