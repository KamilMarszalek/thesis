import torch

from research.models.lstm_model import LSTMModel


def _model(num_layers: int = 2, dropout: float = 0.5, output_size: int = 1) -> LSTMModel:
    return LSTMModel(
        input_size=4,
        hidden_size=8,
        num_layers=num_layers,
        dropout=dropout,
        output_size=output_size,
    )


class TestLSTMModel:
    def test_forward_output_is_one_dimensional_per_batch(self):
        model = _model(output_size=1)
        x = torch.randn(3, 6, 4)

        out = model(x)

        assert out.shape == (3,)

    def test_dropout_disabled_for_single_layer(self):
        model = _model(num_layers=1, dropout=0.5)

        assert model.lstm.dropout == 0.0

    def test_dropout_applied_for_multiple_layers(self):
        model = _model(num_layers=3, dropout=0.5)

        assert model.lstm.dropout == 0.5
