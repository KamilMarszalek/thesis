"""The three input representations compared by the ablation.

A  BASELINE           13 spot ranks + 8 regime channels + constant ``metrics_available`` (22)
B  NO_CONSTANT        13 spot ranks + 8 regime channels                                   (21)
C  MISSINGNESS_MASKS  13 spot ranks + 8 regime channels + 8 availability masks            (29)

The first 21 channels are the same values, in the same order, for every variant.  Only the
input projection ``input_conv`` (kernel 1) changes width: 16 * channels + 16 parameters.
"""

from dataclasses import dataclass

import numpy as np

SPOT = [
    "return_1h_rank",
    "return_6h_rank",
    "return_24h_rank",
    "return_168h_rank",
    "residual_return_24h_rank",
    "residual_return_168h_rank",
    "market_beta_720h_rank",
    "idiosyncratic_volatility_168h_rank",
    "volatility_24h_rank",
    "log_quote_volume_z_720h_rank",
    "turnover_rank",
    "distance_from_high_168h_rank",
    "trade_count_z_720h_rank",
]
REGIME8 = [
    "btc_oi_log_diff_24h",
    "btc_oi_log_diff_168h",
    "btc_retail_ratio_z_168h",
    "btc_top_trader_ratio_z_168h",
    "btc_sentiment_divergence_z",
    "btc_taker_ratio_24h",
    "eth_oi_log_diff_24h",
    "eth_retail_ratio_z_168h",
]
CONSTANT = "metrics_available"
MASKS = [f"{name}_available" for name in REGIME8]
ORIGINAL22 = [*SPOT, *REGIME8, CONSTANT]


@dataclass(frozen=True)
class Variant:
    key: str
    name: str
    channels: tuple

    @property
    def width(self):
        return len(self.channels)

    @property
    def parameters(self):
        # 5361 = 368 (input_conv at 22 channels) + 4993 (blocks and head, width independent).
        return 16 * self.width + 16 + 4993


VARIANTS = {
    "A": Variant("A", "BASELINE", tuple(ORIGINAL22)),
    "B": Variant("B", "NO_CONSTANT", tuple([*SPOT, *REGIME8])),
    "C": Variant("C", "MISSINGNESS_MASKS", tuple([*SPOT, *REGIME8, *MASKS])),
}
EXPECTED_PARAMETERS = {"A": 5361, "B": 5345, "C": 5473}


def assemble(variant, values22, masks8=None):
    """Source rows [N, width] float32 for one variant from the frozen 22-channel rows.

    ``values22`` must follow ORIGINAL22.  Channels 1..21 are copied bit for bit; B drops the
    constant; C appends the eight lagged masks.  No value is recomputed here.
    """
    values22 = np.asarray(values22)
    if values22.ndim != 2 or values22.shape[1] != 22 or values22.dtype != np.float32:
        raise ValueError("values22 must be float32 [N, 22] in ORIGINAL22 order")
    key = variant.key if isinstance(variant, Variant) else variant
    if key == "A":
        return np.ascontiguousarray(values22)
    if key == "B":
        return np.ascontiguousarray(values22[:, :21])
    if key == "C":
        masks8 = np.asarray(masks8)
        if masks8.shape != (len(values22), 8) or masks8.dtype != np.float32:
            raise ValueError("masks8 must be float32 [N, 8]")
        return np.ascontiguousarray(np.concatenate([values22[:, :21], masks8], axis=1))
    raise KeyError(key)
