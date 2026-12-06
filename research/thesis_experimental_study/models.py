"""Model zoo with one interface: x [B, L, C] float32 (chronological, oldest slot first) -> [B, 1].

Every model scores one asset's own window; samples never interact inside a forward pass (no
batch statistics, no cross-sample attention), so a score does not depend on batch composition.

  LINEAR       flatten(L*C) -> Linear(1)
  MLP          flatten(L*C) -> [Linear(h) GELU Dropout]* -> head
  TCN          Conv1d(C,H,1) GELU Dropout -> residual causal dilated blocks -> last step -> head
               (module order and init identical to the frozen TCNRankNet for the same config)
  LSTM / GRU   unidirectional recurrent stack (inter-layer dropout) -> last hidden state of the
               top layer -> Dropout -> head
  TRANSFORMER  Linear(C,d) + positional encoding -> pre-norm encoder with a causal mask
               -> LayerNorm -> last token -> head

head = Linear(H, head) GELU Dropout Linear(head, 1)   (the frozen TCN head; head=0 -> Linear(H, 1))
"""

import math

import torch
import torch.nn as nn


def make_head(width, head, dropout):
    if head == 0:
        return nn.Linear(width, 1)
    return nn.Sequential(nn.Linear(width, head), nn.GELU(), nn.Dropout(dropout), nn.Linear(head, 1))


class Linear(nn.Module):
    def __init__(self, in_channels, sequence_length, **_):
        super().__init__()
        self.out = nn.Linear(in_channels * sequence_length, 1)

    def forward(self, x):
        return self.out(x.flatten(1))


class MLP(nn.Module):
    def __init__(self, in_channels, sequence_length, hidden=(10,), head=16, dropout=0.1, **_):
        super().__init__()
        layers, width = [], in_channels * sequence_length
        for h in hidden:
            layers += [nn.Linear(width, h), nn.GELU(), nn.Dropout(dropout)]
            width = h
        self.body = nn.Sequential(*layers)
        self.head = make_head(width, head, dropout)

    def forward(self, x):
        return self.head(self.body(x.flatten(1)))


class TemporalResidualBlock(nn.Module):
    """Frozen TCN block (causal left padding, two convolutions, GELU, dropout, identity skip)."""

    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        y1 = self.drop1(self.act1(self.conv1(nn.functional.pad(x, (self.pad, 0)))))
        y2 = self.drop2(self.act2(self.conv2(nn.functional.pad(y1, (self.pad, 0)))))
        return x + y2


class TCN(nn.Module):
    def __init__(self, in_channels, sequence_length, hidden=16, dilations=(1, 2, 4), kernel=3, head=16,
                 dropout=0.1, **_):
        super().__init__()
        self.kernel, self.dilations = int(kernel), tuple(int(d) for d in dilations)
        self.input_conv = nn.Conv1d(in_channels, hidden, kernel_size=1)
        self.input_act = nn.GELU()
        self.input_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TemporalResidualBlock(hidden, kernel_size=kernel, dilation=d, dropout=dropout) for d in self.dilations])
        self.head = make_head(hidden, head, dropout)

    @property
    def receptive_field(self):
        return 1 + sum(2 * (self.kernel - 1) * d for d in self.dilations)

    def forward(self, x):
        h = self.input_drop(self.input_act(self.input_conv(x.transpose(1, 2))))
        for block in self.blocks:
            h = block(h)
        return self.head(h[:, :, -1])


class Recurrent(nn.Module):
    cell = None

    def __init__(self, in_channels, sequence_length, hidden=24, layers=1, head=16, dropout=0.1, **_):
        super().__init__()
        self.rnn = self.cell(in_channels, hidden, num_layers=layers, batch_first=True,
                             dropout=dropout if layers > 1 else 0.0)
        self.out_drop = nn.Dropout(dropout)
        self.head = make_head(hidden, head, dropout)

    def forward(self, x):
        _, state = self.rnn(x)
        h = state[0] if isinstance(state, tuple) else state  # LSTM returns (h, c)
        return self.head(self.out_drop(h[-1]))


class LSTM(Recurrent):
    cell = nn.LSTM


class GRU(Recurrent):
    cell = nn.GRU


class SinusoidalPE(nn.Module):
    def __init__(self, d, length):
        super().__init__()
        pos = torch.arange(length, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe = torch.zeros(length, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d // 2])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[None, : x.shape[1]]


class LearnedPE(nn.Module):
    def __init__(self, d, length):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(length, d))
        nn.init.normal_(self.pe, std=0.02)

    def forward(self, x):
        return x + self.pe[None, : x.shape[1]]


class Transformer(nn.Module):
    def __init__(self, in_channels, sequence_length, d_model=16, layers=2, heads=2, ffn=32, head=16,
                 dropout=0.1, pos="sinusoidal", **_):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.inp = nn.Linear(in_channels, d_model)
        self.pos = SinusoidalPE(d_model, sequence_length) if pos == "sinusoidal" else LearnedPE(d_model, sequence_length)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, heads, ffn, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = make_head(d_model, head, dropout)
        mask = torch.triu(torch.full((sequence_length, sequence_length), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x, return_all=False):
        L = x.shape[1]
        h = self.drop(self.pos(self.inp(x)))
        h = self.encoder(h, mask=self.causal_mask[:L, :L], is_causal=True)
        h = self.norm(h)
        if return_all:  # per-position scores (diagnostics / causal-mask tests only)
            return self.head(h)
        return self.head(h[:, -1])


FAMILIES = {"LINEAR": Linear, "MLP": MLP, "TCN": TCN, "LSTM": LSTM, "GRU": GRU, "TRANSFORMER": Transformer}


def build(family, in_channels, sequence_length, **kw):
    return FAMILIES[family](in_channels=in_channels, sequence_length=sequence_length, **kw)


def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def describe(family, in_channels, sequence_length, **kw):
    """Parameter count and, for TCN, receptive field and effective history (on CPU, no seed)."""
    m = build(family, in_channels, sequence_length, **kw)
    rec = dict(parameters=parameter_count(m))
    if family == "TCN":
        rec["receptive_field"] = m.receptive_field
        rec["effective_history_hours"] = min(m.receptive_field, sequence_length)
    elif family in ("MLP", "LINEAR", "LSTM", "GRU", "TRANSFORMER"):
        rec["effective_history_hours"] = sequence_length
    return rec
