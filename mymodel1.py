#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""Model definition used by the ADS-B classification training script.

Only the :class:`CNN_Transformer` architecture is retained because it offers
the best trade-off between capacity and generalisation on the 10-class ADS-B
dataset.  Earlier revisions bundled multiple legacy CNN variants that were no
longer exercised anywhere in the code base; removing them reduces the
maintenance surface and keeps the modelling story unambiguous.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["CNN_Transformer"]


class CNN_Transformer(nn.Module):
    """Compact CNN + Transformer network tailored for 10-way ADS-B recognition.

    The architecture intentionally keeps the channel counts and Transformer
    dimensionality modest (ending at 192 hidden units) to match the 10-class
    objective and reduce overfitting risk.  Convolutions learn local temporal
    patterns, while the Transformer encoder captures long-range dependencies.

    Parameters
    ----------
    num_cls:
        Number of output classes.  Defaults to 10 for the ADS-B dataset but can
        be overridden for other experiments.
    """

    def __init__(self, num_cls: int = 10) -> None:
        super().__init__()
        self.num_cls = num_cls

        # The convolutional trunk uses modest channel counts and GELU
        # activations.  Pooling every block halves the temporal resolution so
        # the subsequent Transformer processes a shorter sequence.
        self.features = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=11, padding=5, bias=False),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.1),

            nn.Conv1d(24, 48, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.1),

            nn.Conv1d(48, 96, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.MaxPool1d(2),

            nn.Conv1d(96, 144, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(144),
            nn.GELU(),
            nn.MaxPool1d(2),

            nn.Conv1d(144, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=192,
            nhead=3,
            dim_feedforward=384,
            dropout=0.2,
            activation="gelu",
            batch_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
            norm=nn.LayerNorm(192),
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(192),
            nn.Dropout(0.25),
            nn.Linear(192, num_cls),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        x:
            Batch of complex I/Q sequences with shape ``(batch, 2, 4800)`` where
            the second dimension enumerates the I and Q components and the last
            dimension is the temporal axis.

        Returns
        -------
        logits:
            Raw, unnormalised class scores with shape ``(batch, num_cls)``.
        features:
            The pooled feature representation prior to the classifier.  This is
            handy for downstream analysis such as t-SNE visualisation.
        """

        # Convolutional feature extractor operating on channel-first 1-D data.
        x = self.features(x)

        # Prepare for the Transformer encoder: convert to (sequence, batch, feature).
        x = x.permute(2, 0, 1)
        x = self.transformer_encoder(x)

        # Restore (batch, feature, sequence) and compute global average pooling
        # over the temporal dimension instead of taking only the final token.
        x = x.permute(1, 2, 0)
        features = x.mean(dim=2)

        logits = self.classifier(features)
        return logits, features
