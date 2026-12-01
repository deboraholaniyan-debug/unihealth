import math

import torch
import torch.nn as nn


class ContinuousTimeEncoding(nn.Module):
    """
    Sinusoidal encoding of elapsed time.

    Time is expressed in hours and scaled relative to the six-hour
    landmark interval.
    """

    def __init__(self, embedding_dim: int):
        super().__init__()

        if embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be even.")

        self.embedding_dim = embedding_dim

        frequencies = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / embedding_dim)
        )

        self.register_buffer("frequencies", frequencies)

    def forward(self, time_hours: torch.Tensor) -> torch.Tensor:
        # Convert elapsed hours into six-hour landmark units.
        positions = time_hours.float().unsqueeze(-1) / 6.0

        angles = positions * self.frequencies

        encoding = torch.zeros(
            *time_hours.shape,
            self.embedding_dim,
            device=time_hours.device,
            dtype=torch.float32,
        )

        encoding[..., 0::2] = torch.sin(angles)
        encoding[..., 1::2] = torch.cos(angles)

        return encoding


class UniHealthTemporalTransformer(nn.Module):
    """
    Causal temporal model for evolving ICU patient representations.

    Input:
        shared_embeddings: [batch, sequence_length, embedding_dim]
        time_hours:        [batch, sequence_length]
        padding_mask:      [batch, sequence_length]
                           True indicates a padded position.

    Output:
        temporal_embeddings: contextualised representation at each landmark
        logits:               organ-support escalation prediction at each landmark
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        feedforward_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )

        self.embedding_dim = embedding_dim

        self.input_norm = nn.LayerNorm(embedding_dim)
        self.time_encoding = ContinuousTimeEncoding(embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim),
        )

        self.prediction_head = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(
        self,
        shared_embeddings: torch.Tensor,
        time_hours: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> dict:

        if shared_embeddings.ndim != 3:
            raise ValueError(
                "shared_embeddings must have shape [batch, sequence, embedding_dim]."
            )

        batch_size, sequence_length, embedding_dim = (
            shared_embeddings.shape
        )

        if embedding_dim != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"received {embedding_dim}."
            )

        if time_hours.shape != (batch_size, sequence_length):
            raise ValueError(
                "time_hours must match the batch and sequence dimensions."
            )

        if padding_mask is None:
            padding_mask = torch.zeros(
                batch_size,
                sequence_length,
                dtype=torch.bool,
                device=shared_embeddings.device,
            )
        else:
            padding_mask = padding_mask.bool()

        if padding_mask.shape != (batch_size, sequence_length):
            raise ValueError("Invalid padding_mask shape.")

        if padding_mask.all(dim=1).any():
            raise ValueError(
                "Every patient sequence must contain at least one valid landmark."
            )

        # Add continuous temporal information to each shared embedding.
        x = self.input_norm(shared_embeddings)

        x = x + self.time_encoding(time_hours).to(
            dtype=x.dtype,
            device=x.device,
        )

        # True entries prevent attention to future landmarks.
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )

        temporal_embeddings = self.transformer(
            x,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )

        logits = self.prediction_head(
            temporal_embeddings
        ).squeeze(-1)

        return {
            "temporal_embeddings": temporal_embeddings,
            "logits": logits,
        }
