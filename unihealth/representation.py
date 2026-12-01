from __future__ import annotations

from typing import Dict

import torch
from torch import nn
import torch.nn.functional as F


class ModalityEncoder(nn.Module):
    """Encodes one modality into a normalised latent representation."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        embedding_dim: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()

        if input_dim < 1:
            raise ValueError("input_dim must be positive")

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(x)
        embedding = self.projection(hidden)
        return F.normalize(embedding, p=2, dim=-1)


class QualityAwareFusion(nn.Module):
    """
    Learns modality weights using each modality embedding and its
    availability/quality descriptors.

    quality dimensions:
      0: observed-feature availability fraction
      1: measurement freshness
      2: measurement density
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        quality_dim: int = 3,
        hidden_dim: int = 128,
    ):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(embedding_dim + quality_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        quality: torch.Tensor,
        available: torch.Tensor,
    ):
        # embeddings: [batch, modalities, embedding_dim]
        # quality:    [batch, modalities, quality_dim]
        # available:  [batch, modalities]

        if embeddings.ndim != 3:
            raise ValueError("embeddings must have shape [batch, modalities, dim]")

        if quality.shape[:2] != embeddings.shape[:2]:
            raise ValueError("quality and embedding batch/modality dimensions differ")

        if available.shape != embeddings.shape[:2]:
            raise ValueError("available must have shape [batch, modalities]")

        gate_input = torch.cat([embeddings, quality], dim=-1)
        logits = self.gate(gate_input).squeeze(-1)

        available = available.bool()

        if not torch.all(available.any(dim=1)):
            raise ValueError(
                "Every sample must have at least one available modality"
            )

        logits = logits.masked_fill(~available, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1)

        fused = torch.sum(embeddings * weights.unsqueeze(-1), dim=1)
        fused = F.normalize(fused, p=2, dim=-1)

        return fused, weights


class UniHealthEncoder(nn.Module):
    """
    Initial two-modality UniHealth representation architecture.

    Branch 1: structured clinical variables and laboratory summaries.
    Branch 2: physiological measurements and temperature summaries.

    Output: shared 512-dimensional patient representation.
    """

    def __init__(
        self,
        clinical_input_dim: int,
        physiological_input_dim: int,
        embedding_dim: int = 512,
        hidden_dim: int = 256,
        quality_dim: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.clinical_encoder = ModalityEncoder(
            input_dim=clinical_input_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

        self.physiological_encoder = ModalityEncoder(
            input_dim=physiological_input_dim,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

        self.fusion = QualityAwareFusion(
            embedding_dim=embedding_dim,
            quality_dim=quality_dim,
        )

    def forward(
        self,
        clinical_x: torch.Tensor,
        physiological_x: torch.Tensor,
        clinical_quality: torch.Tensor,
        physiological_quality: torch.Tensor,
        clinical_available: torch.Tensor,
        physiological_available: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        clinical_z = self.clinical_encoder(clinical_x)
        physiological_z = self.physiological_encoder(physiological_x)

        embeddings = torch.stack(
            [clinical_z, physiological_z],
            dim=1,
        )

        quality = torch.stack(
            [clinical_quality, physiological_quality],
            dim=1,
        )

        available = torch.stack(
            [clinical_available, physiological_available],
            dim=1,
        )

        shared_z, fusion_weights = self.fusion(
            embeddings=embeddings,
            quality=quality,
            available=available,
        )

        return {
            "clinical_embedding": clinical_z,
            "physiological_embedding": physiological_z,
            "shared_embedding": shared_z,
            "fusion_weights": fusion_weights,
        }
