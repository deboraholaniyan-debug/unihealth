from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from unihealth.representation import ModalityEncoder, QualityAwareFusion
from unihealth.temporal import UniHealthTemporalTransformer


MODALITY_ORDER = (
    "text",
    "image",
    "audio",
    "video",
    "tabular",
    "physiological",
)


def _flatten_input(value: Any, batch_size: int, sequence_length: int):
    """Flatten [B,T,...] tensors while preserving nested backbone kwargs."""
    if isinstance(value, torch.Tensor):
        if value.shape[:2] != (batch_size, sequence_length):
            raise ValueError(
                "Every temporal modality input tensor must begin with [batch, sequence]."
            )
        return value.reshape(batch_size * sequence_length, *value.shape[2:])
    if isinstance(value, Mapping):
        return {
            key: _flatten_input(item, batch_size, sequence_length)
            for key, item in value.items()
        }
    raise TypeError("Modality inputs must be tensors, mappings of tensors, or None.")


class SixModalityEncoder(nn.Module):
    """
    Feature-level six-modality encoder and quality-aware fusion module.

    Each modality can be supplied as:
      * a tensor of pre-extracted features, encoded by a trainable MLP; or
      * a mapping of keyword tensors, passed to a supplied modality backbone.

    `input_dims` is required for MLP-backed branches. `backbone_encoders`
    may replace any MLP branch with a modality-specific encoder that returns
    a [batch, embedding_dim] tensor (for example, the adapters in
    `unihealth.multimodal_extensions`).

    Missing modalities are represented by zero vectors, marked unavailable,
    and excluded from the fusion softmax. The order is fixed regardless of
    which modalities are present.
    """

    def __init__(
        self,
        input_dims: Mapping[str, int],
        backbone_encoders: Mapping[str, nn.Module] | None = None,
        embedding_dim: int = 512,
        hidden_dim: int = 256,
        quality_dim: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()

        unknown_dims = set(input_dims) - set(MODALITY_ORDER)
        if unknown_dims:
            raise ValueError(f"Unknown modality dimensions: {sorted(unknown_dims)}")

        backbones = dict(backbone_encoders or {})
        unknown_backbones = set(backbones) - set(MODALITY_ORDER)
        if unknown_backbones:
            raise ValueError(f"Unknown modality backbones: {sorted(unknown_backbones)}")

        missing_definitions = set(MODALITY_ORDER) - set(input_dims) - set(backbones)
        if missing_definitions:
            raise ValueError(
                "Provide an input dimension or backbone encoder for every modality; "
                f"missing: {sorted(missing_definitions)}"
            )

        encoders: dict[str, nn.Module] = {}
        for modality in MODALITY_ORDER:
            if modality in backbones:
                encoders[modality] = backbones[modality]
            else:
                encoders[modality] = ModalityEncoder(
                    input_dim=int(input_dims[modality]),
                    hidden_dim=hidden_dim,
                    embedding_dim=embedding_dim,
                    dropout=dropout,
                )

        self.encoders = nn.ModuleDict(encoders)
        self.fusion = QualityAwareFusion(
            embedding_dim=embedding_dim,
            quality_dim=quality_dim,
        )
        self.embedding_dim = embedding_dim
        self.quality_dim = quality_dim

    @staticmethod
    def _call_encoder(encoder: nn.Module, value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return encoder(value)
        if isinstance(value, Mapping):
            return encoder(**value)
        raise TypeError("A present modality must be a tensor or mapping of tensors.")

    def forward(
        self,
        modality_inputs: Mapping[str, Any],
        qualities: Mapping[str, torch.Tensor] | None = None,
        availability: Mapping[str, torch.Tensor] | None = None,
        batch_size: int | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        qualities = dict(qualities or {})
        availability = dict(availability or {})
        unknown_inputs = set(modality_inputs) - set(MODALITY_ORDER)
        if unknown_inputs:
            raise ValueError(f"Unknown modality inputs: {sorted(unknown_inputs)}")

        present_values = [v for v in modality_inputs.values() if v is not None]
        if batch_size is None:
            if not present_values:
                raise ValueError("At least one modality input is required to infer batch size.")
            first = present_values[0]
            if isinstance(first, torch.Tensor):
                batch_size = first.shape[0]
            elif isinstance(first, Mapping):
                first_tensor = next(
                    (v for v in first.values() if isinstance(v, torch.Tensor)), None
                )
                if first_tensor is None:
                    raise ValueError("Cannot infer batch size from empty backbone inputs.")
                batch_size = first_tensor.shape[0]
            else:
                raise TypeError("Modality inputs must be tensors or mappings.")

        if device is None:
            device = self.fusion.gate[0].weight.device
        device = torch.device(device)

        embeddings: dict[str, torch.Tensor] = {}
        quality_rows = []
        availability_rows = []

        for modality in MODALITY_ORDER:
            value = modality_inputs.get(modality)
            explicit_available = availability.get(modality)

            if value is None:
                z = torch.zeros(
                    batch_size, self.embedding_dim,
                    device=device,
                    dtype=self.fusion.gate[0].weight.dtype,
                )
                inferred_available = torch.zeros(
                    batch_size, dtype=torch.bool, device=device
                )
            else:
                z = self._call_encoder(self.encoders[modality], value)
                if z.shape != (batch_size, self.embedding_dim):
                    raise ValueError(
                        f"{modality} encoder must return "
                        f"[{batch_size}, {self.embedding_dim}], got {tuple(z.shape)}."
                    )
                z = torch.nn.functional.normalize(z, p=2, dim=-1)
                inferred_available = torch.ones(
                    batch_size, dtype=torch.bool, device=z.device
                )

            if explicit_available is not None:
                explicit_available = torch.as_tensor(
                    explicit_available, dtype=torch.bool, device=device
                ).reshape(-1)
                if explicit_available.shape != (batch_size,):
                    raise ValueError(
                        f"{modality} availability must have shape [{batch_size}]."
                    )
                inferred_available = inferred_available & explicit_available

            q = qualities.get(modality)
            if q is None:
                q = torch.zeros(
                    batch_size, self.quality_dim, device=device,
                    dtype=z.dtype,
                )
            else:
                q = torch.as_tensor(q, device=device, dtype=z.dtype)
                if q.shape != (batch_size, self.quality_dim):
                    raise ValueError(
                        f"{modality} quality must have shape "
                        f"[{batch_size}, {self.quality_dim}]."
                    )
                if not torch.isfinite(q).all():
                    raise ValueError(f"{modality} quality contains non-finite values.")

            embeddings[modality] = z
            quality_rows.append(q)
            availability_rows.append(inferred_available.to(device))

        stacked_embeddings = torch.stack(
            [embeddings[m] for m in MODALITY_ORDER], dim=1
        )
        stacked_quality = torch.stack(quality_rows, dim=1)
        stacked_availability = torch.stack(availability_rows, dim=1)

        fused, weights = self.fusion(
            stacked_embeddings,
            stacked_quality,
            stacked_availability,
        )

        return {
            "modality_embeddings": embeddings,
            "shared_embedding": fused,
            "fusion_weights": weights,
            "availability": stacked_availability,
            "modality_order": MODALITY_ORDER,
        }


class SixModalityUniHealth(nn.Module):
    """
    Six-modality UniHealth model with optional temporal prediction head.

    Inputs at each landmark are passed in `modality_inputs`, keyed by the
    six names in MODALITY_ORDER. For temporal use, tensors must have [B,T,...]
    dimensions. A modality can be None or omitted for the whole batch.
    """

    def __init__(
        self,
        input_dims: Mapping[str, int],
        backbone_encoders: Mapping[str, nn.Module] | None = None,
        embedding_dim: int = 512,
        quality_dim: int = 3,
        num_heads: int = 8,
        num_temporal_layers: int = 2,
        feedforward_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.representation = SixModalityEncoder(
            input_dims=input_dims,
            backbone_encoders=backbone_encoders,
            embedding_dim=embedding_dim,
            quality_dim=quality_dim,
            dropout=dropout,
        )
        self.temporal = UniHealthTemporalTransformer(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_temporal_layers,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
        )

    def forward(
        self,
        modality_inputs: Mapping[str, Any],
        qualities: Mapping[str, torch.Tensor] | None = None,
        availability: Mapping[str, torch.Tensor] | None = None,
        time_hours: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if time_hours is None or time_hours.ndim != 2:
            raise ValueError("time_hours must have shape [batch, sequence].")
        qualities = dict(qualities or {})
        availability = dict(availability or {})
        batch_size, sequence_length = time_hours.shape

        flat_inputs = {
            name: (
                None if value is None
                else _flatten_input(value, batch_size, sequence_length)
            )
            for name, value in modality_inputs.items()
        }
        flat_qualities = {
            name: value.reshape(batch_size * sequence_length, -1)
            for name, value in qualities.items()
        }
        flat_availability = {
            name: value.reshape(-1)
            for name, value in availability.items()
        }

        representation_output = self.representation(
            modality_inputs=flat_inputs,
            qualities=flat_qualities,
            availability=flat_availability,
            batch_size=batch_size * sequence_length,
            device=time_hours.device,
        )

        shared = representation_output["shared_embedding"].reshape(
            batch_size, sequence_length, self.embedding_dim
        )
        temporal_output = self.temporal(
            shared_embeddings=shared,
            time_hours=time_hours,
            padding_mask=padding_mask,
        )

        modality_embeddings = {
            name: value.reshape(
                batch_size, sequence_length, self.embedding_dim
            )
            for name, value in representation_output[
                "modality_embeddings"
            ].items()
        }

        return {
            "modality_embeddings": modality_embeddings,
            "shared_embedding": shared,
            "fusion_weights": representation_output[
                "fusion_weights"
            ].reshape(batch_size, sequence_length, len(MODALITY_ORDER)),
            "availability": representation_output["availability"].reshape(
                batch_size, sequence_length, len(MODALITY_ORDER)
            ),
            "temporal_embeddings": temporal_output["temporal_embeddings"],
            "logits": temporal_output["logits"],
            "modality_order": MODALITY_ORDER,
        }
