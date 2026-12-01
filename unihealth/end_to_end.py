import torch
import torch.nn as nn

from unihealth.representation import UniHealthEncoder
from unihealth.temporal import UniHealthTemporalTransformer


class UniHealthEndToEnd(nn.Module):
    """
    End-to-end UniHealth model.

    Processes clinical and physiological features at each ICU landmark,
    creates shared multimodal embeddings, models their temporal evolution,
    and predicts documented organ-support escalation within 24 hours.
    """

    def __init__(
        self,
        clinical_input_dim: int,
        physiological_input_dim: int,
        embedding_dim: int = 512,
        num_heads: int = 8,
        num_temporal_layers: int = 2,
        feedforward_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.representation = UniHealthEncoder(
            clinical_input_dim=clinical_input_dim,
            physiological_input_dim=physiological_input_dim,
            embedding_dim=embedding_dim,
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
        clinical_x,
        physiological_x,
        clinical_quality,
        physiological_quality,
        clinical_available,
        physiological_available,
        time_hours,
        padding_mask=None,
    ):
        """
        Expected feature shapes:
            clinical_x:             [B, T, clinical_input_dim]
            physiological_x:        [B, T, physiological_input_dim]
            clinical_quality:       [B, T, Q]
            physiological_quality:  [B, T, Q]
            clinical_available:     [B, T]
            physiological_available:[B, T]
            time_hours:             [B, T]
            padding_mask:           [B, T], True = padding
        """

        batch_size, sequence_length, _ = clinical_x.shape

        if physiological_x.shape[:2] != (
            batch_size, sequence_length
        ):
            raise ValueError(
                "Clinical and physiological sequence dimensions must match."
            )

        if time_hours.shape != (batch_size, sequence_length):
            raise ValueError("Invalid time_hours shape.")

        if padding_mask is None:
            padding_mask = torch.zeros(
                batch_size,
                sequence_length,
                dtype=torch.bool,
                device=clinical_x.device,
            )
        else:
            padding_mask = padding_mask.bool()

        if padding_mask.shape != (batch_size, sequence_length):
            raise ValueError("Invalid padding_mask shape.")

        # Flatten patient and time dimensions for modality encoders.
        flat_clinical = clinical_x.reshape(
            batch_size * sequence_length, -1
        )

        flat_physiological = physiological_x.reshape(
            batch_size * sequence_length, -1
        )

        flat_clinical_quality = clinical_quality.reshape(
            batch_size * sequence_length, -1
        )

        flat_physiological_quality = physiological_quality.reshape(
            batch_size * sequence_length, -1
        )

        flat_clinical_available = clinical_available.reshape(-1)
        flat_physiological_available = physiological_available.reshape(-1)

        # Generate multimodal representations at each landmark.
        representation_output = self.representation(
            clinical_x=flat_clinical,
            physiological_x=flat_physiological,
            clinical_quality=flat_clinical_quality,
            physiological_quality=flat_physiological_quality,
            clinical_available=flat_clinical_available,
            physiological_available=flat_physiological_available,
        )

        # Restore patient sequence dimensions.
        shared_embeddings = representation_output[
            "shared_embedding"
        ].reshape(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )

        clinical_embeddings = representation_output[
            "clinical_embedding"
        ].reshape(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )

        physiological_embeddings = representation_output[
            "physiological_embedding"
        ].reshape(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )

        fusion_weights = representation_output[
            "fusion_weights"
        ].reshape(batch_size, sequence_length, -1)

        # Model the temporal evolution of shared representations.
        temporal_output = self.temporal(
            shared_embeddings=shared_embeddings,
            time_hours=time_hours,
            padding_mask=padding_mask,
        )

        return {
            "clinical_embedding": clinical_embeddings,
            "physiological_embedding": physiological_embeddings,
            "shared_embedding": shared_embeddings,
            "fusion_weights": fusion_weights,
            "temporal_embeddings": temporal_output[
                "temporal_embeddings"
            ],
            "logits": temporal_output["logits"],
        }
